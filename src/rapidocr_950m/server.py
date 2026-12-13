#!/usr/bin/env python3
"""Warm persistent HTTP daemon for zero-cold-start GTX 950M RapidOCR inference.

Usage:
    python -m rapidocr_950m.server --host 127.0.0.1 --port 9501 --variant l0_compact
    curl -X POST http://127.0.0.1:9501/ocr --data-binary @page.png
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import cv2
import numpy as np

from rapidocr_950m.native_runner import NativeCudaOCRRunner


def run_server(host: str, port: int, variant: str, rec_align_w: int) -> None:
    runner = NativeCudaOCRRunner({
        "model_variant": variant,
        "use_cuda_graphs": True,
        "use_gpu_u8_preproc": True,
        "rec_tight_buckets": False,
        "rec_align_w": rec_align_w,
        "rec_batch_num": 6,
        "cls_batch_num": 16,
    })
    # Warmup once on a dummy image
    runner.run_page(np.full((736, 736, 3), 255, dtype=np.uint8))
    print(f"[rapidocr-950m-server] Ready on http://{host}:{port} (variant={variant}, rec_align_w={rec_align_w})", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": "cuda_sm50", "variant": variant})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/ocr":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                self._send_json(400, {"error": "empty body"})
                return
            raw = self.rfile.read(length)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                self._send_json(400, {"error": "invalid image bytes"})
                return
            t0 = time.perf_counter()
            out = runner.run_page(img)
            out["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self._send_json(200, out)

    srv = HTTPServer((host, port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        runner.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9501)
    ap.add_argument("--variant", default="l0_compact", choices=["l0_compact", "bimodal", ""])
    ap.add_argument("--rec-align-w", type=int, default=32)
    args = ap.parse_args()
    run_server(args.host, args.port, args.variant, args.rec_align_w)


if __name__ == "__main__":
    main()
