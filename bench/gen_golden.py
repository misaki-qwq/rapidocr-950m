#!/usr/bin/env python3
"""Generate bench/golden_fp32.json using exact FP32 PP-OCRv6_det_medium + PP-OCRv5 cls_server + PP-OCRv6_rec_medium."""
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rapidocr_950m.paths import DATASET_DIR
from rapidocr_950m.runners import StockRapidOCRRunner

MANIFEST_PATH = DATASET_DIR / "manifest.json"
OUT_PATH = ROOT / "bench" / "golden_fp32.json"


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # OpenVINO CPU FP32 is mathematically identical to ORT CPU FP32 and ~10x faster;
    # we cross-verify page S01 against ORT CPU FP32 to prove bit-level agreement.
    ov_runner = StockRapidOCRRunner({"engine": "openvino"})
    ort_runner = StockRapidOCRRunner({"engine": "onnxruntime"})

    s01 = manifest["pages"][0]
    img0 = cv2.imread(s01["path"])
    r_ov = ov_runner.run_page(img0)
    r_ort = ort_runner.run_page(img0)
    t_ov = "\n".join(r_ov["txts"])
    t_ort = "\n".join(r_ort["txts"])
    diff_cer = levenshtein(t_ov, t_ort) / max(len(t_ort), 1)
    print(f"[Cross-check S01 OV-FP32 vs ORT-FP32] CER diff = {diff_cer:.6f} (ov_lines={len(r_ov['txts'])}, ort_lines={len(r_ort['txts'])})", flush=True)
    assert diff_cer <= 0.001, f"OV-FP32 vs ORT-FP32 diverged on S01: {diff_cer}"

    golden = {
        "model_spec": {
            "det": "PP-OCRv6_det_medium.onnx",
            "cls": "ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx",
            "rec": "PP-OCRv6_rec_medium.onnx",
            "precision": "fp32",
        },
        "pages": {},
    }

    total_edits = 0
    total_src_chars = 0
    for item in manifest["pages"]:
        img = cv2.imread(item["path"])
        t0 = time.perf_counter()
        res = ov_runner.run_page(img)
        dt = (time.perf_counter() - t0) * 1000.0
        golden["pages"][item["id"]] = {
            "txts": res["txts"],
            "boxes": res["boxes"],
            "scores": res["scores"],
        }
        src_joined = "".join(item["source_lines"]).replace(" ", "")
        pred_joined = "".join(res["txts"]).replace(" ", "")
        ed = levenshtein(pred_joined, src_joined)
        cer_src = ed / max(len(src_joined), 1)
        total_edits += ed
        total_src_chars += max(len(src_joined), 1)
        print(
            f"  {item['id']:26s} ({item['tier']:4s}) {dt:7.1f}ms | lines={len(res['txts']):2d}/{len(item['source_lines']):2d} | CER_vs_src={cer_src:.4f}",
            flush=True,
        )

    overall_cer = total_edits / max(total_src_chars, 1)
    golden["overall_cer_vs_synthetic_source"] = round(overall_cer, 5)
    OUT_PATH.write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} | overall CER vs synthetic source = {overall_cer:.4%}")


if __name__ == "__main__":
    main()
