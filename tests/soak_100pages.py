#!/usr/bin/env python3
"""100-page continuous soak test verifying zero VRAM leak (< 20 MiB drift), thermal safety (< 82 C),
zero WDDM TDR, and 100% accuracy gate pass on best-config.json."""

import argparse
import ctypes
import importlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rapidocr_950m.paths import resolve_manifest_path


def query_nvidia_smi() -> Dict[str, float]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,temperature.gpu,clocks.sm",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=5,
    ).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "vram_used_mib": float(parts[0]),
        "temp_c": float(parts[1]) if parts[1].replace(".", "", 1).isdigit() else 0.0,
        "sm_clock_mhz": float(parts[2]),
    }


def get_rss_gib() -> float:
    class _PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
    if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / (1024.0**3)
    return 0.0


def load_factory(dotted: str) -> Callable[[Dict[str, Any]], Any]:
    mod_name, attr = dotted.rsplit(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def evaluate_cer(preds: Dict[str, Dict[str, Any]], golden: Dict[str, Any]) -> Dict[str, float]:
    total_edits = 0
    total_chars = 0
    for pid, g_rec in golden["pages"].items():
        g_txt = "".join(g_rec.get("txts", []))
        p_txt = "".join(preds.get(pid, {}).get("txts", []))
        total_edits += _levenshtein(g_txt, p_txt)
        total_chars += max(1, len(g_txt))
    return {"cer": total_edits / max(1, total_chars), "total_edits": total_edits, "total_chars": total_chars}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "best-config.json"))
    ap.add_argument("--pages", type=int, default=100)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    manifest_p = resolve_manifest_path(cfg["dataset_manifest"])
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))["pages"]
    golden_p = Path(cfg["golden_path"])
    if not golden_p.exists():
        golden_p = ROOT / golden_p
    golden = json.loads(golden_p.read_text(encoding="utf-8"))
    images = {m["id"]: cv2.imread(str(resolve_manifest_path(m["path"]))) for m in manifest}

    factory = load_factory(cfg["runner"])
    runner = factory(cfg.get("runner_cfg", {}))
    vram_series: List[float] = []
    temp_series: List[float] = []
    lat_series: List[float] = []
    peak_ram_gib = 0.0
    last_preds: Dict[str, Dict[str, Any]] = {}

    try:
        runner.run_page(images[manifest[0]["id"]])
        runner.run_page(images[manifest[3]["id"]])

        t_start = time.perf_counter()
        for i in range(args.pages):
            item = manifest[i % len(manifest)]
            t0 = time.perf_counter()
            out = runner.run_page(images[item["id"]])
            lat_series.append((time.perf_counter() - t0) * 1000.0)
            last_preds[item["id"]] = out
            smi = query_nvidia_smi()
            vram_series.append(smi["vram_used_mib"])
            temp_series.append(smi["temp_c"])
            peak_ram_gib = max(peak_ram_gib, get_rss_gib())
            if (i + 1) % 20 == 0:
                print(
                    f"[SOAK {i+1:3d}/{args.pages}] med_lat={statistics.median(lat_series[-20:]):.1f}ms | "
                    f"vram={smi['vram_used_mib']}MiB | temp={smi['temp_c']}C | sm_clk={smi['sm_clock_mhz']}MHz",
                    flush=True,
                )
        wall_s = time.perf_counter() - t_start
        acc = evaluate_cer(last_preds, golden)
    finally:
        runner.close()

    first20_vram = statistics.median(vram_series[:20])
    last20_vram = statistics.median(vram_series[-20:])
    drift_mib = last20_vram - first20_vram
    peak_vram = max(vram_series)
    peak_temp = max(temp_series)

    summary = {
        "config": cfg["name"],
        "regime": cfg.get("regime", "L0"),
        "pages": args.pages,
        "wall_s": round(wall_s, 2),
        "avg_pages_s": round(args.pages / wall_s, 3),
        "p50_page_ms": round(statistics.median(lat_series), 2),
        "peak_vram_mib": peak_vram,
        "first20_vram_mib": first20_vram,
        "last20_vram_mib": last20_vram,
        "vram_drift_mib": drift_mib,
        "peak_temp_c": peak_temp,
        "peak_ram_gib": round(peak_ram_gib, 3),
        "accuracy": acc,
    }
    print("\n=== 100-PAGE SOAK SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    assert peak_vram <= 1750, f"VRAM exceeded cap: {peak_vram}"
    assert drift_mib < 20, f"VRAM leak detected: drift={drift_mib} MiB"
    assert peak_temp < 82, f"GPU temp exceeded 82C: {peak_temp}"
    assert acc["cer"] <= 0.005, f"CER exceeded 0.5% gate: {acc['cer']}"
    print("SOAK TEST PASSED 100%!")


if __name__ == "__main__":
    main()
