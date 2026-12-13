#!/usr/bin/env python3
"""Generate deterministic 12-page multi-tier OCR evaluation corpus into RAPIDOCR_950M_DATASET_DIR."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from rapidocr_950m.paths import DATASET_DIR as OUT_DIR
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_CN = r"C:\Windows\Fonts\msyh.ttc"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"


def get_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_MONO if mono and Path(FONT_MONO).exists() else FONT_CN
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def render_page(
    width: int,
    height: int,
    items: list,
    bg=(252, 252, 250),
    noise_std: float = 0.0,
    seed: int = 42,
    draw_grid: bool = False,
) -> np.ndarray:
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    if draw_grid:
        for y in range(60, height - 40, 56):
            draw.line([(30, y), (width - 30, y)], fill=(190, 195, 205), width=1)
        for x in range(30, width - 30, max(220, width // 4)):
            draw.line([(x, 60), (x, height - 40)], fill=(190, 195, 205), width=1)

    for it in items:
        text = it["text"]
        x, y = it["x"], it["y"]
        size = it.get("size", 24)
        color = it.get("color", (18, 18, 22))
        rot180 = it.get("rot180", False)
        font = get_font(size, mono=it.get("mono", False))
        if not rot180:
            draw.text((x, y), text, fill=color, font=font)
        else:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0] + 16, bbox[3] - bbox[1] + 16
            patch = Image.new("RGB", (tw, th), bg)
            pdraw = ImageDraw.Draw(patch)
            pdraw.text((8 - bbox[0], 8 - bbox[1]), text, fill=color, font=font)
            patch = patch.rotate(180)
            img.paste(patch, (x, y))

    arr = np.array(img, dtype=np.float32)
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        arr = np.clip(arr + rng.normal(0.0, noise_std, arr.shape), 0, 255)
    return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR)


def build_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pages_spec = []

    # --- Tier S (3 pages): Receipts, short labels, ID cards ---
    pages_spec.append({
        "id": "S01_receipt",
        "tier": "S",
        "size": (640, 480),
        "bg": (248, 247, 240),
        "noise_std": 2.5,
        "items": [
            {"x": 40, "y": 28, "size": 28, "text": "星辰便利店 电子小票"},
            {"x": 40, "y": 82, "size": 22, "text": "单号: RX202612130089"},
            {"x": 40, "y": 132, "size": 22, "text": "美式咖啡(大) x1    18.00"},
            {"x": 40, "y": 182, "size": 22, "text": "全麦三明治 x2      29.50"},
            {"x": 40, "y": 236, "size": 24, "text": "合计实付: ￥47.50"},
            {"x": 40, "y": 296, "size": 20, "text": "2026-12-13 21:15:08 欢迎再次光临"},
        ],
    })
    pages_spec.append({
        "id": "S02_short_labels",
        "tier": "S",
        "size": (768, 512),
        "bg": (255, 255, 255),
        "noise_std": 1.0,
        "items": [
            {"x": 36, "y": 30, "size": 24, "text": "A1"},
            {"x": 220, "y": 30, "size": 24, "text": "OK"},
            {"x": 420, "y": 30, "size": 24, "text": "合格"},
            {"x": 36, "y": 110, "size": 24, "text": "SN-950M-01"},
            {"x": 360, "y": 110, "size": 24, "text": "数量: 12"},
            {"x": 36, "y": 195, "size": 24, "text": "批次: B2612"},
            {"x": 360, "y": 195, "size": 24, "text": "仓位: F-08"},
            {"x": 36, "y": 285, "size": 22, "text": "质检员: 张明"},
        ],
    })
    pages_spec.append({
        "id": "S03_serial_card",
        "tier": "S",
        "size": (800, 600),
        "bg": (244, 248, 252),
        "noise_std": 1.5,
        "items": [
            {"x": 45, "y": 40, "size": 30, "text": "硬件资产登记卡 GTX-950M"},
            {"x": 45, "y": 115, "size": 24, "text": "设备型号: NVIDIA GeForce GTX 950M (GM107)"},
            {"x": 45, "y": 180, "size": 24, "text": "显存规格: 2048 MiB 128-bit DDR3 @ 1001 MHz"},
            {"x": 45, "y": 245, "size": 24, "text": "核显协同: Intel HD Graphics 530 (FP16)"},
            {"x": 45, "y": 310, "size": 24, "text": "处理器: Intel Core i5-6300HQ 4C4T"},
            {"x": 45, "y": 385, "size": 22, "text": "资产编号: AST-2026-SH-00950"},
        ],
    })

    # --- Tier M (4 pages): 1000x800 to 1200x1600, 12-28 lines ---
    pages_spec.append({
        "id": "M01_cn_en_doc12",
        "tier": "M",
        "size": (1000, 800),
        "bg": (255, 255, 255),
        "noise_std": 0.0,
        "items": [
            {"x": 40, "y": 30 + i * 60, "size": 26, "text": txt}
            for i, txt in enumerate([
                "标题：RapidOCR PP-OCRv6 Medium 性能基线测试",
                "1. 硬件平台：GTX 950M 2GB (Maxwell sm_50) + HD 530 + i5-6300HQ",
                "2. 发票代码：031002300111 金额：￥12,850.00",
                "3. Order ID: ORD-2026-1213-950M Status: Confirmed",
                "4. 中英文混排识别测试：Throughput Optimization Pipeline v1.0",
                "5. 地址：上海市浦东新区张江高科技园区科苑路88号",
                "6. 备注：测试短行",
                "7. 2026年12月13日 21:30:00",
                "8. 字符集覆盖：简体中文、繁體中文、English、日本語テスト",
                "9. 精度门禁要求：CER < 0.5%, Box IoU >= 0.90",
                "10. 显存上限：2048 MiB (安全红线 1750 MiB)",
                "11. End of Document Summary Line 1234567890",
            ])
        ],
    })
    pages_spec.append({
        "id": "M02_mixed_lengths",
        "tier": "M",
        "size": (1100, 1200),
        "bg": (254, 254, 252),
        "noise_std": 1.5,
        "items": [
            {"x": 40, "y": 30 + i * 56, "size": 24, "text": txt}
            for i, txt in enumerate([
                "短",
                "序号 01",
                "项目名称：基于 Maxwell sm_50 架构的高吞吐异构 OCR 推理引擎研发与验证",
                "单价",
                "￥9,980.50",
                "技术栈：Visual Studio 2022 + CUDA 12.9 nvcc + cuBLAS + OpenVINO GPU.0 FP16",
                "通过",
                "检验结论：连续 100 页高密度文档浸泡测试零显存泄漏、零驱动重置",
                "A",
                "2026-12-13",
                "客户单位：上海智能计算系统实验室（张江分部）",
                "税号：91310115MA1K49X82Q",
                "开户行：招商银行上海分行张江支行 账号 1219 0884 3210 901",
                "OK",
                "备注说明：本系统同时兼容 Python API 与 rapidocr.exe 命令行工具调用",
                "总计：16 行混合长度文本测试完毕",
                "END",
                "Version 3.10.1-native-sm50",
            ])
        ],
    })
    pages_spec.append({
        "id": "M03_invoice_table",
        "tier": "M",
        "size": (1200, 1100),
        "bg": (253, 253, 250),
        "noise_std": 2.0,
        "draw_grid": True,
        "items": [
            {"x": 45, "y": 14, "size": 28, "text": "增值税电子普通发票明细表（2026年度）"},
            {"x": 45, "y": 72, "size": 22, "text": "货物或应税劳务名称"},
            {"x": 380, "y": 72, "size": 22, "text": "规格型号"},
            {"x": 650, "y": 72, "size": 22, "text": "数量"},
            {"x": 850, "y": 72, "size": 22, "text": "含税金额(元)"},
        ] + [
            {"x": col_x, "y": 130 + r * 56, "size": 21, "text": val}
            for r in range(14)
            for col_x, val in [
                (45, f"高性能视觉推理模块 #{r+1:02d}"),
                (380, f"MOD-V6M-{100+r}"),
                (650, f"{(r % 5) + 1} 套"),
                (850, f"￥{(r + 1) * 1250.50:,.2f}"),
            ]
        ],
    })
    pages_spec.append({
        "id": "M04_multilingual_dense24",
        "tier": "M",
        "size": (1200, 1500),
        "bg": (255, 255, 255),
        "noise_std": 1.0,
        "items": [
            {"x": 38, "y": 28 + i * 58, "size": 24, "text": txt}
            for i, txt in enumerate([
                "Multilingual PP-OCRv6 Medium Unified 50-Language Benchmark",
                "简体中文：深度学习推理优化必须先建立准确的屋顶线物理模型。",
                "繁體中文：透過算子融合與半精度存儲降低顯存頻寬瓶頸。",
                "日本語：高速な光学文字認識パイプラインの性能評価テスト。",
                "English: Interleaved A/B controls eliminate laptop thermal drift.",
                "Deutsch: Optimierung von neuronalen Netzen auf lokaler Hardware.",
                "Français: Évaluation rigoureuse de la précision et de la latence.",
                "Español: Sistema de inferencia heterogéneo para documentos densos.",
                "Italiano: Riduzione del trasferimento memoria tra GPU e CPU.",
                "Português: Pipeline assíncrono com aceleração de gráficos integrados.",
                "Code 01: cudaGraphLaunch(graphExec, stream); // zero WDDM launch lag",
                "Code 02: __half2 v = __ldg(ptr); float2 f = __half22float2(v);",
                "Metrics: P50=285ms, P90=310ms, Throughput=4.2 pages/s, CER=0.0002",
                "Address: Room 1408, Building B, No. 520 Innovation Ave, Shanghai",
                "Invoice No: INV-2026-12-13-88421 | Currency: CNY / USD / EUR",
                "Formula Text: Bandwidth = 1001 MHz * 2 * 16 B = 32.032 GB/s",
                "Hardware: GTX 950M (640 cores) + HD 530 (23 EUs) + i5-6300HQ (4C)",
                "Gate L0: CER delta <= 0.05%, Box IoU Recall >= 0.98",
                "Gate L1: CER delta <= 0.30%, Box Hmean delta <= 0.30%",
                "Soak Test: 100 consecutive pages, VRAM drift < 20 MiB",
                "日期时间：2026年12月13日 星期日 21时45分",
                "联系电话：+86-21-5080-9500 传真：+86-21-5080-9501",
                "电子邮箱：benchmark@rapidocr-950m.local",
                "文档尾行：第24行多语言综合测试结束。EOF-2026",
            ])
        ],
    })

    # --- Tier L (3 pages): High-res 1600x2000 to 2000x2400, 35-56 lines ---
    pages_spec.append({
        "id": "L01_a4_dense38",
        "tier": "L",
        "size": (1600, 2000),
        "bg": (253, 253, 251),
        "noise_std": 2.0,
        "items": [
            {"x": 50, "y": 32 + i * 50, "size": 24, "text": (
                f"第{i+1:02d}条 技术规范：在 GTX 950M (2GB DDR3 32GB/s) 上部署 PP-OCRv6_medium 需严格控制峰值显存 <= 1750MiB [ID:{2026000+i}]"
            )}
            for i in range(38)
        ],
    })
    pages_spec.append({
        "id": "L02_two_col_scan48",
        "tier": "L",
        "size": (1800, 2100),
        "bg": (249, 248, 244),
        "noise_std": 3.0,
        "items": [
            {"x": 45 if c == 0 else 930, "y": 40 + r * 82, "size": 23, "text": (
                f"[{'左栏' if c == 0 else '右栏'}-{r+1:02d}] RapidOCR 异构加速日志条目 Ref#{c*100+r:03d} 金额 ￥{(r+1)*318.4:.2f}"
            )}
            for r in range(24)
            for c in range(2)
        ],
    })
    pages_spec.append({
        "id": "L03_highres_2000x2400_52",
        "tier": "L",
        "size": (2000, 2400),
        "bg": (252, 252, 250),
        "noise_std": 2.0,
        "items": [
            {"x": 60, "y": 36 + i * 44, "size": 22, "text": (
                f"Line {i+1:02d} | 2000x2400 高分辨率扫描档案：PP-OCRv6_det_medium + PP-OCRv5 cls_server + PP-OCRv6_rec_medium 校验码 {0x9500+i:04X}"
            )}
            for i in range(52)
        ],
    })

    # --- Tier Edge (2 pages): 180-degree rotated lines + low-contrast/noisy/blank-region stress ---
    pages_spec.append({
        "id": "E01_rotated_180_cls",
        "tier": "Edge",
        "is_rotated_180": True,
        "size": (1000, 800),
        "bg": (255, 255, 255),
        "noise_std": 1.0,
        "items": [
            {"x": 50, "y": 40 + i * 85, "size": 28, "rot180": True, "text": txt}
            for i, txt in enumerate([
                "倒置文本测试第一行：方向分类模型必须准确翻转 180 度",
                "Upside Down Line 02: PP-LCNet_x1_0_textline_ori_cls_server",
                "倒置金额核对：人民币捌万陆仟肆佰元整 ￥86,400.00",
                "Inverted Serial Number: SN-MAXWELL-SM50-20261213",
                "倒置中文地址：北京市海淀区中关村软件园二期西扩区",
                "Rotated Gate Check: Orientation Accuracy Must Be 100%",
                "倒置日期签章：2026年12月13日 档案编号 DOC-180-OK",
                "Final Inverted Verification Line 9876543210",
            ])
        ],
    })
    pages_spec.append({
        "id": "E02_low_contrast_sparse",
        "tier": "Edge",
        "size": (1024, 1024),
        "bg": (235, 236, 238),
        "noise_std": 6.5,
        "items": [
            {"x": 60, "y": 80, "size": 26, "color": (85, 88, 92), "text": "低对比度扫描件测试：顶部文字区域（大面积空白在下）"},
            {"x": 60, "y": 150, "size": 24, "color": (92, 95, 98), "text": "Low Contrast Noisy Scan: Contract #CT-2026-950M"},
            {"x": 60, "y": 860, "size": 24, "color": (80, 84, 88), "text": "底部稀疏页脚：第 1 页 共 12 页 机密文件请勿外传"},
            {"x": 60, "y": 925, "size": 22, "color": (88, 90, 94), "text": "Footer Checksum: 7D3C02EF6C7DA8AE"},
        ],
    })

    manifest = {"version": 1, "num_pages": len(pages_spec), "pages": []}
    for idx, spec in enumerate(pages_spec):
        w, h = spec["size"]
        img = render_page(
            w,
            h,
            spec["items"],
            bg=spec["bg"],
            noise_std=spec.get("noise_std", 0.0),
            seed=1000 + idx,
            draw_grid=spec.get("draw_grid", False),
        )
        out_png = OUT_DIR / f"{spec['id']}.png"
        cv2.imwrite(str(out_png), img)
        manifest["pages"].append({
            "id": spec["id"],
            "tier": spec["tier"],
            "width": w,
            "height": h,
            "path": str(out_png),
            "is_rotated_180": spec.get("is_rotated_180", False),
            "expect_non_empty": True,
            "source_lines": [it["text"] for it in spec["items"]],
        })

    mpath = OUT_DIR / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(pages_spec)} deterministic pages -> {mpath}")


if __name__ == "__main__":
    build_all()
