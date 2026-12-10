#!/usr/bin/env python3
"""Download and optimize Ceva-IP/DPDFNet ONNX models using suyash-singh101/fast-dpdfnet.

Places optimized .onnx files into `src-tauri/models/` so Clean Mic can bundle or load them
directly with zero Python runtime dependency.

Usage:
    python scripts/prepare-fast-dpdfnet.py
    python scripts/prepare-fast-dpdfnet.py --model baseline --mode bt --chunk-frames 4
    python scripts/prepare-fast-dpdfnet.py --model dpdfnet2_48khz_hr --mode t1
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

HF_BASE = "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx"

UPSTREAM_FILES = {
    "baseline": "baseline.onnx",
    "dpdfnet2": "dpdfnet2.onnx",
    "dpdfnet4": "dpdfnet4.onnx",
    "dpdfnet8": "dpdfnet8.onnx",
    "dpdfnet2_8khz": "dpdfnet2_8khz.onnx",
    "dpdfnet2_48khz_hr": "dpdfnet2_48khz_hr.onnx",
    "dpdfnet8_48khz_hr": "dpdfnet8_48khz_hr.onnx",
}


def download_upstream(model: str, cache_dir: Path) -> Path:
    filename = UPSTREAM_FILES[model]
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / filename
    if dest.is_file() and dest.stat().st_size > 100_000:
        print(f"Using cached upstream checkpoint: {dest}")
        return dest

    url = f"{HF_BASE}/{filename}"
    print(f"Downloading {url} ...")
    tmp = dest.with_suffix(".onnx.part")
    req = urllib.request.Request(url, headers={"User-Agent": "simple-clean-mic/prepare-fast-dpdfnet"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)
    print(f"Downloaded {dest} ({dest.stat().st_size / 1_048_576:.2f} MB)")
    return dest


def atomic_export(dst: Path, fn) -> None:
    tmp = dst.with_suffix(".onnx.part")
    if tmp.exists():
        tmp.unlink()
    try:
        fn(tmp)
        if not tmp.is_file() or tmp.stat().st_size < 100_000:
            raise RuntimeError(f"Exported model {dst.name} is missing or unexpectedly small.")
        tmp.replace(dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Prepare optimized fast-dpdfnet ONNX models for Clean Mic.")
    parser.add_argument("--model", choices=sorted(UPSTREAM_FILES), default="baseline")
    parser.add_argument("--mode", choices=["all", "bt", "t1"], default="t1",
                        help="'t1' exports drop-in T=1 (default, works on all models); 'bt' exports seq_bt_v1; 'all' exports both.")
    parser.add_argument("--quant", choices=["all", "fp32", "qint8"], default="all",
                        help="Which precision variants to export (default: all).")
    parser.add_argument("--chunk-frames", type=int, default=4,
                        help="Fixed chunk frames T for QInt8 seq_bt_v1 export (4 = 40 ms, 10 = 100 ms).")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "src-tauri" / "models")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "fast-dpdfnet")
    parser.add_argument("--force", action="store_true", help="Re-export even if output .onnx already exists.")
    args = parser.parse_args()
    if args.chunk_frames < 1:
        parser.error("--chunk-frames must be >= 1")

    try:
        from fast_dpdfnet.batched_export import export_batched_baseline
        from fast_dpdfnet.graph_opt import optimize_t1_onnx
    except ImportError:
        print(
            "Error: 'fast-dpdfnet' is not installed in this Python environment.\n"
            "Install it with:\n"
            '  pip install "fast-dpdfnet[convert] @ git+https://github.com/suyash-singh101/fast-dpdfnet.git"\n',
            file=sys.stderr,
        )
        return 1

    src = download_upstream(args.model, args.cache_dir)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "dpdfnet_baseline" if args.model == "baseline" else args.model

    if args.mode in ("all", "t1"):
        if args.quant in ("all", "fp32"):
            dst = out_dir / f"{stem}_t1_fp32.onnx"
            if args.force or not dst.is_file():
                atomic_export(dst, lambda tmp: optimize_t1_onnx(src, tmp, quantize_qint8=False))
            print(f"[T=1 FP32]     {dst} ({dst.stat().st_size / 1_048_576:.2f} MB)")
        if args.quant in ("all", "qint8"):
            dst = out_dir / f"{stem}_t1_qint8.onnx"
            if args.force or not dst.is_file():
                atomic_export(dst, lambda tmp: optimize_t1_onnx(src, tmp, quantize_qint8=True))
            print(f"[T=1 PC-QInt8] {dst} ({dst.stat().st_size / 1_048_576:.2f} MB)")

    if args.mode in ("all", "bt"):
        if args.model != "baseline":
            print(
                f"Note: seq_bt_v1 batched export is only supported for 'baseline' (got '{args.model}'). "
                "Use --mode t1 for DPRNN models.",
                file=sys.stderr,
            )
            return 1 if args.mode == "bt" else 0
        if args.quant in ("all", "fp32"):
            dst = out_dir / f"{stem}_bt_fp32.onnx"
            if args.force or not dst.is_file():
                atomic_export(dst, lambda tmp: export_batched_baseline(src, tmp, pad8_simd=True))
            print(f"[Seq-BT FP32]  {dst} ({dst.stat().st_size / 1_048_576:.2f} MB)")
        if args.quant in ("all", "qint8"):
            t = args.chunk_frames
            dst = out_dir / f"{stem}_bt_t{t}_qint8.onnx"
            if args.force or not dst.is_file():
                atomic_export(dst, lambda tmp: export_batched_baseline(src, tmp, pad8_simd=True, fixed_t_qint8=t))
            print(f"[Seq-BT QInt8] {dst} ({dst.stat().st_size / 1_048_576:.2f} MB)")

    print(f"\nReady! Models written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
