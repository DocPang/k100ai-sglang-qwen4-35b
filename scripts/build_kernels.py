#!/usr/bin/env python3
"""Build all 32 native Hygon K100AI (gfx928) HIP extensions for SGLang R41 Qwen4-35B-A3B.

Run inside the DTK 26.10 + SGLang 0.5.22 container with this repo mounted at /work:
    python3 /work/scripts/build_kernels.py          # default: up to 8 parallel workers
    python3 /work/scripts/build_kernels.py -j 1     # serial build
    python3 /work/scripts/build_kernels.py --force  # rebuild even if .so already exists
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx928")

WORK_DIR = Path(os.environ.get("QWEN4_WORK_DIR", "/work"))
KERNEL_DIR = WORK_DIR / "kernels"

# (extension_name, hip_filename, build_subdir)
TARGETS = [
    # R5-R15 Core Kernels (MoE, Linear, GEMV, HC, GDN Conv)
    ("gfx928_int8_moe", "gfx928_int8_moe.hip", "ext_build"),
    ("gfx928_int8_moe_v2", "gfx928_int8_moe_v2.hip", "ext_build_moe_v2"),
    ("gfx928_int8_moe_v3", "gfx928_int8_moe_v3.hip", "ext_build_moe_v3"),
    ("gfx928_w8a16_mmac_v3", "gfx928_w8a16_mmac_v3.hip", "ext_build_w8a16_v3"),
    ("gfx928_int8_linear", "gfx928_int8_linear.hip", "ext_build_int8_linear"),
    ("gfx928_bf16_gemv", "gfx928_bf16_gemv.hip", "ext_build_bf16_gemv"),
    ("gfx928_hc_fused", "gfx928_hc_fused.hip", "ext_build_hc"),
    ("gfx928_hc_v2", "gfx928_hc_v2.hip", "ext_build_hc_v2"),
    ("gfx928_gdn_conv", "gfx928_gdn_conv.hip", "ext_build_gdn_conv"),
    ("gfx928_gdn_conv_v2", "gfx928_gdn_conv_v2.hip", "ext_build_gdn_v2"),
    # R16-R20 Kernels (QSA MQA / INT8 KV, GDN Verify, Mamba Scatter v2, Sub-warp INT8 HC)
    ("gfx928_int8_kv", "gfx928_int8_kv.hip", "ext_build_int8_kv"),
    ("gfx928_gdn_verify", "gfx928_gdn_verify.hip", "ext_build_gdn_verify"),
    ("gfx928_mamba_scatter_v2", "gfx928_mamba_scatter_v2.hip", "ext_build_mamba_scatter_v2"),
    ("gfx928_hc_sw16_r20", "gfx928_hc_sw16_r20.hip", "ext_build_hc_sw16_r20"),
    # R21-R22 Kernels (Zero-Bucket / Wave64-Bucket MoE, Early-Exit Scatter, Persistent FFN Monokernel, MTP=0 In-Place GDN)
    ("gfx928_int8_moe_r21", "gfx928_int8_moe_r21.hip", "ext_build_moe_r21"),
    ("gfx928_int8_moe_v2_r21", "gfx928_int8_moe_v2_r21.hip", "ext_build_moe_v2_r21"),
    ("gfx928_int8_moe_v3_fb_r21", "gfx928_int8_moe_v3_fb_r21.hip", "ext_build_moe_v3_fb_r21"),
    ("gfx928_mamba_scatter_v2_r21", "gfx928_mamba_scatter_v2_r21.hip", "ext_build_mamba_scatter_v2_r21"),
    ("gfx928_ffn_monokernel_r22", "gfx928_ffn_monokernel_r22.hip", "ext_build_ffn_mono_r22"),
    ("gfx928_gdn_verify_r22", "gfx928_gdn_verify_r22.hip", "ext_build_gdn_verify_r22"),
    # R23 Kernels (Barrier-Free GDN Fused Pre/Post & Optional Native HIP ReplaySSM)
    ("r23_gdnmono_gfx928", "r23_gdnmono_gfx928.hip", "ext_build_gdn_mono_r23"),
    ("r23_replayssm_gfx928", "r23_replayssm_gfx928.hip", "ext_build_replayssm_r23"),
    # R24-R25 Kernels (Wave64-Bucket MoE v3 Fallback & Native CausalConv1d + QSA MQA Prefill)
    ("gfx928_int8_moe_v3_fb_r24", "gfx928_int8_moe_v3_fb_r24.hip", "ext_build_moe_v3_fb_r24"),
    ("gfx928_prefill_r25", "gfx928_prefill_r25.hip", "ext_build_prefill_r25"),
    # R37 Kernels (Lossless Multi-Step GDN Verify, Split-K INT8 Linear, SW16 HyperConnection)
    ("gfx928_gdn_verify_r37", "gfx928_gdn_verify_r37.hip", "ext_build_gdn_verify_r37"),
    ("gfx928_hc_sw16_r37", "gfx928_hc_sw16_r37.hip", "ext_build_hc_sw16_r37"),
    ("gfx928_int8_linear_r37", "gfx928_int8_linear_r37.hip", "ext_build_int8_linear_r37"),
    # R39 Kernels (Adaptive Dual-Path MoE v4, Fused HC Mix+CombineNorm, 512-blk GDN Pre/Post, Coalesced BF16 LM Head MMAC)
    ("gfx928_int8_moe_v4_r39", "gfx928_int8_moe_v4_r39.hip", "ext_build_moe_v4_r39"),
    ("gfx928_hc_r39", "gfx928_hc_r39.hip", "ext_build_hc_r39"),
    ("r39_gdnmono_gfx928", "r39_gdnmono_gfx928.hip", "ext_build_gdn_mono_r39"),
    ("gfx928_bf16_lm_head_mmac_r39", "gfx928_bf16_lm_head_mmac_r39.hip", "ext_build_bf16_lm_head_r39"),
    # R41 Kernel (M=1..64 W8A16 BF16-MMAC + Zero-Alloc HIP Dequant)
    ("r41_w8a16_mmac", "r41_w8a16_mmac.hip", "ext_build_w8a16_r41"),
]


def _build_one(target: tuple[str, str, str], force: bool = False) -> tuple[str, str, float]:
    from torch.utils.cpp_extension import load

    name, hip_file, subdir = target
    src = KERNEL_DIR / hip_file
    if not src.is_file():
        raise FileNotFoundError(f"Missing kernel source: {src}")
    bdir = WORK_DIR / subdir
    so_path = bdir / f"{name}.so"
    if so_path.is_file() and not force:
        return (name, "CACHED", 0.0)
    bdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    load(
        name=name,
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--offload-arch=gfx928"],
        build_directory=str(bdir),
        verbose=False,
    )
    return (name, "OK", time.time() - t0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all 32 gfx928 HIP extensions.")
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel worker count (default: min(8, cpu_count))",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild extensions even when .so already exists",
    )
    args = parser.parse_args()
    jobs = max(1, args.jobs)

    # Pre-validate all sources before spawning workers
    for _, hip_file, _ in TARGETS:
        src = KERNEL_DIR / hip_file
        if not src.is_file():
            raise FileNotFoundError(f"Missing kernel source: {src}")

    t_all = time.time()
    print(f"[BUILD] Building {len(TARGETS)} gfx928 extensions (jobs={jobs}, force={args.force})...", flush=True)
    failures: list[tuple[str, str]] = []

    if jobs == 1:
        for target in TARGETS:
            try:
                name, status, dt = _build_one(target, force=args.force)
                print(f"[{status:6s}] {name:30s} ({dt:.1f}s)", flush=True)
            except Exception as exc:
                failures.append((target[0], str(exc)))
                print(f"[FAIL  ] {target[0]}: {exc}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_build_one, target, args.force): target for target in TARGETS}
            for fut in as_completed(futs):
                target = futs[fut]
                try:
                    name, status, dt = fut.result()
                    print(f"[{status:6s}] {name:30s} ({dt:.1f}s)", flush=True)
                except Exception as exc:
                    failures.append((target[0], str(exc)))
                    print(f"[FAIL  ] {target[0]}: {exc}", flush=True)

    elapsed = time.time() - t_all
    if failures:
        print(f"\nBuild failed: {len(failures)}/{len(TARGETS)} targets failed in {elapsed:.1f}s.", file=sys.stderr)
        sys.exit(1)
    print(f"\nAll {len(TARGETS)} gfx928 extensions ready in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
