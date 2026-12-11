#!/usr/bin/env python3
"""Build all 24 native Hygon K100AI (gfx928) HIP extensions for SGLang R35 Qwen4-35B-A3B.

Run inside the DTK 26.10 + SGLang 0.5.22 container with this repo mounted at /work:
    python3 /work/scripts/build_kernels.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from torch.utils.cpp_extension import load

WORK_DIR = Path(os.environ.get("QWEN4_WORK_DIR", "/work"))
KERNEL_DIR = WORK_DIR / "kernels"

# (extension_name, hip_filename, build_subdir)
TARGETS = [
    # R5–R15 Core Kernels (MoE, Linear, GEMV, HC, GDN Conv)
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
    # R16–R20 Kernels (QSA MQA / INT8 KV, GDN Verify, Mamba Scatter v2, Sub-warp INT8 HC)
    ("gfx928_int8_kv", "gfx928_int8_kv.hip", "ext_build_int8_kv"),
    ("gfx928_gdn_verify", "gfx928_gdn_verify.hip", "ext_build_gdn_verify"),
    ("gfx928_mamba_scatter_v2", "gfx928_mamba_scatter_v2.hip", "ext_build_mamba_scatter_v2"),
    ("gfx928_hc_sw16_r20", "gfx928_hc_sw16_r20.hip", "ext_build_hc_sw16_r20"),
    # R21–R22 Kernels (Zero-Bucket / Wave64-Bucket MoE, Early-Exit Scatter, Persistent FFN Monokernel, MTP=0 In-Place GDN)
    ("gfx928_int8_moe_r21", "gfx928_int8_moe_r21.hip", "ext_build_moe_r21"),
    ("gfx928_int8_moe_v2_r21", "gfx928_int8_moe_v2_r21.hip", "ext_build_moe_v2_r21"),
    ("gfx928_int8_moe_v3_fb_r21", "gfx928_int8_moe_v3_fb_r21.hip", "ext_build_moe_v3_fb_r21"),
    ("gfx928_mamba_scatter_v2_r21", "gfx928_mamba_scatter_v2_r21.hip", "ext_build_mamba_scatter_v2_r21"),
    ("gfx928_ffn_monokernel_r22", "gfx928_ffn_monokernel_r22.hip", "ext_build_ffn_mono_r22"),
    ("gfx928_gdn_verify_r22", "gfx928_gdn_verify_r22.hip", "ext_build_gdn_verify_r22"),
    # R23 Kernels (Barrier-Free GDN Fused Pre/Post & Optional Native HIP ReplaySSM)
    ("r23_gdnmono_gfx928", "r23_gdnmono_gfx928.hip", "ext_build_gdn_mono_r23"),
    ("r23_replayssm_gfx928", "r23_replayssm_gfx928.hip", "ext_build_replayssm_r23"),
    # R24–R25 Kernels (Wave64-Bucket MoE v3 Fallback & Native CausalConv1d + QSA MQA Prefill)
    ("gfx928_int8_moe_v3_fb_r24", "gfx928_int8_moe_v3_fb_r24.hip", "ext_build_moe_v3_fb_r24"),
    ("gfx928_prefill_r25", "gfx928_prefill_r25.hip", "ext_build_prefill_r25"),
]


def main() -> None:
    t_all = time.time()
    for name, hip_file, subdir in TARGETS:
        src = KERNEL_DIR / hip_file
        if not src.is_file():
            raise FileNotFoundError(f"Missing kernel source: {src}")
        bdir = WORK_DIR / subdir
        bdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"[BUILD] {name} ({src.name}) -> {bdir}/{name}.so ...", flush=True)
        load(
            name=name,
            sources=[str(src)],
            extra_cuda_cflags=["-O3", "--offload-arch=gfx928"],
            build_directory=str(bdir),
            verbose=False,
        )
        print(f"[OK]    {name} built in {time.time() - t0:.1f}s", flush=True)
    print(f"\nAll {len(TARGETS)} gfx928 extensions built in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
