#!/usr/bin/env python3
"""Offline per-channel W8A8 INT8 quantization for Qwen4-35B-A3B on Hygon K100AI (SGLang R35).

Default mode produces the production EXPERTS-INT8 checkpoint (only routed MoE experts
are quantized to symmetric per-channel INT8; attention, shared experts, GDN linear
attention, hyper-connections, vision tower, embeddings, lm_head, PLE, and MTP remain BF16).
"""

import argparse
import json
import os
import re
import time
import torch
from safetensors.torch import load_file, save_file


BASE_IGNORE_PATTERNS = [
    r"^lm_head$",
    r".*visual.*",
    r".*embed_tokens.*",
    r".*ple.*",
    r".*hyper_connection.*",
    r".*linear_attn.*",
    r".*indexer.*",
    r".*mlp\.gate$",
    r".*shared_expert_gate.*",
    r".*mtp.*",
]

EXPERTS_ONLY_EXTRA_IGNORE = [
    r".*shared_expert.*",
    r".*self_attn.*",
]

BASE_CONFIG_IGNORE = [
    "lm_head",
    "re:.*visual.*",
    "re:.*embed_tokens.*",
    "re:.*ple.*",
    "re:.*hyper_connection.*",
    "re:.*linear_attn.*",
    "re:.*indexer.*",
    "re:.*mlp\.gate$",
    "re:.*shared_expert_gate.*",
    "re:.*mtp.*",
]

EXPERTS_ONLY_CONFIG_IGNORE = [
    "re:.*shared_expert.*",
    "re:.*self_attn.*",
]


def quant_per_channel_int8(w: torch.Tensor, device: str):
    # w: [..., out, in] -> symmetric per-channel INT8 along last dim (-1)
    wf = w.to(device=device, dtype=torch.float32)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 127.0).to(torch.float32)
    wq = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    return wq.cpu().contiguous(), scale.cpu().contiguous()


def main():
    parser = argparse.ArgumentParser(description="Quantize Qwen4-35B-A3B BF16 to SGLang native w8a8_int8 (EXPERTS-INT8 by default)")
    parser.add_argument("--src", default="/data/models/Qwen4-35B-A3B", help="Source BF16 checkpoint directory")
    parser.add_argument("--dst", default="/data/models/Qwen4-35B-A3B-EXPERTS-INT8", help="Output INT8 checkpoint directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device (cuda or cpu)")
    parser.add_argument("--quantize-dense", action="store_true", help="Also quantize self_attn and shared_expert linear layers")
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    ignore_patterns = list(BASE_IGNORE_PATTERNS)
    config_ignore = list(BASE_CONFIG_IGNORE)
    if not args.quantize_dense:
        ignore_patterns.extend(EXPERTS_ONLY_EXTRA_IGNORE)
        config_ignore.extend(EXPERTS_ONLY_CONFIG_IGNORE)

    ignore_re = [re.compile(p) for p in ignore_patterns]

    def is_ignored(module_name: str) -> bool:
        return any(r.match(module_name) for r in ignore_re)

    with open(os.path.join(args.src, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        idx_in = json.load(f)
    shards = sorted(set(idx_in["weight_map"].values()))

    new_weight_map = {}
    total_bytes = 0
    n_quant_experts = 0
    n_quant_linears = 0
    n_kept = 0
    t0 = time.time()

    mode_label = "FULL-W8A8-INT8" if args.quantize_dense else "EXPERTS-INT8"
    print(f"Starting {mode_label} quantization: {args.src} -> {args.dst} (device={args.device})", flush=True)

    for si, shard in enumerate(shards, 1):
        st = load_file(os.path.join(args.src, shard), device="cpu")
        out_st = {}
        for k, v in st.items():
            if (k.endswith(".mlp.experts.gate_up_proj") or k.endswith(".mlp.experts.down_proj")) and not is_ignored(k):
                wq, sc = quant_per_channel_int8(v, args.device)
                out_st[k] = wq
                out_st[k + "_scale"] = sc
                n_quant_experts += 1
            elif k.endswith(".weight") and v.ndim == 2:
                mod = k[:-len(".weight")]
                if not is_ignored(mod):
                    wq, sc = quant_per_channel_int8(v, args.device)
                    out_st[k] = wq
                    out_st[mod + ".weight_scale"] = sc
                    n_quant_linears += 1
                else:
                    out_st[k] = v
                    n_kept += 1
            else:
                out_st[k] = v
                n_kept += 1

        out_path = os.path.join(args.dst, shard)
        save_file(out_st, out_path)
        for k, v in out_st.items():
            new_weight_map[k] = shard
            total_bytes += v.numel() * v.element_size()

        if si % 5 == 0 or si == len(shards):
            print(
                f"[{si}/{len(shards)}] {shard} done ({time.time() - t0:.1f}s) | "
                f"experts={n_quant_experts}, linears={n_quant_linears}, kept={n_kept}",
                flush=True,
            )

    with open(os.path.join(args.dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, f, indent=2)

    for fname in os.listdir(args.src):
        if fname.endswith(".safetensors") or fname in ("model.safetensors.index.json", "config.json", ".cache"):
            continue
        sp = os.path.join(args.src, fname)
        dp = os.path.join(args.dst, fname)
        if os.path.lexists(dp):
            os.unlink(dp)
        os.symlink(sp, dp)

    with open(os.path.join(args.src, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    cfg["model_type"] = "qwen4_exp"
    if "text_config" in cfg:
        cfg["text_config"]["model_type"] = "qwen4_exp_text"
    if "vision_config" in cfg:
        cfg["vision_config"]["model_type"] = "qwen4_exp"
    cfg["quantization_config"] = {
        "quant_method": "w8a8_int8",
        "is_dynamic": True,
        "ignore": config_ignore,
    }
    with open(os.path.join(args.dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(
        f"DONE ({mode_label}) in {time.time() - t0:.1f}s | Total size: {total_bytes / 1e9:.2f} GB | "
        f"experts={n_quant_experts}, linears={n_quant_linears}, kept={n_kept}",
        flush=True,
    )


if __name__ == "__main__":
    main()
