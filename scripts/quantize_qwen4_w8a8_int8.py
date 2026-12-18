import argparse, os, re, json, time
import torch
from safetensors.torch import load_file, save_file

parser = argparse.ArgumentParser(description="Offline W8A8 INT8 quantization for Qwen4-35B-A3B on K100AI (gfx928).")
parser.add_argument("--src", default="/data/models/Qwen4-35B-A3B", help="Source BF16 model directory")
parser.add_argument("--dst", default="/data/models/Qwen4-35B-A3B-EXPERTS-INT8", help="Destination INT8 model directory")
args = parser.parse_args()

SRC = args.src
DST = args.dst
os.makedirs(DST, exist_ok=True)

IGNORE_PATTERNS = [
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
IGNORE_RE = [re.compile(p) for p in IGNORE_PATTERNS]

def is_ignored(module_name: str) -> bool:
    return any(r.match(module_name) for r in IGNORE_RE)

def quant_per_channel_int8(w: torch.Tensor):
    # w: [..., out, in] -> per-channel along last dim (-1)
    wf = w.to(device="cuda", dtype=torch.float32)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 127.0).to(torch.float32)
    wq = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    return wq.cpu(), scale.cpu()

idx_in = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))
shards = sorted(set(idx_in["weight_map"].values()))
new_weight_map = {}
total_bytes = 0
n_quant_experts = 0
n_quant_linears = 0
n_kept = 0
t0 = time.time()

for si, shard in enumerate(shards, 1):
    st = load_file(os.path.join(SRC, shard), device="cpu")
    out_st = {}
    for k, v in st.items():
        # Fused 3D expert tensors: ...mlp.experts.gate_up_proj / down_proj
        if (k.endswith(".mlp.experts.gate_up_proj") or k.endswith(".mlp.experts.down_proj")) and not is_ignored(k):
            wq, sc = quant_per_channel_int8(v)
            out_st[k] = wq
            out_st[k + "_scale"] = sc
            n_quant_experts += 1
        elif k.endswith(".weight") and v.ndim == 2:
            mod = k[:-len(".weight")]
            if not is_ignored(mod):
                wq, sc = quant_per_channel_int8(v)
                out_st[k] = wq
                out_st[mod + ".weight_scale"] = sc
                n_quant_linears += 1
            else:
                out_st[k] = v
                n_kept += 1
        else:
            out_st[k] = v
            n_kept += 1
    out_path = os.path.join(DST, shard)
    save_file(out_st, out_path)
    for k, v in out_st.items():
        new_weight_map[k] = shard
        total_bytes += v.numel() * v.element_size()
    if si % 5 == 0 or si == len(shards):
        print(f"[{si}/{len(shards)}] {shard} done ({time.time()-t0:.1f}s) | experts={n_quant_experts}, linears={n_quant_linears}, kept={n_kept}", flush=True)

# Write index
with open(os.path.join(DST, "model.safetensors.index.json"), "w") as f:
    json.dump({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, f, indent=2)

# Symlink non-weight/non-config files
for fname in os.listdir(SRC):
    if fname.endswith(".safetensors") or fname in ("model.safetensors.index.json", "config.json"):
        continue
    sp = os.path.join(SRC, fname)
    dp = os.path.join(DST, fname)
    if os.path.lexists(dp):
        os.unlink(dp)
    os.symlink(sp, dp)

# Write config.json (mapped to qwen4_exp + w8a8_int8)
cfg = json.load(open(os.path.join(SRC, "config.json")))
cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
cfg["model_type"] = "qwen4_exp"
cfg["text_config"]["model_type"] = "qwen4_exp_text"
if "vision_config" in cfg:
    cfg["vision_config"]["model_type"] = "qwen4_exp"
cfg["quantization_config"] = {
    "quant_method": "w8a8_int8",
    "is_dynamic": True,
    "ignore": [
        "lm_head",
        "re:.*visual.*",
        "re:.*embed_tokens.*",
        "re:.*ple.*",
        "re:.*hyper_connection.*",
        "re:.*linear_attn.*",
        "re:.*indexer.*",
        "re:.*mlp\\.gate$",
        "re:.*shared_expert_gate.*",
        "re:.*mtp.*"
    ]
}
with open(os.path.join(DST, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)

print(f"DONE in {time.time()-t0:.1f}s! Total size: {total_bytes/1e9:.2f} GB | experts={n_quant_experts}, linears={n_quant_linears}, kept={n_kept}", flush=True)
