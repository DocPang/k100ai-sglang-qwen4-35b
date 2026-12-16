import os, sys, time, torch

sys.path.insert(0, '/tmp/r36_lab/build_gdn_verify_r37')
sys.path.insert(0, '/tmp/r36_lab/build_hc_r37')
sys.path.insert(0, '/tmp/r36_lab/build_int8_linear_r37')
sys.path.insert(0, '/data/qwen4-lab/build_gdn_r22')
sys.path.insert(0, '/data/qwen4-lab/build_hc_r20')
sys.path.insert(0, '/data/qwen4-lab/build_int8_linear')

import gfx928_gdn_verify_r37 as gdn_r37
import gfx928_hc_sw16_r37 as hc_r37
import gfx928_int8_linear_r37 as lin_r37

# Locate reference .so modules
import glob, importlib.util
def load_so(patterns, mod_name):
    for p in patterns:
        matches = glob.glob(p)
        if matches:
            spec = importlib.util.spec_from_file_location(os.path.basename(matches[0]).split('.')[0], matches[0])
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    raise FileNotFoundError(f"Could not find {mod_name} in {patterns}")

gdn_r22 = load_so(['/data/qwen4-lab/**/gfx928_gdn*r22*.so', '/data/qwen4-lab/**/*gdn*.so'], 'gfx928_gdn_r22')
hc_r20 = load_so(['/data/qwen4-lab/**/gfx928_hc_sw16*.so'], 'gfx928_hc_sw16')
lin_old = load_so(['/data/qwen4-lab/**/gfx928_int8_linear*.so'], 'gfx928_int8_linear')

dev = torch.device('cuda:0')
torch.manual_seed(42)

print("=== [Unit 1] gfx928_gdn_verify_r37 edge shapes ===")
gdn_cases = [
    (1, 1, 1), (1, 2, 2), (1, 4, 4), (1, 6, 6), (1, 8, 8),
    (2, 4, 4), (2, 6, 6), (4, 4, 4), (4, 6, 6), (8, 4, 4), (8, 6, 6),
    (1, 6, 1), (4, 6, 1),  # cache_steps=1 in-place mode!
]
gdn_pass = 0
for B, T, cs in gdn_cases:
    total_T = B * T
    A_log = torch.randn(32, dtype=torch.float32, device=dev)
    dt_bias = torch.randn(32, dtype=torch.float32, device=dev)
    q = torch.randn(1, total_T, 16, 128, dtype=torch.bfloat16, device=dev)
    k = torch.randn(1, total_T, 16, 128, dtype=torch.bfloat16, device=dev)
    v = torch.randn(1, total_T, 32, 128, dtype=torch.bfloat16, device=dev)
    a = torch.randn(1, total_T, 32, dtype=torch.bfloat16, device=dev)
    b = torch.randn(1, total_T, 32, dtype=torch.bfloat16, device=dev)
    state1 = torch.randn(16, 32, 128, 128, dtype=torch.bfloat16, device=dev)
    state2 = state1.clone()
    inter1 = torch.zeros(16, max(cs, 1), 32, 128, 128, dtype=torch.bfloat16, device=dev)
    inter2 = torch.zeros(16, max(cs, 1), 32, 128, 128, dtype=torch.bfloat16, device=dev)
    h0_idx = torch.arange(1, B+1, dtype=torch.int32, device=dev)
    cu_seq = torch.arange(0, total_T+1, T, dtype=torch.int32, device=dev)
    in_idx = torch.arange(1, B+1, dtype=torch.int32, device=dev)

    ref = gdn_r22.gdn_target_verify(A_log, dt_bias, q, k, v, a, b, state1, h0_idx, cu_seq, inter1, in_idx, cs, 128**-0.5, True)
    out = gdn_r37.gdn_target_verify(A_log, dt_bias, q, k, v, a, b, state2, h0_idx, cu_seq, inter2, in_idx, cs, 128**-0.5, True)
    assert torch.isfinite(out).all(), f"NaN/Inf in gdn out B={B},T={T},cs={cs}"
    cos_o = torch.nn.functional.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
    if cs > 1:
        cos_s = torch.nn.functional.cosine_similarity(inter1[1:B+1].float().flatten(), inter2[1:B+1].float().flatten(), dim=0).item()
    else:
        cos_s = torch.nn.functional.cosine_similarity(state1[1:B+1].float().flatten(), state2[1:B+1].float().flatten(), dim=0).item()
    ok = (cos_o > 0.9999) and (cos_s > 0.9999)
    assert ok, f"GDN mismatch B={B},T={T},cs={cs}: cos_o={cos_o}, cos_s={cos_s}"
    gdn_pass += 1
print(f"GDN PASS: {gdn_pass}/{len(gdn_cases)} shapes (min cos > 0.9999, 0 NaN/Inf)")

print("=== [Unit 2] gfx928_hc_sw16_r37 edge shapes ===")
hc_ms = [1, 2, 3, 4, 5, 6, 7, 8]
min_cos, max_e = 1.0, 0.0
wd = torch.randn(256, 8192, dtype=torch.bfloat16, device=dev) * 0.02
wu = torch.randn(8192, 256, dtype=torch.bfloat16, device=dev) * 0.02
wd_s = (wd.float().abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
wd_q = torch.round(wd.float() / wd_s[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
wu_s = (wu.float().abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
wu_q = torch.round(wu.float() / wu_s[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
for M in hc_ms:
    x = torch.randn(M, 8192, dtype=torch.bfloat16, device=dev)
    ref = hc_r20.hc_mix_sw16(x, wd, wu_q, wu_s)
    out = hc_r37.hc_mix_sw16_i8down(x, wd_q, wd_s, wu_q, wu_s)
    assert torch.isfinite(out).all(), f"NaN/Inf in hc M={M}"
    cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
    me = (ref.float() - out.float()).abs().max().item()
    min_cos = min(min_cos, cos)
    max_e = max(max_e, me)
    assert cos > 0.9999, f"HC mismatch M={M}: cos={cos}"
print(f"HC PASS: {len(hc_ms)}/{len(hc_ms)} shapes (M=1..32, min_cos={min_cos:.6f}, max_err={max_e:.4f}, 0 NaN/Inf)")

print("=== [Unit 3] gfx928_int8_linear_r37 edge shapes ===")
lin_shapes = [
    (512, 2048), (2048, 1024), (2048, 2048), (2048, 4096),
    (2048, 6144), (2048, 8192), (4096, 2048), (10240, 2048),
]
lin_ms = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24]
total_lin = 0
min_lcos = 1.0
for K, N in lin_shapes:
    w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02
    ws = (w.float().abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
    wq = torch.round(w.float() / ws[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
    for M in lin_ms:
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        ref = lin_old.forward(x, wq, ws)
        out = lin_r37.forward(x, wq, ws)
        assert torch.isfinite(out).all(), f"NaN/Inf in lin M={M},K={K},N={N}"
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
        min_lcos = min(min_lcos, cos)
        assert cos > 0.9999, f"LIN mismatch M={M},K={K},N={N}: cos={cos}"
        total_lin += 1
print(f"INT8_LINEAR PASS: {total_lin}/{len(lin_shapes)*len(lin_ms)} shapes (min_cos={min_lcos:.6f}, 0 NaN/Inf)")
print("ALL_R37_KERNEL_UNITS_PASSED")
