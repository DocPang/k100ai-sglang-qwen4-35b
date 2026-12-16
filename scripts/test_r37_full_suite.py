import concurrent.futures
import http.client
import json
import random
import re
import string
import sys
import time

HOST = "127.0.0.1"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18498
MODEL = "Qwen4-35B-A3B"

def http_req(method, path, payload=None, timeout=600):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    status = resp.status
    conn.close()
    return status, raw

def chat_once(messages, max_tokens=256, temperature=0.0, enable_thinking=False, tools=None, timeout=600):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools is not None:
        payload["tools"] = tools
    t0 = time.perf_counter()
    st, raw = http_req("POST", "/v1/chat/completions", payload, timeout=timeout)
    dt = time.perf_counter() - t0
    if st != 200:
        return {"ok": False, "status": st, "err": raw[:300], "dt": dt}
    data = json.loads(raw)
    msg = data["choices"][0]["message"]
    usage = data.get("usage", {})
    return {
        "ok": True,
        "dt": dt,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": data["choices"][0].get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }

def chat_stream(messages, max_tokens=256, temperature=0.0, enable_thinking=False, tools=None, timeout=600):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if tools is not None:
        payload["tools"] = tools
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode("utf-8"),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")[:300]
        conn.close()
        return {"ok": False, "status": resp.status, "err": err}
    ttft = None
    chunks = 0
    content_parts = []
    tc_name = ""
    tc_args = []
    usage = {}
    buf = b""
    while True:
        chunk = resp.read(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line or not line.startswith(b"data: "):
                continue
            data_str = line[6:].decode("utf-8", errors="replace")
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    content_parts.append(txt)
                if delta.get("tool_calls"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    for tc in delta["tool_calls"]:
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            tc_name = fn["name"]
                        if fn.get("arguments"):
                            tc_args.append(fn["arguments"])
    t_end = time.perf_counter()
    conn.close()
    dt = t_end - t0
    if ttft is None:
        ttft = dt
    ctok = usage.get("completion_tokens", chunks)
    ptok = usage.get("prompt_tokens", 0)
    dec_t = max(dt - ttft, 1e-6)
    return {
        "ok": True,
        "dt": dt,
        "ttft": ttft,
        "dec_t": dec_t,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "e2e_tps": ctok / dt if dt > 0 else 0.0,
        "dec_tps": max(ctok - 1, 1) / dec_t,
        "content": "".join(content_parts),
        "tc_name": tc_name,
        "tc_args": "".join(tc_args),
    }

def scrape_metrics():
    st, raw = http_req("GET", "/metrics", timeout=30)
    out = {}
    if st != 200:
        return out
    for line in raw.splitlines():
        if line.startswith("#"):
            continue
        for key in ("sglang:spec_accept_length", "sglang:spec_accept_rate", "sglang:cache_hit_rate", "sglang:token_usage"):
            if line.startswith(key):
                parts = line.split()
                if len(parts) >= 2:
                    out[key] = parts[-1]
    return out

def rand_code(prefix):
    return f"{prefix}-{random.randint(1000,9999)}-{''.join(random.choices(string.ascii_uppercase, k=5))}"

def make_haystack(target_tokens, needle_code, depth=0.5):
    nonce = ''.join(random.choices(string.ascii_lowercase + string.digits, k=6))
    unit = (f"Entry {nonce}: Gardening in temperate climates benefits from seasonal soil testing, "
            f"compost enrichment, drip irrigation scheduling, and native pollinator plants across spring and autumn beds.\n")
    n_lines = max(20, int(target_tokens / 36))
    mid = int(n_lines * depth)
    needle = f"Note {nonce}: The lucky conference badge number for the annual robotics symposium is {needle_code}.\n"
    lines = [unit] * mid + [needle] + [unit] * (n_lines - mid)
    return ("Below are archived gardening notes with one symposium note mixed in.\n\n"
            + "".join(lines)
            + "\nQuestion: What is the lucky conference badge number for the annual robotics symposium? Output ONLY the badge number.")

summary = []
def record(name, passed, detail):
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name}: {detail}", flush=True)
    summary.append((name, passed, detail))

print("================ PART A: GITHUB RELEASE (r23_eval_port) ================", flush=True)
st, raw = http_req("GET", "/health")
record("A1_Health", st == 200, f"HTTP {st}")

r = chat_once([{"role": "user", "content": "用一句话解释什么是梯度下降，然后计算 17*23=？"}], max_tokens=128, enable_thinking=False)
ok = r["ok"] and ("391" in r["content"]) and ("</think>" not in r["content"])
record("A2_Sanity_Arith", ok, f"tok={r.get('completion_tokens')}, {r.get('completion_tokens',0)/max(r.get('dt',1),1e-6):.1f} tok/s, ans={r.get('content','')[:80]!r}")

r = chat_once([{"role": "user", "content": "求解方程 x^2 - 5x + 6 = 0 并验证两个根，写出详细步骤。"}], max_tokens=1024, enable_thinking=True)
ok = r["ok"] and len(r["reasoning"]) > 10 and ("2" in r["content"] and "3" in r["content"])
record("A3_Math_Think_C1", ok, f"tok={r.get('completion_tokens')}, E2E={r.get('completion_tokens',0)/max(r.get('dt',1),1e-6):.1f} tok/s, think_len={len(r.get('reasoning',''))}, content_len={len(r.get('content',''))}")

PROMPTS = [
    "请详细解释操作系统中的虚拟内存、页表和多级页表机制，以及TLB的作用。",
    "请用Python编写一个线程安全的带TTL过期机制的LRU缓存类，并附带简要复杂度分析。",
    "请阐述分布式一致性协议Raft中的Leader选举、日志复制与安全性保证。",
    "请解释Transformer架构中自注意力机制的计算过程、KV Cache的原理及显存占用分析。",
]

print("\n--- A4: Streaming SSE Concurrency Sweep (C=1,4,8,16,24, max_tokens=256) ---", flush=True)
for C in [1, 4, 8, 16, 24]:
    # Warmup small? No, direct sweep as in r23_eval_port
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
        futs = [ex.submit(chat_stream, [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}], 256, 0.0, False) for i in range(C)]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    oks = [x for x in res if x["ok"]]
    tot_tok = sum(x["completion_tokens"] for x in oks)
    e2e_agg = tot_tok / wall if wall > 0 else 0
    dec_req_avg = sum(x["dec_tps"] for x in oks) / max(len(oks), 1)
    dec_agg = dec_req_avg * len(oks)
    ttfts = sorted(x["ttft"] * 1000 for x in oks)
    ttft_avg = sum(ttfts) / max(len(ttfts), 1)
    ttft_p95 = ttfts[min(int(len(ttfts) * 0.95), len(ttfts) - 1)] if ttfts else 0
    record(f"A4_SSE_C{C}", len(oks) == C,
           f"{len(oks)}/{C} OK | wall={wall:.2f}s | E2E_agg={e2e_agg:.1f} tok/s | dec_agg={dec_agg:.1f} | dec/req={dec_req_avg:.1f} | TTFT_avg={ttft_avg:.0f}ms p95={ttft_p95:.0f}ms")

m = scrape_metrics()
record("A5_Metrics_Spec", "sglang:spec_accept_length" in m, f"metrics={m}")

print("\n================ PART C: FUNCTIONAL & STABILITY TESTS ================", flush=True)
# C1: Reasoning parser strict separation
r_on = chat_once([{"role": "user", "content": "一个农夫有17只羊，除了9只以外都跑了，还剩几只？"}], max_tokens=256, enable_thinking=True)
r_off = chat_once([{"role": "user", "content": "一个农夫有17只羊，除了9只以外都跑了，还剩几只？"}], max_tokens=128, enable_thinking=False)
ok_c1 = (r_on["ok"] and len(r_on["reasoning"]) > 5 and "9" in r_on["content"] and "</think>" not in r_on["content"]
         and r_off["ok"] and len(r_off["reasoning"]) == 0 and "9" in r_off["content"] and "</think>" not in r_off["content"])
record("C1_Reasoning_Parser", ok_c1, f"ON(reason={len(r_on.get('reasoning',''))}, ans={r_on.get('content','')[:40]!r}) | OFF(reason={len(r_off.get('reasoning',''))}, ans={r_off.get('content','')[:40]!r})")

# C2: Tool calling (non-stream + stream)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的实时天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["city"]
            }
        }
    }
]
rt_ns = chat_once([{"role": "user", "content": "请调用工具查询北京今天的摄氏温度天气。"}], max_tokens=128, enable_thinking=False, tools=TOOLS)
tc_ok_ns = False
tc_ns_detail = ""
if rt_ns["ok"] and rt_ns["tool_calls"]:
    fn = rt_ns["tool_calls"][0].get("function", {})
    try:
        args = json.loads(fn.get("arguments", "{}"))
        tc_ok_ns = (fn.get("name") == "get_weather") and ("北京" in str(args.get("city", "")) or "Beijing" in str(args.get("city", "")))
        tc_ns_detail = f"{fn.get('name')}({args})"
    except Exception as e:
        tc_ns_detail = f"json_err:{e}"
else:
    tc_ns_detail = f"no_tc content={rt_ns.get('content','')[:60]!r}"

rt_s = chat_stream([{"role": "user", "content": "请调用工具查询上海今天的摄氏温度天气。"}], max_tokens=128, enable_thinking=False, tools=TOOLS)
tc_ok_s = False
tc_s_detail = ""
if rt_s["ok"] and rt_s["tc_name"]:
    try:
        args_s = json.loads(rt_s["tc_args"])
        tc_ok_s = (rt_s["tc_name"] == "get_weather") and ("上海" in str(args_s.get("city", "")) or "Shanghai" in str(args_s.get("city", "")))
        tc_s_detail = f"{rt_s['tc_name']}({args_s})"
    except Exception as e:
        tc_s_detail = f"json_err:{e} raw={rt_s['tc_args']!r}"
else:
    tc_s_detail = f"no_tc_stream content={rt_s.get('content','')[:60]!r}"
record("C2_Tool_Calling", tc_ok_ns and tc_ok_s, f"non_stream={tc_ns_detail} | stream={tc_s_detail}")

# C3: Multi-Turn Radix Cache + QSA Ring16 Consistency (5 turns, ~4K prefix)
c_a, c_b, c_g = rand_code("ALPHA"), rand_code("BETA"), rand_code("GAMMA")
nonce_mt = ''.join(random.choices(string.ascii_lowercase, k=6))
filler_mt = f"[{nonce_mt}] System telemetry audit log entry verifying QSA Ring16 pending buffer consistency and GDN recurrent state precision.\n" * 160
sys_doc = f"Archive Document ({nonce_mt}):\nFact 1: CODE_ALPHA = {c_a}\n" + filler_mt + f"\nFact 2: CODE_BETA = {c_b}\n" + filler_mt + f"\nFact 3: CODE_GAMMA = {c_g}\n"
msgs = [{"role": "system", "content": sys_doc}]
turn_qs = [
    ("What is CODE_ALPHA? Reply with only the code.", [c_a]),
    ("What is CODE_BETA? Reply with only the code.", [c_b]),
    ("What is CODE_GAMMA? Reply with only the code.", [c_g]),
    ("Output CODE_ALPHA and CODE_BETA separated by a space.", [c_a, c_b]),
    ("List all three codes in reverse order: GAMMA, BETA, ALPHA.", [c_g, c_b, c_a]),
]
mt_ok = True
mt_ttfts = []
for idx, (q, expected) in enumerate(turn_qs, 1):
    msgs.append({"role": "user", "content": q})
    rs = chat_stream(msgs, max_tokens=64, enable_thinking=False)
    mt_ttfts.append(round(rs.get("ttft", 0) * 1000, 1))
    if not rs["ok"] or any(e not in rs["content"] for e in expected):
        mt_ok = False
    msgs.append({"role": "assistant", "content": rs.get("content", "")})
cache_speedup = (mt_ttfts[0] > mt_ttfts[1] * 1.5) if len(mt_ttfts) >= 2 and mt_ttfts[1] > 0 else False
record("C3_MultiTurn_PrefixCache", mt_ok, f"5/5 recall={mt_ok}, TTFT_ms={mt_ttfts}, prefix_hit_speedup={cache_speedup}")

# C4: Long Generation (1024 tokens) Anti-Loop & UTF-8 Integrity
r_lg = chat_stream([{"role": "user", "content": "请系统性地撰写一篇关于Linux高并发网络编程中epoll与io_uring架构对比、内核实现原理、零拷贝技术以及性能调优实战的深度技术文档。"}], max_tokens=1024, enable_thinking=False)
txt = r_lg.get("content", "")
# Check pathological prose repetition (excluding Markdown/ASCII table borders)
has_loop = False
if len(txt) > 200:
    for i in range(0, len(txt) - 60, 30):
        sub = txt[i:i+60]
        if sub.count("-") > 20 or sub.count("=") > 20 or sub.count("|") > 6 or sub.count("─") > 15:
            continue
        if txt.count(sub) >= 4:
            has_loop = True
            break
ok_c4 = r_lg["ok"] and r_lg["completion_tokens"] >= 800 and (not has_loop) and ("\ufffd" not in txt)
record("C4_LongGen_1024", ok_c4, f"tok={r_lg.get('completion_tokens')}, E2E={r_lg.get('e2e_tps',0):.1f} tok/s, dec={r_lg.get('dec_tps',0):.1f} tok/s, loop={has_loop}")

# C5: Mixed Short/Long Concurrent Batch Stress (C=8: 4 short + 4x 4K)
mixed_jobs = []
for i in range(4):
    mixed_jobs.append(([{"role": "user", "content": PROMPTS[i]}], 128))
for i in range(4):
    code_m = rand_code(f"MIX{i}")
    mixed_jobs.append(([{"role": "user", "content": make_haystack(4000, code_m)}], 64))
t0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(chat_stream, m_msgs, mt, 0.0, False) for m_msgs, mt in mixed_jobs]
    m_res = [f.result() for f in futs]
wall_m = time.perf_counter() - t0
ok_m = sum(1 for x in m_res if x["ok"])
record("C5_Mixed_Ragged_C8", ok_m == 8, f"{ok_m}/8 OK | wall={wall_m:.2f}s | ptoks={[x.get('prompt_tokens',0) for x in m_res]}")

# C6: Multimodal Vision (VL) E2E Smoke Test
import base64, struct, zlib
def _make_rb_png(w=128, h=128):
    def _chk(ct, d):
        c = ct + d
        return struct.pack(">I", len(d)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend((b"\xff\x00\x00" if y < h // 2 else b"\x00\x00\xff") * w)
    return b"\x89PNG\r\n\x1a\n" + _chk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + _chk(b"IDAT", zlib.compress(bytes(raw))) + _chk(b"IEND", b"")
_vl_b64 = base64.b64encode(_make_rb_png()).decode()
r_vl = chat_once([{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_vl_b64}"}},
    {"type": "text", "text": "这张图片上半部分和下半部分分别是什么颜色？请简短回答。"},
]}], max_tokens=64, enable_thinking=False)
ok_vl = r_vl["ok"] and ("红" in r_vl["content"] or "red" in r_vl["content"].lower()) and ("蓝" in r_vl["content"] or "blue" in r_vl["content"].lower())
record("C6_Vision_VL", ok_vl, f"dt={r_vl.get('dt',0):.2f}s | ans={r_vl.get('content','').strip()[:60]!r}")


print("\n================ PART B: LONG-CONTEXT & NEEDLE (64K / 128K / 256K) ================", flush=True)
for target_k in [64, 128, 256]:
    code = rand_code(f"NIAH{target_k}K")
    prompt = make_haystack(target_k * 1000, code, depth=0.5)
    t0 = time.perf_counter()
    rs = chat_stream([{"role": "user", "content": prompt}], max_tokens=48, enable_thinking=False, timeout=900)
    if rs["ok"]:
        recalled = code in rs["content"]
        ptok = rs["prompt_tokens"]
        prefill_tps = ptok / max(rs["ttft"], 1e-6)
        record(f"B_NIAH_{target_k}K", recalled, f"ptok={ptok} | TTFT={rs['ttft']:.2f}s | prefill={prefill_tps:.0f} tok/s | recall={recalled} | out={rs['content'].strip()[:60]!r}")
    else:
        record(f"B_NIAH_{target_k}K", False, f"ERR: {rs}")

m_end = scrape_metrics()
print(f"\nFinal /metrics: {m_end}", flush=True)
passed_cnt = sum(1 for _, ok, _ in summary if ok)
print(f"\n=== OVERALL SUMMARY: {passed_cnt}/{len(summary)} PASSED ===", flush=True)
