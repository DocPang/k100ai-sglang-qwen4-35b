import http.client, json, time, threading, random, sys

PORT = int(sys.argv[1])
TAG = sys.argv[2]
CONCS = [int(x) for x in sys.argv[3].split(',')]

c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=10)
c.request('GET', '/v1/models')
MODEL = json.loads(c.getresponse().read())['data'][0]['id']
c.close()
print(f'=== Pareto Knee Sweep: {TAG} (port={PORT}, model={MODEL}) ===', flush=True)

def req_chat(prompt, max_tokens=160):
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=300)
    body = json.dumps({
        'model': MODEL,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens,
        'temperature': 0.0,
        'stream': True,
        'stream_options': {'include_usage': True},
    })
    t0 = time.perf_counter()
    conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    ttft, chunks, comp_tok, buf = None, 0, 0, b''
    while True:
        data = resp.read(4096)
        if not data: break
        buf += data
        while b'\n' in buf:
            line, buf = buf.split(b'\n', 1)
            line = line.strip()
            if line.startswith(b'data: ') and line != b'data: [DONE]':
                try:
                    obj = json.loads(line[6:])
                    if obj.get('usage') and obj['usage'].get('completion_tokens'):
                        comp_tok = obj['usage']['completion_tokens']
                    choices = obj.get('choices') or []
                    if choices:
                        d = choices[0].get('delta', {})
                        if d.get('content') or d.get('reasoning_content'):
                            if ttft is None: ttft = time.perf_counter() - t0
                            chunks += 1
                except Exception: pass
    t1 = time.perf_counter()
    conn.close()
    return {'ttft': ttft or (t1-t0), 'total': t1-t0, 'tokens': comp_tok or chunks}

# warmup
req_chat('你好，回复ok', 8)

for n in CONCS:
    res = [None] * n
    tag = random.randint(100000, 999999)
    def w(i):
        res[i] = req_chat(f'[膝点{tag}-{i}] 请作为市政府办公厅资深公文起草专家，针对第{i+1}号市政务数字化改革督查事项，系统撰写一份包含背景分析、推进难点、整改措施、时间节点与考核机制的详细工作报告。', 160)
    ths = [threading.Thread(target=w, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for th in ths: th.start()
    for th in ths: th.join()
    wall = time.perf_counter() - t0
    tot_tok = sum(r['tokens'] for r in res)
    avg_ttft = sum(r['ttft'] for r in res) / n
    avg_dec = sum(max(r['total'] - r['ttft'], 1e-6) for r in res) / n
    per_user = (tot_tok / n) / avg_dec
    pure_agg = per_user * n
    e2e_agg = tot_tok / wall
    print(f'[{TAG} Conc={n:2d}] TTFT={avg_ttft*1000:6.0f}ms | per_user={per_user:6.2f} tok/s | pure_dec_AGG={pure_agg:7.2f} tok/s | e2e_AGG={e2e_agg:7.2f} tok/s', flush=True)
