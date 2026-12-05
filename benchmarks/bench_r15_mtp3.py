import http.client, json, time, subprocess

PORT, MODEL = 18416, 'qwen4-35b-r15-mtp3'
for _ in range(180):
    try:
        c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=3)
        c.request('GET', '/health')
        r = c.getresponse(); r.read(); c.close()
        if r.status == 200: break
    except Exception: pass
    time.sleep(2)
else:
    print('TIMEOUT', flush=True); raise SystemExit(1)

def run_one(name, prompt, max_tokens=300):
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=180)
    body = json.dumps({
        'model': MODEL,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens, 'temperature': 0.0,
        'stream': True, 'stream_options': {'include_usage': True},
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
                    ch = obj.get('choices') or []
                    if ch:
                        d = ch[0].get('delta', {})
                        if d.get('content') or d.get('reasoning_content'):
                            if ttft is None: ttft = time.perf_counter() - t0
                            chunks += 1
                except Exception: pass
    t1 = time.perf_counter()
    conn.close()
    tok = comp_tok or chunks
    dec = max(t1 - t0 - (ttft or 0), 1e-6)
    print(f'[{name:14s}] tok={tok:3d} | TTFT={((ttft or 0)*1000):5.0f}ms | pure_dec={tok/dec:6.2f} tok/s | e2e={tok/(t1-t0):6.2f} tok/s', flush=True)

# warmup
run_one('Warmup', '你好，请回复OK', 16)

CASES = [
    ('T1_公文起草', '请作为市政府办公厅文秘处专家，起草一份《关于加快推进全市政务数据共享与基层减负工作的通知》，包含总体要求、四项重点任务、保障措施与督查考核机制，要求语言庄重规范、条理清晰。'),
    ('T2_纪要结构化JSON', '请将以下常务会议纪要严格提取为标准JSON数组（字段：item, lead_dept, coop_depts, budget_wan, deadline, risk_flag），只输出JSON：1.智慧停车一期扩容项目，市城管局牵头，市公安局交警支队、市国资委配合，预算1350万元，6月30日前完成，存在老旧小区协调滞后风险；2.12345热线智能派单升级，市政数局牵头，市信访局、市司法局配合，预算680万元，8月底前上线，无重大风险；3.基层医疗检验互认共享，市卫健委牵头，市医保局、市财政局配合，预算2100万元，年底前覆盖全部二级医院，存在接口改造风险。'),
    ('T3_政策窗口答疑', '政策规定：全日制硕士不超过35周岁可领1500元/月生活补贴及15万购房补贴；博士不超过40周岁；已享受公租房实物配租的不得同时领货币租房补贴；二孩家庭购房补贴上浮20%但不放宽年龄。现有36岁全日制硕士、社保8个月、无房、二孩、正租公租房的市民咨询能否领补贴，请逐条严谨答复。'),
    ('T4_公文润色改写', '请把下面口语化的区政府请示原样保留全部数字和事实，改写为规范的市政府正式请示公文：“近年来我区地下管网老化严重，一到下大雨就内涝，群众意见很大。经测算总共需要投资3.2亿元，其中区财政能筹措8000万元，资金缺口2.4亿元，恳请市政府在本月底前统筹安排专项补助资金支持雨污分流和智慧水务改造工程尽快开工。”'),
    ('T5_长文摘要', '请对以下2026年全市数字政务工作要点进行分点精炼总结，保留全部关键指标与时间节点：2026年底前实现市级依申请政务服务事项100%全程网办，高频民生事项免证办覆盖率达到95%以上，政务数据共享接口响应时延压降至200毫秒以内，跨部门联合审批时限压缩60%；2026年6月底前整合32个市直部门148张基层报表，村社区重复填报量压减50%以上；市财政安排专项资金4800万元，市本级留存1250万元，其余3550万元按因素法下达各区县，单区县最高补助620万元，区县按不低于30%配套自筹。'),
]
print('=== R15 + MTP=3 单并发 (Conc=1) 政务OA全场景实测 ===', flush=True)
for name, p in CASES:
    run_one(name, p, 300)
print('DONE_R15_MTP3', flush=True)
