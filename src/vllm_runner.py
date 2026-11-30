"""Offline evaluation of one model on a GPU node: start one `vllm serve` per visible GPU and stream a request JSONL through it.

Requests JSONL, one object per line:
    {"uid": str, "prompt": str (single user message), "max_tokens": int, "group": str (optional; items sharing a
     group go to the same server), "prefill": str (optional assistant prefix), "top_logprobs": int (optional; adds the
     first-token top-k log-probabilities as `top`), "loop_stop": {start, win, step, thr} (optional; streaming loop stop,
     see stream_loopstop), "cloze": true + "options": [str] (optional; per-option summed option-token log-probabilities)}
Output JSONL (appended, one line per finished request; resumable: uids already present with finish != 'error'
are skipped):
    {"uid", "content", "reasoning", "finish", "prompt_tokens", "completion_tokens", "latency", "server", "model"}
`reasoning` is the reasoning stream separated by the model family's vLLM reasoning parser; scoring uses `content` only.

Decoding: greedy (temperature 0) by default, or the model's recommended sampling via --sampling (seed 'per_item' =
hash of the uid). `--generation-config vllm` so no model-specific sampling defaults are applied implicitly. bf16,
max_model_len 32768, one user message (plus an optional system prompt), default chat template, optional
chat_template_kwargs (e.g. enable_thinking).

Usage:
  python vllm_runner.py --model-path P --name N --requests R.jsonl --out O.jsonl [--gpus 0,1] [--concurrency 128]
                        [--chat-kwargs '{"enable_thinking": false}'] [--mm-off] [--deadline-s S] [--port 8100]
                        [--max-model-len 32768] [--gpu-mem 0.90] [--show-template]
"""
import argparse, json, os, subprocess, sys, threading, time, hashlib, zlib, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument('--model-path', required=True); ap.add_argument('--name', required=True)
ap.add_argument('--requests', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--gpus', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
ap.add_argument('--concurrency', type=int, default=128); ap.add_argument('--chat-kwargs', default=None)
ap.add_argument('--mm-off', action='store_true'); ap.add_argument('--deadline-s', type=float, default=None)
ap.add_argument('--hard-deadline-s', type=float, default=None)  # stop servers; unfinished requests are dropped (not written) and rerun on resume
ap.add_argument('--port', type=int, default=None)  # default: derived from SLURM_JOB_ID so jobs sharing a node never collide
ap.add_argument('--max-model-len', type=int, default=32768)
ap.add_argument('--gpu-mem', type=float, default=0.90); ap.add_argument('--show-template', action='store_true')
ap.add_argument('--max-num-seqs', type=int, default=256); ap.add_argument('--dtype', default='bfloat16')
ap.add_argument('--system-prompt-file', default=None)  # model-card system prompt (e.g. the Ministral SYSTEM_PROMPT.txt)
ap.add_argument('--mm-limits', default=None)  # JSON dict for --limit-mm-per-prompt (overrides --mm-off default)
ap.add_argument('--server-args', default=None)   # JSON list of extra `vllm serve` flags (e.g. reasoning parser)
ap.add_argument('--sampling', default=None)      # JSON dict merged into every request body; seed 'per_item' = hash of uid
ap.add_argument('--stream-timeout', type=float, default=7200)  # max silence incl. time queued before the first token
A = ap.parse_args()
CK = json.loads(A.chat_kwargs) if A.chat_kwargs else None
SAMP = json.loads(A.sampling) if A.sampling else None
SYS = open(A.system_prompt_file, encoding='utf-8').read().strip() if A.system_prompt_file else None
NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
T0 = time.time()


def log(s): print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {s}", flush=True)


def start_servers():
    procs, urls = [], []
    if A.port is None:
        A.port = 20000 + (int(os.environ.get('SLURM_JOB_ID', '0')) % 2000) * 8
    for i, g in enumerate(A.gpus.split(',')):
        port = A.port + i
        cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', A.model_path,
               '--served-model-name', A.name, '--port', str(port), '--host', '127.0.0.1', '--dtype', A.dtype,
               '--max-model-len', str(A.max_model_len), '--gpu-memory-utilization', str(A.gpu_mem),
               '--generation-config', 'vllm', '--seed', '0', '--max-num-seqs', str(A.max_num_seqs)]
        if A.mm_limits: cmd += ['--limit-mm-per-prompt', A.mm_limits]
        elif A.mm_off: cmd += ['--limit-mm-per-prompt', json.dumps({'image': 0, 'video': 0})]
        if A.server_args: cmd += json.loads(A.server_args)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
        lf = open(f'server_{A.name}_{i}.log', 'a')
        procs.append(subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT))
        urls.append(f'http://127.0.0.1:{port}')
        log(f'server {i} on GPU {g}: port {port}')
    for i, u in enumerate(urls):
        while True:
            if procs[i].poll() is not None: raise RuntimeError(f'server {i} died (exit {procs[i].returncode}); see server log')
            try:
                with NOPROXY.open(u + '/v1/models', timeout=5) as r:
                    names = [d['id'] for d in json.loads(r.read()).get('data', [])]
                if A.name in names: break
                raise RuntimeError(f'port {u} serves {names}, not {A.name} (port collision?)')
            except RuntimeError: raise
            except Exception: pass
            time.sleep(5)
        log(f'server {i} ready (serves {A.name}, pid {procs[i].pid})')
    return procs, urls


def msgs(it):
    m = ([{'role': 'system', 'content': SYS}] if SYS else []) + [{'role': 'user', 'content': it['prompt']}]
    if it.get('prefill'): m.append({'role': 'assistant', 'content': it['prefill']})
    return m


def stream_loopstop(url, body, ls, timeout=900):
    """SSE streaming; abort (close the connection -> vLLM aborts the request) once the response has >= ls['start'] chars
    and the zlib ratio of its last ls['win'] chars, checked every ls['step'] chars, is < ls['thr'].
    Returns (content, finish, completion_tokens); for 'loop', tokens = number of streamed deltas."""
    body = dict(body, stream=True, stream_options={'include_usage': True})
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    parts, rparts, n, nxt, finish, usage, L = [], [], 0, ls['start'], None, None, 0
    r = NOPROXY.open(req, timeout=timeout)
    try:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'): continue
            data = line[5:].strip()
            if data == '[DONE]': break
            d = json.loads(data)
            if d.get('usage'): usage = d['usage']
            for ch in d.get('choices') or []:
                dl = ch.get('delta') or {}; c = dl.get('content'); rc = dl.get('reasoning_content') or dl.get('reasoning')
                if rc: rparts.append(rc); n += 1; L += len(rc)
                if c: parts.append(c); n += 1; L += len(c)
                if ch.get('finish_reason'): finish = ch['finish_reason']
            if finish is None and L >= nxt:
                nxt = L + ls['step']; tail = (''.join(rparts) + ''.join(parts))[-ls['win']:].encode()
                if len(zlib.compress(tail)) / max(len(tail), 1) < ls['thr']:
                    finish = 'loop'; break
    finally:
        r.close()
    toks = usage.get('completion_tokens') if (usage and finish != 'loop') else n
    return ''.join(parts), finish, toks, (usage or {}).get('prompt_tokens'), ''.join(rparts)


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with NOPROXY.open(req, timeout=timeout) as r: return json.loads(r.read())


def main():
    reqs = [json.loads(l) for l in open(A.requests, encoding='utf-8') if l.strip()]
    done = set()
    if os.path.exists(A.out):
        for l in open(A.out, encoding='utf-8'):
            try:
                r = json.loads(l)
                if r.get('finish') != 'error': done.add(r['uid'])
            except Exception: pass
    todo = [r for r in reqs if r['uid'] not in done]
    log(f'{A.name}: {len(reqs)} requests, {len(done)} done, {len(todo)} to run')
    if not todo: return
    procs, urls = start_servers()
    try:
        if A.show_template:
            t0_ = todo[0]; pf = bool(t0_.get('prefill'))
            r = post(urls[0] + '/tokenize', dict(model=A.name, messages=msgs(t0_), add_generation_prompt=not pf,
                                                  **({'continue_final_message': True} if pf else {}),
                                                  **({'chat_template_kwargs': CK} if CK else {})))
            d = post(urls[0] + '/detokenize', dict(model=A.name, tokens=r['tokens']))
            txt = d['prompt']; log(f'rendered prompt: {len(r["tokens"])} tokens; head={txt[:300]!r}; tail={txt[-200:]!r}')
        lock = threading.Lock(); n = [0]; ntok = [0]; t1 = time.time()
        stop = [False]; hard = [False]
        fout = open(A.out, 'a', encoding='utf-8')

        def srv(it):
            g = it.get('group', it['uid'])
            return int(hashlib.sha1(g.encode()).hexdigest()[:8], 16) % len(urls)

        def job(it):
            if stop[0]: return
            k = srv(it); body = dict(model=A.name, messages=msgs(it), max_tokens=int(it['max_tokens']), temperature=0.0, seed=0)
            if SAMP:
                body.update({kk: vv for kk, vv in SAMP.items() if kk != 'seed'})
                if SAMP.get('seed') == 'per_item': body['seed'] = int(hashlib.sha1(it['uid'].encode()).hexdigest()[:8], 16)
            if it.get('prefill'): body.update(continue_final_message=True, add_generation_prompt=False)
            if it.get('top_logprobs'): body.update(logprobs=True, top_logprobs=int(it['top_logprobs']))
            if CK: body['chat_template_kwargs'] = CK
            t = time.time(); rec = dict(uid=it['uid'], model=A.name, server=k, dtype=A.dtype, decoding=(SAMP or {}).get('name', 'greedy'))
            try:
                if it.get('cloze'):
                    # option-text log-likelihood: chat prefix (user question + generation prompt) + option tokens;
                    # per-token prompt logprobs from /v1/completions on the concatenated token ids
                    tk = dict(model=A.name, messages=msgs(it), add_generation_prompt=True, **({'chat_template_kwargs': CK} if CK else {}))
                    pre = post(urls[k] + '/tokenize', tk)['tokens']; lps, ntk = [], []
                    for o in it['options']:
                        oid = post(urls[k] + '/tokenize', dict(model=A.name, prompt=o, add_special_tokens=False))['tokens']
                        ids = pre + oid
                        r = post(urls[k] + '/v1/completions', dict(model=A.name, prompt=ids, max_tokens=1, temperature=0.0, prompt_logprobs=0))
                        pl = r['choices'][0]['prompt_logprobs']; s = 0.0
                        for i in range(len(pre), len(ids)):
                            d = pl[i]; e = d[str(ids[i])] if str(ids[i]) in d else d[ids[i]]
                            s += e['logprob']
                        lps.append(round(s, 5)); ntk.append(len(oid))
                    rec.update(content='', finish='cloze', lps=lps, n_tok=ntk, prefix_tokens=len(pre))
                    raise StopIteration
                if it.get('loop_stop'):
                    c_, f_, t_, p_, r_ = stream_loopstop(urls[k] + '/v1/chat/completions', body, it['loop_stop'], timeout=A.stream_timeout)
                    if f_ is None: raise ConnectionError('stream ended without finish_reason')
                    rec.update(content=c_, finish=f_, completion_tokens=t_, prompt_tokens=p_, reasoning=r_)
                    raise StopIteration
                r = post(urls[k] + '/v1/chat/completions', body)
                ch = r['choices'][0]; u = r.get('usage') or {}
                rec.update(content=ch['message'].get('content') or '', finish=ch.get('finish_reason'),
                           prompt_tokens=u.get('prompt_tokens'), completion_tokens=u.get('completion_tokens'))
                if it.get('top_logprobs'):
                    lp = (ch.get('logprobs') or {}).get('content') or []
                    rec['top'] = [[t['token'], round(t['logprob'], 4)] for t in lp[0]['top_logprobs']] if lp else []
            except StopIteration:
                pass
            except Exception as e:
                if hard[0]: return                     # aborted by the hard deadline: leave it for a resumed run
                err = repr(e)[:300]
                if hasattr(e, 'read'):
                    try: err += ' | ' + e.read().decode('utf-8', 'replace')[:800]
                    except Exception: pass
                rec.update(content='', finish='error', error=err)
            rec['latency'] = round(time.time() - t, 2)
            with lock:
                if hard[0] and rec.get('finish') == 'error': return
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n'); fout.flush()
                n[0] += 1; ntok[0] += rec.get('completion_tokens') or 0
                if n[0] % 100 == 0 or n[0] == len(todo):
                    el = time.time() - t1
                    log(f'{n[0]}/{len(todo)} done, {ntok[0] / el:.0f} completion tok/s, {n[0] / el * 3600:.0f} items/h')
                if A.deadline_s and time.time() - T0 > A.deadline_s and not stop[0]:
                    stop[0] = True; log('deadline reached: no new requests will be sent')

        # order matters: submit in file order (draw order) so an interrupted run leaves complete early draws
        if A.hard_deadline_s:
            def watchdog():
                while time.time() - T0 < A.hard_deadline_s and not stop[1:]: time.sleep(5)
                if not stop[1:]:
                    hard[0] = True; stop[0] = True; log('HARD DEADLINE: stopping servers, unfinished requests dropped')
                    for p in procs: p.terminate()
            threading.Thread(target=watchdog, daemon=True).start()
        with ThreadPoolExecutor(A.concurrency * len(urls)) as ex: list(ex.map(job, todo))
        stop.append(True)
        fout.close()
        el = time.time() - t1
        log(f'FINISHED {n[0]} items in {el:.0f}s; {ntok[0]} completion tokens ({ntok[0] / max(el, 1):.0f} tok/s)')
    finally:
        for p in procs: p.terminate()
        for p in procs:
            try: p.wait(60)
            except Exception: p.kill()


if __name__ == '__main__':
    main()
