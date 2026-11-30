"""Run one task (a requests JSONL) for a list of models, one after the other, on the job's GPUs.

Usage: python src/run_models.py configs/models.json REQUESTS.jsonl OUT_PREFIX --models a,b [--model-root DIR]
           [--decoding recommended|greedy] [--probe] [--concurrency C] [--deadline-s S] [--show-template]
  --model-root  directory holding the checkpoints as <model-root>/<hf_id> (default: $MODEL_ROOT)
  --probe       knowledge probes: greedy, thinking switch off where the chat template has one (config `probe_chat_kwargs`)
Output per model: OUT_PREFIX_<model>_<decoding>.jsonl
"""
import json, os, subprocess, sys, time
cfg = json.load(open(sys.argv[1])); req, pref = sys.argv[2], sys.argv[3]
arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
models = arg('--models').split(',') if arg('--models') else [m['name'] for m in cfg['models']]
root = arg('--model-root', os.environ.get('MODEL_ROOT', ''))
here = os.path.dirname(os.path.abspath(__file__))
for name in models:
    m = [x for x in cfg['models'] if x['name'] == name][0]
    path = os.path.join(root, m['hf_id'])
    cmd = [sys.executable, os.path.join(here, 'vllm_runner.py'), '--model-path', path, '--name', name,
           '--requests', req, '--out', f'{pref}_{name}_' + arg('--decoding', 'greedy') + '.jsonl', '--max-model-len', str(cfg['max_model_len']),
           '--concurrency', arg('--concurrency', '128')]
    ck = m.get('probe_chat_kwargs', m['chat_kwargs']) if '--probe' in sys.argv else m['chat_kwargs']
    if ck: cmd += ['--chat-kwargs', json.dumps(ck)]
    if m['mm_off']: cmd += ['--mm-off']
    if m.get('system_prompt_file'): cmd += ['--system-prompt-file', os.path.join(path, m['system_prompt_file'])]
    if m.get('mm_limits'): cmd += ['--mm-limits', json.dumps(m['mm_limits'])]
    if m.get('server_args'): cmd += ['--server-args', json.dumps(m['server_args'])]
    dec = arg('--decoding', 'greedy')
    if dec != 'greedy': cmd += ['--sampling', json.dumps(dict(m['sampling'][dec], name=dec, seed='per_item'))]
    if arg('--deadline-s'): cmd += ['--deadline-s', arg('--deadline-s')]
    if arg('--hard-deadline-s'): cmd += ['--hard-deadline-s', arg('--hard-deadline-s')]
    if arg('--gpu-mem'): cmd += ['--gpu-mem', arg('--gpu-mem')]
    if '--show-template' in sys.argv: cmd += ['--show-template']
    t = time.time(); print(f'=== {name} START', flush=True)
    rc = subprocess.call(cmd)
    print(f'=== {name} END rc={rc} {time.time() - t:.0f}s', flush=True)
