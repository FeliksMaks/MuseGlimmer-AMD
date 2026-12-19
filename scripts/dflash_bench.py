#!/usr/bin/env python3
"""Warm speculative (DFlash2) benchmark for Muse-Glimmer 1.5 30B llama-server builds.

Starts llama-server, waits for /health, does a short warm-up request, then runs the prompt
--reps times and prints throughput and draft acceptance per rep. The median of reps 1..n is
reported in SUMMARY (the first measured rep is often 5-15% faster than later reps).

Examples:
  python scripts/dflash_bench.py --exe bin/llama-server.exe --models-dir D:/models/Muse-Glimmer-1.5-30B-GGUF --nmax 12
  python scripts/dflash_bench.py --exe bin-rocm/llama-server.exe --dev ROCm0 --draft-device ROCm0 --nmax 11
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
DRAFT = 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'

ap = argparse.ArgumentParser(description='Warm speculative DFlash benchmark for Muse-Glimmer 1.5 30B.')
ap.add_argument('--exe', default=os.path.join(ROOT, 'bin', 'llama-server.exe'))
ap.add_argument('--models-dir', default=os.path.join(ROOT, 'models'))
ap.add_argument('--model-file', help='use a different Muse GGUF, for example AtomicChat IQ4_XS')
ap.add_argument('--draft-file', help='use an explicit DFlash2 checkpoint path')
ap.add_argument('--alias', default='muse-glimmer-30b')
ap.add_argument('--dev', default='Vulkan1', help='compute device as listed by llama-server --list-devices')
ap.add_argument('--port', type=int, default=18400)
ap.add_argument('--nmax', default='12', help='--spec-draft-n-max (12 tuned Vulkan, 11 ROCm)')
ap.add_argument('--nmin', default='')
ap.add_argument('--pmin', default='')
ap.add_argument('--sampling', default='')
ap.add_argument('--ctkd', default='')
ap.add_argument('--ctvd', default='')
ap.add_argument('--draft-device', default='')
ap.add_argument('--n', type=int, default=256, help='generated tokens per request')
ap.add_argument('--ctx', default='8192')
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--warmup-n', type=int, default=32)
ap.add_argument('--env', action='append', default=[], help='KEY=VALUE passed to llama-server (repeatable)')
ap.add_argument('--no-draft', action='store_true')
ap.add_argument('--tag', default='')
ap.add_argument('--log-dir', default=ROOT)
ap.add_argument('--receipt', help='write timings and generated token IDs as JSON')
ap.add_argument('--reference', help='compare generated token IDs with a plain decode receipt for the same prompt')
ap.add_argument('--prompt', default='Write a Python function that checks whether a string is a palindrome, then explain how it works.')
ap.add_argument('extra', nargs=argparse.REMAINDER)
a = ap.parse_args()
extra = a.extra[1:] if a.extra and a.extra[0] == '--' else a.extra

if not os.path.isfile(a.exe):
    sys.exit('llama-server.exe not found: ' + a.exe)
main_path = a.model_file or os.path.join(a.models_dir, MAIN)
draft_path = a.draft_file or os.path.join(a.models_dir, DRAFT)
if not os.path.isfile(main_path):
    sys.exit('model not found: ' + main_path + ' (pass --models-dir)')

args = [a.exe, '-m', main_path, '-fa', 'on', '-dev', a.dev, '-ngl', '99', '-c', a.ctx, '--jinja', '-np', '1',
        '--alias', a.alias, '-lv', '4', '-fit', 'off', '--host', '127.0.0.1', '--port', str(a.port)]
if not a.no_draft:
    args += ['-md', draft_path, '--spec-type', 'draft-dflash', '--spec-draft-n-max', a.nmax, '--n-gpu-layers-draft', '99']
    if a.nmin: args += ['--spec-draft-n-min', a.nmin]
    if a.pmin: args += ['--spec-draft-p-min', a.pmin]
    if a.sampling: args += ['--spec-draft-sampling', a.sampling]
    if a.ctkd: args += ['-ctkd', a.ctkd]
    if a.ctvd: args += ['-ctvd', a.ctvd]
    if a.draft_device: args += ['--spec-draft-device', a.draft_device]
args += extra

env = os.environ.copy()
for kv in a.env:
    k, v = kv.split('=', 1)
    env[k] = v

os.makedirs(a.log_dir, exist_ok=True)
logp = os.path.join(a.log_dir, 'dflash_%d.log' % a.port)
log = open(logp, 'w', encoding='utf-8', errors='replace')
p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
base = 'http://127.0.0.1:%d' % a.port


def req(prompt, n, cache=False):
    body = {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'seed': 1, 'ignore_eos': True,
            'cache_prompt': cache, 'return_tokens': True}
    r = urllib.request.Request(base + '/completion', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=600) as f:
        return json.loads(f.read().decode())


try:
    t0 = time.time()
    ok = False
    while time.time() - t0 < 240:
        if p.poll() is not None:
            break
        try:
            with urllib.request.urlopen(base + '/health', timeout=2) as r:
                if r.status == 200:
                    ok = True
                    break
        except Exception:
            pass
        time.sleep(0.5)
    if not ok:
        print('TAG', a.tag, 'LOAD FAILED (see ' + logp + ')')
        sys.exit(1)
    load_t = time.time() - t0
    req('Hello.', a.warmup_n)
    res = []
    token_streams = []
    for i in range(a.reps):
        r = req(a.prompt, a.n, False)
        t = r.get('timings', {})
        tokens = r.get('tokens', [])
        if len(tokens) != a.n or t.get('predicted_n') != a.n:
            raise RuntimeError('The engine did not generate the requested number of tokens')
        token_streams.append(tokens)
        res.append(t)
        print('TAG %s rep%d pred=%.2f tps prompt=%.1f tok/s gen=%d dur=%.2fs draft_n=%s acc=%s' % (
            a.tag, i, t.get('predicted_per_second', 0), t.get('prompt_per_second', 0),
            t.get('predicted_n', 0), (t.get('predicted_ms', 0)) / 1000.0,
            t.get('draft_n'), t.get('draft_n_accepted')), flush=True)
    vals = [x.get('predicted_per_second', 0) for x in res[1:]] if len(res) > 1 else [res[0].get('predicted_per_second', 0)]
    med = statistics.median(vals)
    acc = [(x.get('draft_n_accepted', 0), x.get('draft_n', 0)) for x in res]
    print('SUMMARY %s load=%.1fs median=%.2f tps acc=%s' % (a.tag, load_t, med, acc), flush=True)
    if a.reference:
        with open(a.reference, encoding='utf-8') as reference_file:
            reference = json.load(reference_file)
        if reference['prompt'] != a.prompt or len(reference['tokens'][0]) != a.n:
            raise ValueError('The reference needs the same prompt and output length')
        parity = [tokens == reference['tokens'][0] for tokens in token_streams]
        print('GREEDY TOKEN PARITY', parity, flush=True)
    if a.receipt:
        with open(a.receipt, 'w', encoding='utf-8') as receipt_file:
            json.dump({'prompt': a.prompt, 'tokens': token_streams, 'timings': res, 'median_decode': med}, receipt_file, indent=2)
finally:
    try:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()
    except Exception:
        pass
    log.close()
