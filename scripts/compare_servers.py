#!/usr/bin/env python3
"""Greedy output-equivalence gate: stock vs tuned llama-server, plain and DFlash.

Runs four short servers (stock plain, tuned plain, stock DFlash, tuned DFlash) on the same
prompt with temperature 0 / seed 1 and compares content MD5 hashes. Used to verify that the
tuned kernel build produces identical greedy output to an unpatched build.

Example:
  python scripts/compare_servers.py --stock-exe C:/llama-b13494/llama-server.exe --models-dir D:/models/Muse-Glimmer-1.5-30B-GGUF
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
DRAFT = 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'

ap = argparse.ArgumentParser(description='Greedy MD5 gate: stock vs tuned llama-server (plain + DFlash).')
ap.add_argument('--stock-exe', required=True, help='unpatched llama-server.exe (e.g. stock llama.cpp Vulkan build)')
ap.add_argument('--tuned-exe', default=os.path.join(ROOT, 'bin', 'llama-server.exe'))
ap.add_argument('--models-dir', default=os.path.join(ROOT, 'models'))
ap.add_argument('--device', default='Vulkan1')
ap.add_argument('--nmax', type=int, default=12, help='speculative depth used for both DFlash runs')
ap.add_argument('--n', type=int, default=128)
ap.add_argument('--port-base', type=int, default=18550)
ap.add_argument('--log-dir', default=ROOT)
ap.add_argument('--stock-env', action='append', default=[], help='KEY=VALUE for the stock server (repeatable)')
ap.add_argument('--tuned-env', action='append', default=['GGML_VK_DISABLE_CODEGEN=1'], help='KEY=VALUE for the tuned server (repeatable)')
ap.add_argument('--prompt', default='Write a Python function that checks whether a string is a palindrome, then explain how it works.')
a = ap.parse_args()

main_path = os.path.join(a.models_dir, MAIN)
draft_path = os.path.join(a.models_dir, DRAFT)
if not os.path.isfile(main_path):
    sys.exit('model not found: ' + main_path)


def parse_env(items):
    out = {}
    for kv in items:
        k, v = kv.split('=', 1)
        out[k] = v
    return out


def run(exe, port, spec, env_extra):
    args = [exe, '-m', main_path, '-fa', 'on', '-dev', a.device, '-ngl', '99', '-c', '8192', '--jinja', '-np', '1',
            '-fit', 'off', '--host', '127.0.0.1', '--port', str(port)]
    if spec:
        args += ['-md', draft_path, '--spec-type', 'draft-dflash', '--spec-draft-n-max', str(a.nmax),
                 '--n-gpu-layers-draft', '99']
    env = os.environ.copy()
    env.update(env_extra)
    os.makedirs(a.log_dir, exist_ok=True)
    log = open(os.path.join(a.log_dir, 'cmp_%d.log' % port), 'w', encoding='utf-8', errors='replace')
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = 'http://127.0.0.1:%d' % port

    def req(prompt, n, cache=False):
        body = {'prompt': prompt, 'n_predict': n, 'temperature': 0, 'seed': 1, 'ignore_eos': True, 'cache_prompt': cache}
        r = urllib.request.Request(base + '/completion', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(r, timeout=600) as f:
            return json.loads(f.read().decode())

    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 180:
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
            return {'error': 'load failed'}
        req('Hello.', 16)
        r = req(a.prompt, a.n)
        return {'content': r.get('content', ''), 'tps': r.get('timings', {}).get('predicted_per_second'),
                'draft': r.get('timings', {}).get('draft_n_accepted')}
    finally:
        try:
            p.terminate()
            p.wait(timeout=8)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        log.close()


stock_env = parse_env(a.stock_env)
tuned_env = parse_env(a.tuned_env)
pb = a.port_base
out = {}
out['stock_plain'] = run(a.stock_exe, pb, False, stock_env)
out['tuned_plain'] = run(a.tuned_exe, pb + 1, False, tuned_env)
out['stock_dflash'] = run(a.stock_exe, pb + 2, True, stock_env)
out['tuned_dflash'] = run(a.tuned_exe, pb + 3, True, tuned_env)
for k, v in out.items():
    if 'error' in v:
        print(k, 'ERROR', v['error'], flush=True)
    else:
        c = v['content']
        print(k, 'len', len(c), 'md5', hashlib.md5(c.encode()).hexdigest(), 'tps', v['tps'], 'draft', v.get('draft'), flush=True)

ok = True
for k in ('stock_plain', 'tuned_plain', 'stock_dflash', 'tuned_dflash'):
    if 'error' in out[k]:
        ok = False
if ok:
    p_ok = out['stock_plain']['content'] == out['tuned_plain']['content']
    d_ok = out['stock_dflash']['content'] == out['tuned_dflash']['content']
    dp_ok = out['tuned_dflash']['content'] == out['tuned_plain']['content']
    print('PLAIN_IDENTICAL', p_ok, flush=True)
    print('DFLASH_IDENTICAL', d_ok, flush=True)
    print('TUNED_DFLASH_MATCHES_PLAIN', dp_ok, flush=True)
    ok = p_ok and d_ok and dp_ok
sys.exit(0 if ok else 1)
