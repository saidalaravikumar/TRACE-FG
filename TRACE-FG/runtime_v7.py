"""Version 7 runtime study. One crossing at a time (batch 1), one CPU thread, float64, as a receiver would run it.
Parts: full TRACE-FG (38 hypotheses, exact raw gains, second start), without the companions, without the second start,
without the raw gain path, the monitor; per epoch mean and worst case; memory; scaling with the channel counts (E5),
which runs this file again in a subprocess with TFG_NS, TFG_NU, TFG_NF set."""
import os, sys, json, time, subprocess, resource
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np, torch
torch.set_num_threads(1)
NREP = int(os.environ.get('NREP', 5))


def one(cfg, seeds):
    from simulate import simulate
    from evaluate import load
    from smoother import run
    from monitor import block_evalues
    from metrics import hpl_h, KAP
    tk, tot, tm, th = [], [], [], []
    for sd in seeds:
        D = simulate(1, sd); P = load('nll')(D); PB = load('trace6')(D)
        with torch.no_grad():
            t = time.perf_counter()
            o = run(D, P, PB=None if cfg == 'nopb' else PB, hyps=cfg != 'nohyp', restart=cfg != 'norestart')
            tot.append(time.perf_counter() - t); tk.append(o['tk'][:-1].numpy())
            t = time.perf_counter(); g = torch.ones(1, D['yg'].shape[1], dtype=torch.float64); hpl_h(o, KAP, g); th.append(time.perf_counter() - t)
            if cfg == 'full':
                t = time.perf_counter(); block_evalues(D, PB, o['X']); tm.append(time.perf_counter() - t)
    tk = np.concatenate(tk)
    return dict(mean_ms=1e3 * float(tk.mean()), p99_ms=1e3 * float(np.quantile(tk, .99)), max_ms=1e3 * float(tk.max()),
                first10_ms=1e3 * float(np.mean([x for i, x in enumerate(tk) if i % 79 < 10])), last10_ms=1e3 * float(np.mean([x for i, x in enumerate(tk) if i % 79 >= 69])),
                hpl_ms_per_epoch=1e3 * float(np.mean(th)) / 79, monitor_ms_per_epoch=1e3 * float(np.mean(tm)) / 79 if tm else None,
                crossing_s=float(np.mean(tot)), maxrss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'child':
        r = one('full', range(20_000_000, 20_000_000 + NREP)); print('RESULT', json.dumps(r)); sys.exit()
    out = {}
    for cfg in ('full', 'nohyp', 'norestart', 'nopb'):
        out[cfg] = one(cfg, range(20_000_000, 20_000_000 + NREP)); print(cfg, out[cfg], flush=True)
    from simulate import NCH, K
    from smoother import NH, NX, NR
    out['gain_store_MB_per_crossing'] = NH * NX * K * NR * 8 / 2 ** 20
    sc = {}
    for ns, nu, nf in ((6, 5, 4), (9, 5, 4), (12, 5, 4), (18, 5, 4), (9, 10, 8), (9, 15, 12), (18, 15, 12)):
        env = dict(os.environ, TFG_NS=str(ns), TFG_NU=str(nu), TFG_NF=str(nf), NREP='3')
        p = subprocess.run([sys.executable, __file__, 'child'], env=env, capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith('RESULT')]
        sc[f'{ns},{nu},{nf}'] = json.loads(line[0][7:]) if line else dict(error=p.stderr[-500:])
        sc[f'{ns},{nu},{nf}']['hyp'] = 2 + 2 * (ns + nu + nf); print('scale', ns, nu, nf, sc[f'{ns},{nu},{nf}'], flush=True)
    out['scaling'] = sc
    out['hardware'] = 'Apple M3 Pro, one CPU thread, PyTorch float64'
    json.dump(out, open('results/runtime_v7.json', 'w'), indent=1)
