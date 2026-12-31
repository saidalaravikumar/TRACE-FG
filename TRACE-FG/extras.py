"""Shift, sample size and certificate coverage studies for TRACE-FG. Run after evaluate.py trace."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import json, time, math, numpy as np, torch, multiprocessing as mp
from scipy import stats
from evaluate import batch, zone_scores, certify, summary, order_index, K0, EPS, DELTA, BS, gam_of
M6 = os.environ.get('METHOD', 'trace6')
from simulate import K


if __name__ == '__main__':
    t0 = time.time(); gam = gam_of(M6); out = {}
    with mp.get_context('spawn').Pool(int(os.environ.get('NP', 5))) as pool:
        # distribution shift: stronger portal reflections and denser obstruction than in calibration
        sh = {}
        U = dict(uwb=False)
        for name, kw in (('portal1', {}), ('portal2', dict(portal_scale=2.0)), ('portal3', dict(portal_scale=3.0)),
                         ('ftm1', U), ('ftm2', dict(portal_scale=2.0, **U)), ('ftm3', dict(portal_scale=3.0, **U)),
                         ('nlos2', dict(nlos_scale=2.0))):
            R = batch(pool, M6, range(6_000_000, 6_000_000 + 40), kw, gam, False); s = summary(R, 'hc'); s1 = summary(R, 'hc_np'); sm = summary(R, 'h1')
            sh[name] = dict(cert=[s[z]['mi_cross'] for z in ('outdoor', 'transition', 'indoor')], noportal=[s1[z]['mi_cross'] for z in ('outdoor', 'transition', 'indoor')],
                            model=[sm[z]['mi_cross'] for z in ('outdoor', 'transition', 'indoor')], hpl=[s[z]['hpl50'] for z in ('outdoor', 'transition', 'indoor')], hpl_np=[s1[z]['hpl50'] for z in ('outdoor', 'transition', 'indoor')], p95=[s[z]['p95'] for z in ('outdoor', 'transition', 'indoor')])
            print('shift', name, sh[name], flush=True)
        out['shift'] = sh
    # attainable risk against number of calibration crossings, and coverage of the certificate by resampling
    S = np.load(f'results/cal_{M6}.npz')['S']; St = np.load(f'results/test_{M6}.npz')['S']; ns = [60, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    out['attain'] = {m: 1 - (DELTA / 3) ** (1 / m) for m in ns}
    rng = np.random.default_rng(1); cov = {}
    for m, eps in ((200, 0.03), (500, 0.01), (1000, 0.005), (5000, 0.001)):
        r = order_index(m, eps, DELTA / 3); fr = []
        for _ in range(2000):
            i = rng.choice(len(S), m, replace=False)
            g = np.sort(S[i], 0)[r - 1]; fr.append([(St[:, q] > g[q]).mean() for q in range(3)])
        fr = np.array(fr); cov[f'{m},{eps}'] = dict(viol=[float((fr[:, q] > eps).mean()) for q in range(3)], joint=float((fr > eps).any(1).mean()), rank=r)
        np.save(f'results/cov_{m}.npy', fr)
    out['coverage'] = cov; print(cov)
    out['time_s'] = time.time() - t0; json.dump(out, open('results/extras.json', 'w'), indent=1)
