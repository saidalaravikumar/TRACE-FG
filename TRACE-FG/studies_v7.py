"""Version 7 stress experiments (review items E1 to E4), with the calibrated gamma of version 6 kept fixed.
E1 sensor disappearance and re-entry, E2 deployment shift, E3 correlation mismatch, E4 fault rate sensitivity.
Every condition runs the same seeds for TRACE-FG (trace6) and the likelihood network (nll).
Usage: studies_v7.py [E1 E2 E3 E4] ; NC = crossings per condition (default 2000)."""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np, multiprocessing as mp
from scipy import stats
from evaluate import batch, gam_of, K0, BS
NC = int(os.environ.get('NC', 2000))
ZN = ('outdoor', 'transition', 'indoor')
COND = dict(
    E1=[('base', {}), ('gap3', dict(gap_rate=0.03, gap_len=3)), ('gap6', dict(gap_rate=0.03, gap_len=6)),
        ('gap12', dict(gap_rate=0.03, gap_len=12)), ('gap6x3', dict(gap_rate=0.09, gap_len=6)),
        ('sat2', dict(drop_sat=2)), ('sat4', dict(drop_sat=4)), ('sat4gap6', dict(drop_sat=4, gap_rate=0.03, gap_len=6)),
        ('gap6rho95', dict(gap_rate=0.03, gap_len=6, err_rho=0.95))],
    E2=[('anch60', dict(anchor_keep=0.6)), ('facade15', dict(facade_scale=1.5)), ('slow', dict(speed=0.7)),
        ('fast', dict(speed=1.5)), ('noise15', dict(noise_scale=1.5)), ('nlos15', dict(nlos_scale=1.5)),
        ('combo', dict(anchor_keep=0.6, facade_scale=1.5, noise_scale=1.5))],
    E3=[('rho0', dict(err_rho=0.0)), ('rho3', dict(err_rho=0.3)), ('rho6', dict(err_rho=0.6)), ('rho8', dict(err_rho=0.8)),
        ('rho95', dict(err_rho=0.95)), ('rho99', dict(err_rho=0.99)), ('rw', dict(err_mode='rw')), ('nonstat', dict(err_mode='nonstat'))],
    E4=[('f1', dict(fault_scale=1.0)), ('f3', dict(fault_scale=3.0)), ('f10', dict(fault_scale=10.0)), ('f30', dict(fault_scale=30.0)),
        ('f100', dict(fault_scale=100.0))])
SEED0 = dict(E1=11_000_000, E2=12_000_000, E3=13_000_000, E4=14_000_000)


def cp(k, n, a=0.05):
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def summ(R, key):
    e, h, z = R['e'][:, K0:], R[key][:, K0:], R['z'][:, K0:]; out = {}
    for q, n in enumerate(ZN):
        m = z == q; vis = m.any(1); mi = (e > h) & m; kc = int(mi.any(1).sum())
        out[n] = dict(visits=int(vis.sum()), epochs=int(m.sum()), k_epoch=int(mi.sum()), r_epoch=float(mi.sum() / max(m.sum(), 1)),
                      k_cross=kc, r_cross=kc / max(int(vis.sum()), 1), ci_cross=cp(kc, max(int(vis.sum()), 1)),
                      hpl50=float(np.median(h[m])), hpl95=float(np.quantile(h[m], .95)), e95=float(np.quantile(e[m], .95)))
    kk = int((e > h).any(1).sum()); out['any'] = dict(k=kk, n=len(e), ci=cp(kk, len(e)))
    return out


if __name__ == '__main__':
    what = sys.argv[1:] or ['E1', 'E2', 'E3', 'E4']
    fn = 'results/studies_v7.json'; out = json.load(open(fn)) if os.path.exists(fn) else {}
    with mp.get_context('spawn').Pool(int(os.environ.get('NP', 10))) as pool:
        for ex in what:
            out.setdefault(ex, {})
            for j, (name, kw) in enumerate(COND[ex]):
                t = time.time(); seeds = range(SEED0[ex] + 1000 * j, SEED0[ex] + 1000 * j + NC // BS); res = {}
                for M in ('trace6', 'nll'):
                    R = batch(pool, M, seeds, kw, gam_of(M), False)
                    res[M] = dict(cert=summ(R, 'hc'), model=summ(R, 'h1'))
                res['kw'] = kw; res['n'] = NC; res['time_s'] = time.time() - t; out[ex][name] = res
                json.dump(out, open(fn, 'w'), indent=1)
                c, m = res['trace6']['cert'], res['trace6']['model']; c2, m2 = res['nll']['cert'], res['nll']['model']
                print(ex, name, f"{res['time_s']:.0f}s", 'trace6 cert', [c[z]['k_cross'] for z in ZN], 'hpl', [round(c[z]['hpl50'], 2) for z in ZN],
                      'model k', [m[z]['k_cross'] for z in ZN], 'ep', [f"{m[z]['r_epoch']:.1e}" for z in ZN],
                      '| nll cert', [c2[z]['k_cross'] for z in ZN], 'hpl', [round(c2[z]['hpl50'], 2) for z in ZN], 'model k', [m2[z]['k_cross'] for z in ZN], flush=True)
