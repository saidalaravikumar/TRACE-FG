"""Version 7 monitor study: exact difference weights against a naive monitor that treats the two solutions as
independent, false alarms and detection under simultaneous GNSS and terrestrial degradation and with terrestrial
ranges missing, and detection delays (median, 95th percentile). Thresholds: c = N/alpha (Theorem 4) and c_cal."""
import os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np, torch, multiprocessing as mp
from evaluate import run_m, order_index, BS
from simulate import simulate, K
from monitor import BL, block_evalues, detector
M6 = 'trace6'; NB = (K - 1) // BL; ALPHA = 0.01; DEL = 0.05; CTH = NB / ALPHA; ends = np.arange(BL, K, BL)
NCAL, NFA, NSP = int(os.environ.get('NCAL', 20000)), int(os.environ.get('NFA', 20000)), int(os.environ.get('NSP', 1000))
CONDS = [('nominal', {}), ('degraded', dict(nlos_scale=2.0, noise_scale=1.5)), ('gaps', dict(gap_rate=0.09, gap_len=6)),
         ('no_uwb', dict(uwb=False))]


def rpath(a):
    seed, kw = a; torch.set_num_threads(1)
    with torch.no_grad():
        D = simulate(BS, seed, **kw); o, P, PB = run_m(M6, D, hyps=False); E, _, En = block_evalues(D, PB, o['X'])
        ok = (E != 1.0)
        return dict(R=detector(E).numpy(), Rn=detector(En).numpy(), tsp=D['t_sp'].numpy(), rev=D['rev'].numpy(), tested=ok.sum(1).numpy(),
                    e=(o['ph'][:, :, 0] - D['p'][:, :, :2]).norm(dim=-1).numpy())


def many(pool, seeds, kw):
    R = pool.map(rpath, [(s, kw) for s in seeds], chunksize=2)
    return {k: np.concatenate([r[k] for r in R]) for k in R[0]}


def first(Rt, c):
    hit = Rt >= c; return np.where(hit.any(1), ends[hit.argmax(1)], 10 ** 6)


if __name__ == '__main__':
    t0 = time.time(); out = dict(c_th=CTH, blocks=NB, alpha=ALPHA)
    with mp.get_context('spawn').Pool(int(os.environ.get('NP', 10))) as pool:
        C = many(pool, range(2_000_000, 2_000_000 + NCAL // BS), {}); r = order_index(len(C['R']), ALPHA, DEL)
        cc = {k: float(np.sort(C[k].max(1))[r - 1]) for k in ('R', 'Rn')}; out.update(c_cal=cc, n_cal=len(C['R']), rank=r)
        print('c_cal', cc, flush=True)
        fa = {}
        for j, (name, kw) in enumerate(CONDS):
            for fl in (True, False):
                n = NFA if name == 'nominal' else 4000
                V = many(pool, range(15_000_000 + 100_000 * j + 50_000 * fl, 15_000_000 + 100_000 * j + 50_000 * fl + n // BS), dict(faults=fl, **kw))
                d = {}
                for k in ('R', 'Rn'):
                    mx = V[k].max(1); d[k] = dict(c_th=int((mx >= CTH).sum()), c_cal=int((mx >= cc[k]).sum()), n=len(mx))
                d['tested_blocks'] = float(V['tested'].mean()); fa[f'{name}_{"faults" if fl else "free"}'] = d; print('fa', name, fl, d, flush=True)
        out['fa'] = fa; json.dump(out, open('results/monitor_v7.json', 'w'), indent=1)
        sp = {}
        for j, (name, kw) in enumerate(CONDS):
            for i, v in enumerate((0.5, 1.0, 2.0, 4.0)):
                V = many(pool, range(16_000_000 + 100_000 * j + 1000 * i, 16_000_000 + 100_000 * j + 1000 * i + NSP // BS), dict(spoof_rate=v, **kw))
                ts = V['tsp']; ok = ts < K - BL; d = dict(n=int(ok.sum()))
                for k in ('R', 'Rn'):
                    for nm, c in (('c_th', CTH), ('c_cal', cc[k])):
                        al = first(V[k], c); det = ok & (al < 10 ** 6) & (al >= ts); dl = (al - ts)[det]
                        d[f'{k}_{nm}'] = dict(pd=float(det[ok].mean()), pd_in=float(det[ok & ~V['rev']].mean()), pd_out=float(det[ok & V['rev']].mean()),
                                              early=float((ok & (al < ts))[ok].mean()),
                                              delay50=float(np.median(dl)) if len(dl) else None, delay95=float(np.quantile(dl, .95)) if len(dl) else None)
                sp[f'{name}_{v}'] = d; print('sp', name, v, {k: (round(x['pd'], 3), x['delay50'], x['delay95']) for k, x in d.items() if k != 'n'}, flush=True)
                out['spoof'] = sp; json.dump(out, open('results/monitor_v7.json', 'w'), indent=1)
    out['time_s'] = time.time() - t0; json.dump(out, open('results/monitor_v7.json', 'w'), indent=1)
