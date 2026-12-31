"""Cross modal monitor: false alarms, calibrated threshold, pull off spoofing. Run after evaluate.py trace."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import json, numpy as np, torch, multiprocessing as mp
from evaluate import batch, load, order_index, K0, BS, run_m, gam_of
M6 = os.environ.get('METHOD', 'trace6')
from simulate import simulate, K
from smoother import run
from monitor import BL, block_evalues, detector
NB = (K - 1) // BL; ALPHA = 0.01; DEL = 0.05; CTH = NB / ALPHA; ends = np.arange(BL, K, BL)


def rpath(a):
    """Evidence only, no hypotheses needed (the monitor uses the linearisation points of the full solution)."""
    seed, kw = a; torch.set_num_threads(1)
    with torch.no_grad():
        D = simulate(BS, seed, **kw); o, P, PB = run_m(M6, D, hyps=False); E, _, _ = block_evalues(D, PB, o['X']); return detector(E).numpy()


def first(Rt, c):
    hit = Rt >= c; return np.where(hit.any(1), ends[hit.argmax(1)], 10 ** 6)


if __name__ == '__main__':
    gam = gam_of(M6); out = dict(c_th=CTH, blocks=NB)
    with mp.get_context('spawn').Pool(int(os.environ.get('NP', 5))) as pool:
        if os.path.exists('results/spoof_fa.json'): out = json.load(open('results/spoof_fa.json')); ccal = out['c_cal']
        else:
            C = np.concatenate(pool.map(rpath, [(2_000_000 + s, {}) for s in range(200)])); r = order_index(len(C), ALPHA, DEL)
            ccal = float(np.sort(C.max(1))[r - 1]); out.update(c_cal=ccal, n_cal=len(C), rank=r)
            V = np.concatenate(pool.map(rpath, [(3_000_000 + s, {}) for s in range(400)])).max(1)
            F = np.concatenate(pool.map(rpath, [(7_000_000 + s, dict(faults=False)) for s in range(400)])).max(1)
            out['fa_all'] = {str(a): float((V >= NB / a).mean()) for a in (.3, .1, .03, .01, .003, .001)}
            out['fa_free'] = {str(a): float((F >= NB / a).mean()) for a in (.3, .1, .03, .01, .003, .001)}; out['fa_cal'] = float((V >= ccal).mean()); out['fa_cal_free'] = float((F >= ccal).mean())
            json.dump(out, open('results/spoof_fa.json', 'w'), indent=1)
        print(out, flush=True); sp = {}
        for j, v in enumerate([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]):
            R = batch(pool, M6, range(5_000_000 + 10_000 * j, 5_000_000 + 10_000 * j + 15), dict(spoof_rate=v), gam, True)
            ts = R['tsp']; ok = ts < K - BL; ep = np.arange(K); bad = (R['e'] > R['hc']) & (ep >= K0) & (ep[None] >= ts[:, None]); d = dict(n=int(ok.sum()))
            d['fail'] = float(bad[ok].any(1).mean()); d['sec_none'] = float(bad[ok].sum(1).mean())
            for nm, c in (('any', CTH), ('cal', ccal)):
                al = first(R['Rt'], c); dl = (al - ts)[ok & (al < 10 ** 6) & (al >= ts)]; b = bad & (ep[None] < al[:, None])
                d[nm] = dict(det=float((al[ok] < 10 ** 6).mean()), det_in=float((al[ok & ~R['rev']] < 10 ** 6).mean()), det_out=float((al[ok & R['rev']] < 10 ** 6).mean()), sec=float(b[ok].sum(1).mean()),
                             delay=[float(q) for q in np.quantile(dl, [.1, .5, .9])] if len(dl) else None)
            sp[v] = d; print(v, d, flush=True)
            if v == 2.0: np.savez_compressed('results/spoof_paths.npz', Rt=R['Rt'], tsp=ts, rev=R['rev'])
    out['spoof'] = sp; json.dump(out, open('results/spoof.json', 'w'), indent=1)
