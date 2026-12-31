"""Studies added in the revision. Run after evaluate.py trace.
 lin    nonlinear remainder: error of the converged smoother minus the error of the graph linearised at the true path
 pdr    tail of the normalised indoor error for five PDR heading error models (fault free)
 pairs  simultaneous faults: crossing failure rate of the certified and of the model HPL, with Clopper Pearson intervals
"""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np, torch, multiprocessing as mp
from scipy import stats
from simulate import simulate, T, K
from smoother import run
from evaluate import load, batch, summary, K0, run_m, sigma_x, gam_of
M6 = os.environ.get('METHOD', 'trace6')
TG = np.linspace(0, 6, 121)


def cp(k, n, a=0.05):
    """Clopper Pearson interval of a binomial proportion."""
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def lin_work(seed):
    torch.set_num_threads(1)
    with torch.no_grad():
        D = simulate(100, seed, faults=False)
        o = run_m(M6, D, hyps=False, restart=True)[0]
        Xt = torch.cat([D['p'], D['b'][..., None], D['dr'][..., None]], -1)
        ol = run_m(M6, D, hyps=False, Xlin=Xt)[0]
        R = o['R'][:, :, 0]; s = sigma_x(o)
        e = o['ph'][:, :, 0] - D['p'][:, :, :2]; el = ol['ph'][:, :, 0] - D['p'][:, :, :2]
        dn = torch.einsum('bkij,bkj->bki', R, e - el).abs() / s                      # remainder in units of sigma
        tl = (torch.einsum('bkij,bkj->bki', R, el).abs() - ol['m'][:, :, 0]) / s      # normalised excess of the linear graph
        t = (torch.einsum('bkij,bkj->bki', R, e).abs() - o['m'][:, :, 0]) / s
        z = D['zone'][:, K0:]; dn, tl, t = dn[:, K0:], tl[:, K0:], t[:, K0:]
        dm = (e - el).norm(dim=-1)[:, K0:]
        return dict(dn=[dn[z == q].numpy().ravel() for q in range(3)], dm=[dm[z == q].numpy() for q in range(3)],
                    tl=[np.array([(tl[z == q] > x).sum().item() for x in TG]) for q in range(3)],
                    t=[np.array([(t[z == q] > x).sum().item() for x in TG]) for q in range(3)], n=[2 * int((z == q).sum()) for q in range(3)])


def pdr_work(a):
    kind, seed = a; torch.set_num_threads(1)
    with torch.no_grad():
        D = simulate(100, seed, faults=False, pdr=kind); o = run_m(M6, D, hyps=False)[0]
        R = o['R'][:, :, 0]; s = sigma_x(o)
        t = ((torch.einsum('bkij,bkj->bki', R, o['ph'][:, :, 0] - D['p'][:, :, :2]).abs() - o['m'][:, :, 0]) / s)[:, K0:]
        z = D['zone'][:, K0:]
        return np.array([(t[z == 2] > x).sum().item() for x in TG] + [2 * int((z == 2).sum())])


if __name__ == '__main__':
    what = sys.argv[1:] or ['lin', 'pdr', 'pairs']; out = json.load(open('results/studies.json')) if os.path.exists('results/studies.json') else {}
    with mp.get_context('spawn').Pool(int(os.environ.get('NP', 5))) as pool:
        if 'lin' in what:
            R = pool.map(lin_work, range(8_000_000, 8_000_040))
            d = {}
            for q, zn in enumerate(('outdoor', 'transition', 'indoor')):
                dn = np.concatenate([r['dn'][q] for r in R]); dm = np.concatenate([r['dm'][q] for r in R]); n = sum(r['n'][q] for r in R)
                d[zn] = dict(q50=float(np.median(dn)), q99=float(np.quantile(dn, .99)), q999=float(np.quantile(dn, .999)), frac_01=float((dn > .1).mean()), frac_05=float((dn > .5).mean()),
                             metres_q99=float(np.quantile(dm, .99)), metres_max=float(dm.max()), frac_3m=float((dm > 3).mean()),
                             tail_lin=(sum(r['tl'][q] for r in R) / n).tolist(), tail=(sum(r['t'][q] for r in R) / n).tolist())
                print('lin', zn, {k: v for k, v in d[zn].items() if 'tail' not in k}, flush=True)
            out['lin'] = d; out['t'] = TG.tolist()
        if 'pdr' in what:
            d = {}
            for kind in ('white', 'corr', 'const', 'slow', 'walk'):
                r = np.sum(pool.map(pdr_work, [(kind, 8_100_000 + s) for s in range(40)]), 0); d[kind] = (r[:-1] / r[-1]).tolist()
                i4 = int(np.argmin(np.abs(TG - 4))); print('pdr', kind, 'P(t>4)', d[kind][i4], 'bound', 2 * np.exp(-8), flush=True)
            out['pdr'] = d; out['t'] = TG.tolist()
        if 'pairs' in what:
            gam = gam_of(M6); d = {}
            for f in (('sat',), ('uwb',), ('ftm',), ('portal',), ('portal', 'sat'), ('portal', 'uwb'), ('portal', 'ftm'), ('sat', 'ftm'), ('uwb', 'ftm')):
                V = batch(pool, M6, range(8_200_000 + 1000 * len(d), 8_200_000 + 1000 * len(d) + 10), dict(force=f), gam)
                e, z = V['e'][:, K0:], V['z'][:, K0:]; nc = len(e)
                row = {}
                for key, nm in (('hc', 'cert'), ('h1', 'model')):
                    fail = (e > V[key][:, K0:]); k_ = int(fail.any(1).sum())
                    row[nm] = dict(k=k_, n=nc, rate=k_ / nc, ci=cp(k_, nc))
                row['hpl50'] = [float(np.median(V['hc'][:, K0:][z == q])) for q in range(3)]
                d['+'.join(f)] = row; print('pairs', f, row, flush=True)
            out['pairs'] = d
    json.dump(out, open('results/studies.json', 'w'), indent=1)
