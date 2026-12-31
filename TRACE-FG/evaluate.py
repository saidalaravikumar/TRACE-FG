"""Monte Carlo evaluation: calibration, certification, test, spoofing, shift. Usage: evaluate.py METHOD [ncal ntest]"""
import sys, os, time, json, math
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np, torch, multiprocessing as mp
from simulate import simulate, K, T, NS, NCH
from heads import Heads
from smoother import run, run_chunked
from metrics import hpl_h, score, order_index, shape_radius, KAP, KAP_G, NH
from monitor import block_evalues, detector
K0 = 8                                              # initialisation epochs left out
EPS, DELTA = 1e-3, 0.05                             # per crossing and zone; overall confidence 1-DELTA
BS = 100
CFG = dict(nominal=('nominal', False), static=('static', True), nll=('net', False), meas=('net', True),
           trace=('net', True), trace_rho0=('net', True), trace_nostore=('net', True), trace_norestart=('net', True))
HEAD = dict(trace_nostore='trace', trace_norestart='trace', robust='nominal', cauchy='nominal', nll_rho0='nll')
# version 7 baselines: robust factor graph (Huber or Cauchy rows, Gaussian solution separation), likelihood heads without correlation
CFG.update(robust=('nominal', False), cauchy=('nominal', False), nll_rho0=('net', False))
ROBUST = dict(robust='huber', cauchy='cauchy')
# version 6: estimate with the likelihood heads, bound that estimate with moment heads through the exact raw gains
SEP = dict(trace6='trace6', trace6_rho0='trace6', trace6_nostore='trace6', trace6_norestart='trace6', static6='static', meas6='meas')
for _m in SEP: CFG[_m] = ('net', True)
SHAPES = ['L', ('G', 0.), ('G', 0.1), ('G', 0.2), ('G', 0.4), ('G', 0.8)]
TUNE = 9_000_000                                    # tuning seeds: shape choice only (apart from calibration and test)


def load(method):
    if method in SEP:
        h = load_bound(SEP[method])
        if method == 'trace6_rho0': h.rho = lambda: torch.sigmoid(h.rho_raw) * 0
        return h
    mode, bias = CFG[method]; h = Heads(mode, bias=bias); h.load_state_dict(torch.load(f'results/head_{HEAD.get(method, method)}.pt')); h.eval()
    if method in ('trace_rho0', 'nll_rho0'): h.rho = lambda: torch.sigmoid(h.rho_raw) * 0
    return h


def load_bound(name):
    h = Heads('static' if name == 'static' else 'net', bias=True); h.load_state_dict(torch.load(f'results/head_{name}.pt')); h.eval()
    return h


def models(M, D):
    """(estimate heads, bounding heads) evaluated on D."""
    if M in SEP: return load('nll')(D), load(M)(D)
    P = load(M)(D); return P, P


def run_m(M, D, **kw):
    P, PB = models(M, D)
    return (run_chunked(D, P, PB=PB, **kw) if M in SEP else run(D, P, **kw)), P, PB


def sigma_x(o):
    """Per axis spread of the bound (rotated frame), full graph."""
    if 'sv' in o: return o['sv'][:, :, 0] + o['ms'][:, :, 0]
    R = o['R'][:, :, 0]
    return torch.sqrt(torch.diagonal(R @ o['C'][:, :, 0] @ R.transpose(-1, -2), dim1=-2, dim2=-1).clamp(min=1e-12)) + o['ms'][:, :, 0]


def gam_of(M):
    ev = json.load(open(f'results/eval_{M}.json'))
    return (ev['gamma'], ev['gamma_noportal'], ev['shape'], ev['shape_np']) if M in SEP else (ev['gamma'], ev['gamma_noportal'])


def work(a):
    method, seed, kw, gam, full, mon = a
    torch.set_num_threads(1)
    with torch.no_grad():
        D = simulate(BS, seed, **kw); kap = KAP if CFG[method][1] else KAP_G
        if method in SEP:
            P = load('nll')(D); PB = load(method)(D)
            o = run_chunked(D, P, PB=PB, nostore=method.endswith('nostore'), restart=not method.endswith('norestart'))
        else:
            P = load(method)(D); PB = P
            o = run(D, P, nostore=method == 'trace_nostore', restart=method != 'trace_norestart', robust=ROBUST.get(method))
        e = (o['ph'][:, :, 0] - D['p'][:, :, :2]).norm(dim=-1)
        z = D['zone']; o1 = {k: (v[:, :, :NCH + 1] if k in ('ph', 'm', 'ms', 'C', 'R', 'sv') else v) for k, v in o.items()}
        r = dict(e=e, z=z, ef=o['X'][:, :, :2] * 0)
        if method in SEP:                                   # one score per certified shape
            A = [shape_radius(o, sh) for sh in SHAPES]; A1 = [shape_radius(o1, sh) for sh in SHAPES]
            r['sc'] = torch.stack([score(o, kap, e, a_) for a_ in A], -1); r['sc_np'] = torch.stack([score(o1, kap[:NCH + 1], e, a_) for a_ in A1], -1)
        else:
            A = A1 = None; r['sc'] = score(o, kap, e); r['sc_np'] = score(o1, kap[:NCH + 1], e)
        ea = (o['alt'] - D['p'][:, :, :2]).norm(dim=-1); r['wi'] = (o['dcost'] < 1e8) & (ea < e); r['amb'] = o['dcost'] < math.log(1000.)
        g1 = torch.ones(BS, K, dtype=T); h1 = hpl_h(o, kap, g1); r['h1'] = h1.max(-1).values; r['h0'] = h1[..., 0]
        # state protection with the full graph only, per axis normalised errors (bounding plots)
        ax = torch.einsum('bkij,bkj->bki', o['R'][:, :, 0], o['ph'][:, :, 0] - D['p'][:, :, :2])
        if 'sv' in o: sx = o['sv'][:, :, 0]
        else: sx = torch.sqrt(torch.diagonal(torch.einsum('bkij,bkjl,bkml->bkim', o['R'][:, :, 0], o['C'][:, :, 0], o['R'][:, :, 0]), dim1=-2, dim2=-1).clamp(min=1e-12))
        sx = sx + o['ms'][:, :, 0]; r['zn'] = (ax.abs() - o['m'][:, :, 0]) / sx; r['sx'] = sx; r['mb'] = o['m'][:, :, 0]
        if gam is not None and gam[0] == 'grid':            # tuning: HPL of every shape at its own gamma
            r['hgrid'] = torch.stack([hpl_h(o, kap, torch.tensor(gam[1][i], dtype=T)[z], A[i]).max(-1).values for i in range(len(SHAPES))], -1)
        elif gam is not None:
            if A is None: a0 = a1 = None
            else:
                sh = torch.tensor(gam[2], dtype=torch.long)[z]            # chosen shape per zone, per epoch
                a0 = torch.gather(torch.stack(A, -1), -1, sh[:, :, None, None].expand(*A[0].shape, 1))[..., 0]
                sn = torch.tensor(gam[3], dtype=torch.long)[z]
                a1 = torch.gather(torch.stack(A1, -1), -1, sn[:, :, None, None].expand(*A1[0].shape, 1))[..., 0]
            gz = torch.tensor(gam[0], dtype=T)[z]; hh = hpl_h(o, kap, gz, a0); r['hc'] = hh.max(-1).values; r['jmax'] = hh.argmax(-1)
            gz = torch.tensor(gam[1], dtype=T)[z]; r['hc_np'] = hpl_h(o1, kap[:NCH + 1], gz, a1).max(-1).values
        if mon:
            E, ends, _ = block_evalues(D, PB, o['X']); r['E'] = E; r['Rt'] = detector(E); r['tsp'] = D['t_sp']; r['rev'] = D['rev']
        return {k: (v.float() if v.is_floating_point() else v).numpy() for k, v in r.items() if k != 'ef'}


def batch(pool, method, seeds, kw={}, gam=None, mon=False):
    R = pool.map(work, [(method, s, kw, gam, True, mon) for s in seeds], chunksize=2)
    return {k: np.concatenate([x[k] for x in R]) for k in R[0]}


def zone_scores(R, key='sc'):
    s = R[key][:, K0:]; z = R['z'][:, K0:]
    if s.ndim == 3: z = z[..., None]
    return np.stack([np.where(z == q, s, 0).max(1) for q in range(3)], 1)          # [n,3] or [n,3,nshape]


def tune_shapes(pool, M, n=4000, eps=3e-3):
    """Pick the certified radius shape per zone on tuning crossings: for each shape, gamma at the empirical
    1-eps quantile of the zone scores, then the shape with the smallest median HPL in that zone."""
    seeds = range(TUNE, TUNE + n // BS); out = {}
    for key, gk in (('sc', 0), ('sc_np', 1)):
        R = batch(pool, M, seeds); S = zone_scores(R, key)
        G = np.quantile(S, 1 - eps, axis=0, method='higher').T                     # [nshape,3]
        gam = [list(map(float, G[i])) for i in range(len(SHAPES))]
        if key == 'sc':
            H = batch(pool, M, seeds, gam=('grid', gam))['hgrid'][:, K0:]; z = R['z'][:, K0:]
            med = np.array([[np.median(H[..., i][z == q]) for q in range(3)] for i in range(len(SHAPES))])
            out['shape'] = [int(np.argmin(med[:, q])) for q in range(3)]; out['tune_median_hpl'] = med.tolist(); out['tune_gamma'] = gam
        else:
            out['shape_np'] = out['shape']
    return out


def certify(S, eps=EPS, delta=DELTA / 3):
    r = order_index(len(S), eps, delta)
    return [float(np.sort(S[:, q])[r - 1]) for q in range(3)]


def summary(R, key):
    e, h, z = R['e'][:, K0:], R[key][:, K0:], R['z'][:, K0:]; AL = np.array([10., 5., 5.]); out = {}
    for q, n in enumerate(('outdoor', 'transition', 'indoor')):
        m = z == q; mi = (e > h) & m
        out[n] = dict(p50=float(np.median(e[m])), p95=float(np.quantile(e[m], .95)), hpl50=float(np.median(h[m])), hpl95=float(np.quantile(h[m], .95)),
                      avail=float((h[m] < AL[q]).mean()), mi_epoch=float(mi.sum() / m.sum()), mi_cross=float(mi.any(1).mean()), hmi_cross=float((mi & (e > AL[q]) & (h < AL[q])).any(1).mean()))
    out['cross'] = float((e > h).any(1).mean())
    return out


if __name__ == '__main__':
    M = sys.argv[1]; nc, nt = (int(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (20000, 40000)
    t = time.time(); res = {}
    with mp.get_context('spawn').Pool(int(os.environ.get('NP', 9))) as pool:
        if M in SEP:
            tu = tune_shapes(pool, M); res.update(tu); sh, shn = tu['shape'], tu['shape_np']
            print(M, 'shapes', [SHAPES[i] for i in sh], flush=True)
        C = batch(pool, M, range(2_000_000, 2_000_000 + nc // BS))
        S, Sn = zone_scores(C), zone_scores(C, 'sc_np')
        if M in SEP:
            S = np.stack([S[:, q, sh[q]] for q in range(3)], 1); Sn = np.stack([Sn[:, q, shn[q]] for q in range(3)], 1)
        g, gn = certify(S), certify(Sn)
        g_dep = [max(1., x) for x in g] if CFG[M][1] else g
        res.update(gamma=g, gamma_noportal=gn, gamma_dep=g_dep, n_cal=nc, rank=order_index(nc, EPS, DELTA / 3))
        gm = (g, gn, sh, shn) if M in SEP else (g, gn)
        V = batch(pool, M, range(3_000_000, 3_000_000 + nt // BS), gam=gm, mon=(M in ('trace', 'trace6')))
        res['cert'] = summary(V, 'hc'); res['model'] = summary(V, 'h1'); res['noportal'] = summary(V, 'hc_np'); res['ffonly'] = summary(V, 'h0')
        np.savez_compressed(f'results/cal_{M}.npz', S=S, Sn=Sn)
        if M in SEP:
            Sv, Snv = zone_scores(V), zone_scores(V, 'sc_np')
            Sv = np.stack([Sv[:, q, sh[q]] for q in range(3)], 1); Snv = np.stack([Snv[:, q, shn[q]] for q in range(3)], 1)
        else: Sv, Snv = zone_scores(V), zone_scores(V, 'sc_np')
        np.savez_compressed(f'results/test_{M}.npz', **{k: v for k, v in V.items() if k not in ('sc', 'sc_np', 'S_all')}, S=Sv, Sn=Snv)
    res['n_test'] = nt; res['time_s'] = time.time() - t; json.dump(res, open(f'results/eval_{M}.json', 'w'), indent=1)
    print(M, 'gamma', g, 'noportal', gn, 'time', res['time_s'])
    for k in ('cert', 'model', 'noportal'):
        print(k, 'cross MI', res[k]['cross'])
        for n in ('outdoor', 'transition', 'indoor'): print('  ', n, {a: round(b, 5) for a, b in res[k][n].items()})
