"""Write the data behind every result figure to figure_data/ (*.json and *.mat), read by py_figs.py."""
import json, os, numpy as np, torch
from scipy.io import savemat
from scipy import stats
from simulate import NCH
from studies import cp
R = 'results/'; O = 'figure_data/'; os.makedirs(O, exist_ok=True)
ZN = ('outdoor', 'transition', 'indoor'); AL = [10., 5., 5.]; K0 = 8
M = ['nominal', 'nll', 'static6', 'meas6', 'trace6']
LAB = dict(nominal='signal strength', nll='likelihood', static6='static bound', meas6='range bound', trace6='TRACE-FG')
COL = dict(nominal=[.35, .35, .35], nll=[.482, .196, .58], static6=[.902, .624, 0], meas6=[0, .62, .451], trace6=[0, .447, .698])
MK = dict(nominal='s', nll='^', static6='d', meas6='v', trace6='o'); LS = dict(nominal='--', nll='-.', static6=':', meas6='--', trace6='-')
BLUE, VERM, GREEN, GREY, PURP = COL['trace6'], [.835, .369, 0], COL['meas6'], COL['nominal'], COL['nll']


def ser(m, x, y, **k): return dict(id=m, label=LAB[m], x=list(map(float, x)), y=list(map(float, y)), color=COL[m], marker=MK[m], line=LS[m], proposed=(m == 'trace6'), **k)
def dump(d): json.dump(d, open(O + d['name'] + '.json', 'w'), indent=1)


def bounding():
    B = np.load(R + 'bounding.npz'); t = B['t']
    for q, z in enumerate(ZN):
        S = [dict(kind='ref', x=t[::2].tolist(), y=np.minimum(1, 2 * np.exp(-t[::2] ** 2 / 2)).tolist(), label='theory: moment bound', color=[0, 0, 0], line='-'),
             dict(kind='ref', x=t[1::2].tolist(), y=(2 * stats.norm.sf(t[1::2])).tolist(), label='theory: Gaussian', color=[.45, .45, .45], line=':')]
        for m in ('nominal', 'nll', 'trace6'):
            y = B[m][q]; i = np.arange(0, 101, 10); i = i[y[i] > 2e-6]; S.append(ser(m, t[i], y[i])); S[-1]['label'] = 'data: ' + LAB[m]
        dump(dict(name=f'bound_{z}', layout='trio', xlabel='Normalised excess {\\itt}', ylabel='Pr(excess > {\\itt})', yscale='log', xlim=[0, 5], ylim=[1e-11, 2],
                  xticks=[0, 1, 2, 3, 4, 5], yticks=[1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1], lock_ylim=True, legend='southwest', series=S))


def stanford():
    T = dict(np.load(R + 'test_trace6.npz')); e, h, z = T['e'][:, K0:], T['hc'][:, K0:], T['z'][:, K0:]; d = dict(AL=np.array(AL)); txt = []; tick = []
    for q in range(3):
        L, tk = ((15, 5), (30, 10), (15, 5))[q]; b = np.linspace(0, L, 76); m = z == q
        d[f'N{q+1}'] = np.histogram2d(np.minimum(e[m], L - 1e-6), np.minimum(h[m], L - 1e-6), [b, b])[0]; d[f'x{q+1}'] = b; tick.append(tk)
        f = (e > h) & m; n = int(f.any(1).sum()); lo, hi = cp(n, len(e)); nw = int((f & T['wi'][:, K0:]).any(1).sum())
        txt.append(f'{n} of {len(e)} crossings fail\n95% CI {lo:.1e} to {hi:.1e}\nwrong intersection: {nw}')
        w = f & T['wi'][:, K0:]; d[f'w{q+1}'] = np.stack([e[w], h[w]], 1) if w.any() else np.zeros((0, 2))
        o = f & ~T['wi'][:, K0:]; d[f'f{q+1}'] = np.stack([e[o], h[o]], 1) if o.any() else np.zeros((0, 2))
    d['tick'] = np.array(tick, float); d['txt'] = np.array(txt, object); savemat(O + 'stanford.mat', d)


def raincloud():
    d = dict(AL=np.array(AL), names=np.array([LAB[m] for m in M], object)); lo, hi = [9e9] * 3, [0] * 3; rng = np.random.default_rng(0); d['med'] = np.zeros((3, 5))
    for j, m in enumerate(M):
        T = np.load(R + f'test_{m}.npz'); h, z = T['hc'][:, K0:], T['z'][:, K0:]
        for q in range(3):
            x = h[z == q]; d['med'][q, j] = np.median(x); x = rng.choice(x, 20000, replace=False); d[f'h{q+1}_{j+1}'] = x
            lo[q] = min(lo[q], np.quantile(x, .001)); hi[q] = max(hi[q], np.quantile(x, .999))
    for q in range(3): d[f'xl{q+1}'] = np.array([lo[q] * .8, hi[q] * 3.5])
    savemat(O + 'raincloud.mat', d)


def timeline():
    """One ingress at the 90th percentile of transition error: certified HPL of TRACE-FG and of the likelihood model."""
    from simulate import simulate, K, T as DT
    from evaluate import load, work, gam_of
    torch.set_num_threads(4); seed = 3_000_003
    rt = work(('trace6', seed, {}, gam_of('trace6'), True, False)); rn = work(('nll', seed, {}, gam_of('nll'), True, False))
    D = simulate(100, seed)
    with torch.no_grad(): sg = torch.where(D['av'], load('trace6')(D)['s'], torch.tensor(float('nan'), dtype=DT))
    z = rt['z']; e = rt['e']; ht = rt['hc']; w = ((z == 1) * e).max(1); rev = D['rev'].numpy(); s = slice(K0, K)
    ok = (~rev) & (e[:, K0:] < ht[:, K0:]).all(1)
    i = int(np.argmin(np.where(ok, np.abs(w - np.quantile(w[~rev], .9)), 9e9)))
    scl = np.linalg.norm(rt['sx'], axis=-1); mb = np.linalg.norm(rt['mb'], axis=-1)
    print('timeline crossing', i, 'max transition error', w[i], 'exceed', int((e[i] > ht[i])[s].sum()))
    savemat(O + 'timeline.mat', dict(t=np.arange(K)[s].astype(float), sig=sg[i, s].T.numpy(), z=z[i, s], nll=rn['hc'][i, s], trace=ht[i, s],
                                     trnp=rt['hc_np'][i, s], e=e[i, s], scl=scl[i, s], mb=mb[i, s], ymax=float(max(ht[i, s].max(), rn['hc'][i, s].max())) * 2))


def certificate():
    X = json.load(open(R + 'extras.json')); n = np.unique(np.round(np.logspace(np.log10(30), np.log10(5e4), 40))); S = []
    for d_, lab, c, ls in ((.05, '\\delta = 0.05', BLUE, '-'), (.001, '\\delta = 0.001', VERM, '--')):
        S.append(dict(id=lab, label=lab, x=n.tolist(), y=(1 - (d_ / 3) ** (1 / n)).tolist(), color=c, marker='none', line=ls, proposed=d_ == .05))
    S.append(dict(id='pts', label='this study', x=[20000], y=[1e-3], color=BLUE, marker='o', line='none'))
    f = lambda n: 1 - (.05 / 3) ** (1 / n)
    dump(dict(name='cert_n', layout='pair', xlabel='Independent calibration crossings {\\itn}', ylabel='Smallest certifiable risk {\\it\\epsilon}', xscale='log', yscale='log', xlim=[30, 5e4], ylim=[5e-5, .4],
              xticks=[100, 1000, 10000], yticks=[1e-4, 1e-3, 1e-2, 1e-1], lock_ylim=True, legend='northeast', series=S,
              gains=[dict(type='callout', point=[60, f(60)], text_at=[70, 1.2e-3], text='60 crossings: 0.066'), dict(type='callout', point=[4093, f(4093)], text_at=[2500, 2e-4], text='4093 crossings: 0.001')]))
    S = []
    for (m, eps), c, ls in zip(((200, .03), (1000, .005), (5000, .001)), (PURP, GREEN, BLUE), ('-.', '--', '-')):
        x = np.sort(np.load(R + f'cov_{m}.npy').max(1) / eps); y = (np.arange(len(x)) + 1) / len(x); i = np.linspace(0, len(x) - 1, 60).astype(int)
        S.append(dict(id=str(m), label=f'{{\\itn}} = {m}, {{\\it\\epsilon}} = {eps:g}', x=x[i].tolist(), y=y[i].tolist(), color=c, marker='none', line=ls, proposed=m == 5000))
    S += [dict(kind='vline', x=1.0), dict(kind='hline', y=.95, label='required 0.95')]
    dump(dict(name='cert_cov', layout='pair', xlabel='Worst zone risk on test data divided by {\\it\\epsilon}', ylabel='Fraction of calibration sets', xlim=[0, 1.6], ylim=[0, 1.05], lock_ylim=True, legend='southeast', series=S))


def monitor():
    X = json.load(open(R + 'spoof.json')); sp = X['spoof']; v = sorted(map(float, sp)); G = lambda f: [f(sp[str(a)]) for a in v]
    Z = np.load(R + 'spoof_paths.npz'); BL = 10; ends = np.arange(BL, 80, BL); i = np.where(~Z['rev'])[0]
    grid = np.arange(-5, 21, 5); col = {q: [] for q in grid}
    for r, t in zip(np.clip(np.nan_to_num(Z['Rt'][i], posinf=1e28), 1e-3, 1e28), Z['tsp'][i]):
        for a, b in zip(ends - t, r):
            q = int(5 * np.floor(a / 5))
            if q in col: col[q].append(b)
    qs = {p: [float(np.quantile(col[q], p)) for q in grid] for p in (.1, .5, .9)}; xg = (grid + 2.5).tolist()
    S = [dict(kind='band', x=xg, lo=qs[.1], hi=qs[.9], color=BLUE), dict(label='median, 10% to 90%', x=xg, y=qs[.5], color=BLUE, marker='o', line='-', proposed=True),
         dict(kind='hline', y=X['c_th'], label='{\\itc} = {\\itN}/{\\it\\alpha}'), dict(kind='hline', y=X['c_cal'], label='{\\itc}_{cal}', color=GREEN, line='-.'), dict(kind='vline', x=0)]
    dump(dict(name='mon_path', layout='trio', xlabel='Time since onset (s)', ylabel='Evidence {\\itR_n}', yscale='log', xlim=[-5, 25], ylim=[5e-4, 1e32], yticks=[1, 1e10, 1e20], xticks=[0, 10, 20], legend='northwest', lock_ylim=True, series=S))
    xx = dict(xlabel='Pull off rate (m/s)', xscale='log', xlim=[.22, 4.6], xticks=[.25, .5, 1, 2, 4], xticklabels=['0.25', '0.5', '1', '2', '4'])
    dump(dict(name='mon_det', layout='trio', ylabel='Detection probability', ylim=[0, 1.05], yticks=[0, .25, .5, .75, 1], legend='northwest', **xx, series=[
        dict(id='a', label='ingress, {\\itc}', x=v, y=G(lambda d: d['any']['det_in']), color=BLUE, marker='o', line='-', proposed=True), dict(id='b', label='ingress, {\\itc}_{cal}', x=v, y=G(lambda d: d['cal']['det_in']), color=GREEN, marker='v', line='-.'),
        dict(id='c', label='egress, {\\itc}', x=v, y=G(lambda d: d['any']['det_out']), color=VERM, marker='s', line='--')]))
    dump(dict(name='mon_exp', layout='trio', ylabel='Unflagged failure time (s)', ylim=[0, 20], legend='northwest', **xx, series=[
        dict(id='n', label='no monitor', x=v, y=G(lambda d: d['sec_none']), color=VERM, marker='s', line='--'), dict(id='m', label='monitor, {\\itc}', x=v, y=G(lambda d: d['any']['sec']), color=BLUE, marker='o', line='-', proposed=True),
        dict(id='q', label='monitor, {\\itc}_{cal}', x=v, y=G(lambda d: d['cal']['sec']), color=GREEN, marker='v', line='-.')], gains=[dict(type='ygap', at=3, unit='percent', fmt='%.0f%%', **{'from': 'm', 'to': 'n'}, pos='left')]))


def shift():
    X = json.load(open(R + 'extras.json'))['shift']; g = lambda p, xs, k, q=1: [max(X[f'{p}{x:g}'][k][q], 6e-5) for x in xs]; xs = [1, 2, 3]
    dump(dict(name='shift_portal', layout='pair', xlabel='Portal reflection scale relative to calibration', ylabel='Transition failure per crossing', yscale='log', xlim=[.93, 3.2], xticks=xs, ylim=[3e-4, 3e-2], yticks=[1e-3, 1e-2], lock_ylim=True, legend='northwest', legend_cols=1, series=[
        dict(id='fn', label='no UWB, no portal hypothesis', x=xs, y=g('ftm', xs, 'noportal'), color=VERM, marker='s', line='--'), dict(id='ft', label='no UWB, with portal hypothesis', x=xs, y=g('ftm', xs, 'cert'), color=BLUE, marker='o', line='-', proposed=True),
        dict(id='un', label='all anchors, no portal hypothesis', x=xs, y=g('portal', xs, 'noportal'), color=PURP, marker='^', line=':'), dict(id='ut', label='all anchors, with portal hypothesis', x=xs, y=g('portal', xs, 'cert'), color=GREEN, marker='v', line='-.'),
        dict(kind='hline', y=1e-3, label='')], gains=[dict(type='ygap', at=3, unit='ratio', pos='right', color=BLUE, **{'from': 'fn', 'to': 'ft'})]))


def pdr():
    X = json.load(open(R + 'studies.json')); t = np.array(X['t']); i = np.arange(0, 121, 6)
    lab = dict(white='white', corr='correlated', const='constant bias', slow='slowly varying bias (default)', walk='random walk')
    cc = dict(white=GREY, corr=PURP, const=GREEN, slow=BLUE, walk=VERM); mk = dict(white='s', corr='^', const='d', slow='o', walk='v'); ls = dict(white=':', corr='-.', const='--', slow='-', walk='--')
    S = [dict(kind='ref', x=t[::2].tolist(), y=np.minimum(1, 2 * np.exp(-t[::2] ** 2 / 2)).tolist(), label='moment bound, {\\itb} = 0', color=[0, 0, 0], line='-')]
    for k in ('white', 'corr', 'const', 'slow', 'walk'):
        y = np.array(X['pdr'][k]); j = i[y[i] > 2e-6]; S.append(dict(id=k, label=lab[k], x=t[j].tolist(), y=y[j].tolist(), color=cc[k], marker=mk[k], line=ls[k], proposed=k == 'slow'))
    dump(dict(name='pdr_tail', layout='col', xlabel='Normalised indoor excess {\\itt}', ylabel='Pr(excess > {\\itt})', yscale='log', xlim=[0, 6], ylim=[1e-6, 2], xticks=[0, 1, 2, 3, 4, 5, 6], yticks=[1e-6, 1e-4, 1e-2, 1], lock_ylim=True, legend='southwest', series=S))


if __name__ == '__main__':
    import sys
    for f in (sys.argv[1:] or ['bounding', 'stanford', 'raincloud', 'timeline', 'monitor', 'shift', 'pdr']): globals()[f](); print('wrote', f)
