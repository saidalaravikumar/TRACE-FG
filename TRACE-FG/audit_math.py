"""Numerical audit of the algebra used in the paper.
 A1 bounding covariance from the recursion equals the Monte Carlo error covariance under the assumed model
 A2 worst case sign pattern of innovation biases reaches the bias bound (tightness) and never exceeds it
 A3 fixed lag recursion equals a batch least squares solution on a linear problem
 A4 e_full = d_j + e_j and the score function inverts HPL(gamma)
 A5 order statistic rule: coverage of the tolerance bound at level 1-delta
 A6 block e-value has mean <= 1 and P(alarm by N) <= N/c, on full crossings drawn from the assumed model with adverse bias
 A7 the moment bound is preserved under a signed sum of skewed, dependent (martingale) errors
 A8 implicit gradient equals a finite difference through the converged smoother
"""
import math, torch
from scipy import stats
import numpy as np
from simulate import *; from heads import Heads; from smoother import *
_run = run
def run(*a, **k): return _run(*a, restart=False, **k)      # the audit checks the algebra of one minimum
torch.manual_seed(0)
D = simulate(1, 5); D = {k: v.expand(800, *v.shape[1:]).clone() for k, v in D.items()}
h = Heads('net')
P = {k: v.detach() for k, v in h(D).items()}; P['ea'] = 0 * P['ea']   # the ideal generator has no survey error
gen = torch.Generator().manual_seed(3)


def ideal(D, P, shift=None, noise=1.0, cont=False):
    """cont: the AR(1) process runs on through gaps (true stationary channel), so re-entries are correlated."""
    """Regenerate all measurements from the assumed model, optionally with innovation means."""
    D = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in D.items()}; B = D['yg'].shape[0]
    av = D['av']; xi = noise * torch.randn(B, K, NCH, generator=gen, dtype=T)
    xi = xi if shift is None else xi + shift['ch']
    z = torch.zeros_like(xi); rho = P['rc']; q = torch.sqrt(1 - rho ** 2)
    for k in range(K):
        link = (av[:, k] & av[:, k - 1] if not cont else torch.ones_like(av[:, 0])) if k else torch.zeros_like(av[:, 0])
        z[:, k] = torch.where(link, rho * z[:, k - 1] + q * xi[:, k], xi[:, k])
    e = P['m'] + P['s'] * z
    p = D['p'] * 1
    dr = torch.zeros(B, K, dtype=T); b = torch.zeros(B, K, dtype=T)
    b[:, 0] = D['b0'] + 30 * noise * torch.randn(B, generator=gen, dtype=T); dr[:, 0] = noise * torch.randn(B, generator=gen, dtype=T)
    for k in range(1, K):
        dr[:, k] = dr[:, k - 1] + noise * P['sd'] * torch.randn(B, generator=gen, dtype=T)
        b[:, k] = b[:, k - 1] + dr[:, k] + noise * P['sc'] * torch.randn(B, generator=gen, dtype=T)
    D['yg'] = -torch.einsum('bsi,bki->bks', D['u'], p) + b[..., None] + e[..., :NS]
    D['yr'] = torch.linalg.norm(p[:, :, None] - ANCH, dim=-1) + e[..., NS:]
    dp = torch.zeros_like(p); dp[:, 1:] = p[:, 1:] - p[:, :-1]
    s3 = torch.stack([P['sp'], P['sp'], P['sv'] * torch.ones_like(P['sp'])], -1)
    w = noise * torch.randn(B, K, 3, generator=gen, dtype=T) + (0 if shift is None else shift['pdr'])
    D['dm'] = dp + s3 * w
    w = noise * torch.randn(B, K, generator=gen, dtype=T) + (0 if shift is None else shift['baro'])
    zb = torch.zeros(B, K, dtype=T); zb[:, 0] = 0
    for k in range(1, K): zb[:, k] = P['rb'] * zb[:, k - 1] + torch.sqrt(1 - P['rb'] ** 2) * w[:, k]
    D['baro'] = p[..., 2] + P['sb'] * zb
    D['x0'] = p[:, 0] + noise * torch.randn(B, 3, generator=gen, dtype=T) * torch.tensor([4., 4., 1.], dtype=T)
    return D


# A1
DI = ideal(D, P); o = run(DI, P, hyps=True)
for H, nm in ((0, 'full'), (3, 'minus sat 3'), (NH - 1, 'portal')):
    e = o['ph'][:, :, H] - DI['p'][:, :, :2]
    rat = []
    for k in (5, 25, 40, 60, 79):
        C = o['C'][0, k, H]; S = torch.cov(e[:, k].T); rat.append(torch.linalg.eigvals(torch.linalg.solve(C, S)).real)
    r = torch.stack(rat); print('A1', nm, 'eig of C^-1 S range', r.min().item(), r.max().item())
# A1b: channels whose error process runs on through gaps; the bound sigma + ms must cover the Monte Carlo spread
worst = {}
for cont in (False, True):
    acc = {}
    for rep in range(6):
        DC = ideal(D, P, cont=cont); oc = run(DC, P, hyps=True)
        for H, nm in ((0, 'full'), (3, 'minus sat 3'), (NCH + 1, 'portal'), (NH - 1, 'portal minus last FTM')):
            ax = torch.einsum('bkij,bkj->bki', oc['R'][:, :, H], oc['ph'][:, :, H] - DC['p'][:, :, :2])
            acc.setdefault(nm, []).append(ax[:, 8:])
    msk = oc['ms'][0, 8:, 0, 0] > 0
    for H, nm in ((0, 'full'), (3, 'minus sat 3'), (NCH + 1, 'portal'), (NH - 1, 'portal minus last FTM')):
        sg = torch.sqrt(torch.diagonal(torch.einsum('kij,kjl,kml->kim', oc['R'][0, :, H], oc['C'][0, :, H], oc['R'][0, :, H]), dim1=-2, dim2=-1))[8:]
        sd = torch.cat(acc[nm]).std(0); r1 = sd / sg; r2 = sd / (sg + oc['ms'][0, 8:, H])
        worst[(cont, nm)] = dict(reentry_epochs=int(msk.sum()), max_sd_over_sigma=round(r1.max().item(), 3), max_sd_over_sigma_ms=round(r2.max().item(), 3),
                                 max_sd_over_sigma_at_reentry=round(r1[msk].max().item(), 3) if msk.any() else None, mean_sd_over_sigma=round(r1.mean().item(), 3))
for k, v in worst.items(): print('A1b correlated through gaps' if k[0] else 'A1b reset at gaps', k[1], v, flush=True)

# A2: noise free run with adversarial signs found by finite differences of the linear map
D1 = {k: v[:1] for k, v in D.items()}; P1 = {k: (v[:1] if v.dim() >= 2 else v) for k, v in P.items()}
k0 = 40
def err(shift, scale=1e-3):
    s = {k: v * scale for k, v in shift.items()}
    DD = ideal(D1, P1, s, noise=0.0); oo = run(DD, P1, hyps=False, iters=4)
    return ((oo['ph'][0, k0, 0] - DD['p'][0, k0, :2]) / scale), oo
zero = dict(ch=torch.zeros(1, K, NCH, dtype=T), pdr=torch.zeros(1, K, 3, dtype=T), baro=torch.zeros(1, K, dtype=T))
_, oo = err(zero); R = oo['R'][0, k0, 0]
S = {k: torch.zeros_like(v) for k, v in zero.items()}; tot = 0
Bn = int(sum(v.numel() for v in zero.values()))
keys = [(k, i) for k, v in zero.items() for i in range(v.numel())]
DB = {k: v[:1].expand(len(keys), *v.shape[1:]).clone() for k, v in D.items()}; PB = {k: (v[:1].expand(len(keys), *v.shape[1:]).clone() if v.dim() >= 2 else v) for k, v in P.items()}
sh = {k: torch.zeros(len(keys), *v.shape[1:], dtype=T) for k, v in zero.items()}
for n, (k, i) in enumerate(keys): sh[k].view(len(keys), -1)[n, i] = 1e-3
DD = ideal(DB, PB, sh, noise=0.0); o2 = run(DD, PB, hyps=False, iters=4)
sens = torch.einsum('ij,nj->ni', R, (o2['ph'][:, k0, 0] - DD['p'][:, k0, :2]) / 1e-3)
link = torch.zeros_like(D1['av']); link[:, 1:] = D1['av'][:, 1:] & D1['av'][:, :-1]
ax_ = entry_info(D1['av'], P1)
bch = torch.where(link, P1['b'], P1['b'] * torch.sqrt((1 + P1['rc']) / (1 - P1['rc'])) + ax_['rp'] * ax_['bm'])
bv = torch.cat([bch.reshape(-1), (P1['bp'] * torch.ones(K * 3, dtype=T)), P1['bb'] * torch.ones(K, dtype=T)])
print('A2 bias bound by finite differences', (sens.abs() * bv[:, None]).sum(0).tolist(), 'recursion', oo['m'][0, k0, 0].tolist())

# A4
from metrics import hpl, score, KAP
g = torch.rand(800, dtype=T) * 2 + .2
HP = hpl(o, KAP, g[:, None].expand(800, K)); gi = score(o, KAP, HP)
print('A4 separation identity', (o['ph'][:, :, 0] - DI['p'][:, :, :2] - (o['ph'][:, :, 0] - o['ph'][:, :, 5]) - (o['ph'][:, :, 5] - DI['p'][:, :, :2])).abs().max().item(),
      'score inversion err', (gi[:, 1:] - g[:, None]).abs().max().item())
if __import__("os").environ.get("QUICK"): raise SystemExit
# A5
from metrics import order_index
rng = np.random.default_rng(0)
for n, eps, dl in ((5000, 1e-3, .05 / 3), (10000, 1e-3, .05 / 3), (600, 1e-2, .05)):
    r = order_index(n, eps, dl)
    cov = stats.beta(r, n - r + 1).sf(1 - eps)
    sim = np.mean(rng.beta(r, n - r + 1, 200000) >= 1 - eps)
    print('A5', n, eps, 'rank', r, 'of', n, 'P(content>=1-eps)=', cov, sim, 'target', 1 - dl)
# A6: e-values through the real block solver, worst constant bias on all innovations allowed by b (errors at +b, unit variance)
from monitor import block_evalues, detector
def mon(shift, tag, b=None):
    al = []; Em = []
    for s in range(12):
        Ds = simulate(400, 900 + s, faults=False); Ps = {k: v.detach() for k, v in h(Ds).items()}
        Ps['ea'] = 0 * Ps['ea']
        if b is not None: Ps['b'] = Ps['b'] * 0 + b; Ps['bp'] = Ps['bp'] * 0 + b; Ps['bb'] = Ps['bb'] * 0 + b
        sh_ = None
        if shift:
            sh_ = dict(ch=Ps['b'] * shift, pdr=Ps['bp'] * shift, baro=Ps['bb'] * shift)
        DI_ = ideal(Ds, Ps, sh_); oo = run(DI_, Ps, hyps=False); E, _, _ = block_evalues(DI_, Ps, oo['X']); al.append(detector(E)); Em.append(E)
    R_, E_ = torch.cat(al), torch.cat(Em); N_ = E_.shape[1]; m = (E_ != 1).double().sum(0)
    print('A6', tag, 'max block mean of E', round(E_.mean(0).max().item(), 3), 'tested blocks', round(E_[E_ != 1].mean().item(), 3), '+-', round((E_[E_ != 1].std() / (E_ != 1).sum() ** .5).item(), 3),
          *[(a, round((R_ >= N_ / a).any(1).double().mean().item(), 4)) for a in (.3, .1, .05, .01)])
mon(0., 'zero bias, b = 0', 0.); mon(1., 'bias at +b, b = 0.1', .1)
# A7: dependent skewed innovations: scale of the next error depends on the past ones
LGR = np.linspace(-6, 6, 241); LGR = LGR[LGR != 0]
def need_b(x):                             # smallest b with log E exp(l x) <= |l| b + l^2/2 on the grid
    return max((np.log(np.mean(np.exp(l * x))) - l * l / 2) / abs(l) for l in LGR)
n = 2_000_000; base = lambda: (rng.exponential(1, n).clip(0, 3) - .8) * .9
bb0 = need_b(base()); xs = []; sc_ = np.ones(n)
for i in range(4):
    x = sc_ * base(); xs.append(x); sc_ = np.where(x > .5, 1.0, 0.6)      # |scale| <= 1 keeps the conditional bound
bbs = max(bb0, need_b(.6 * base()), 0); sg = np.array([1., -.7, .4, -.2]); y = sum(s * x for s, x in zip(sg, xs))
mbar, sbar = bbs * np.abs(sg).sum(), math.sqrt((sg ** 2).sum())
print('A7 b', round(bbs, 3), 'max of log mgf minus bound', max(np.log(np.mean(np.exp(l * y))) - abs(l) * mbar - l * l * sbar ** 2 / 2 for l in LGR),
      'tail ratio', max(float((np.abs(y) > mbar + k * sbar).mean() / (2 * math.exp(-k * k / 2))) for k in np.linspace(0, 3.5, 15)))
# A8 implicit gradient against a finite difference through the converged smoother
from train import window_grad
Dg = simulate(6, 77, faults=False); k0 = 5                      # window starts at epoch 0: prior does not depend on theta
def pos(net, it=12):
    with torch.no_grad(): return run(Dg, net(Dg), hyps=False, iters=it)['ph'][:, k0, 0].sum().item()
for nm in ('rho_raw', 'ls'):
    prm = getattr(h, nm); st = run(Dg, {a: b.detach() for a, b in h(Dg).items()}, hyps=False, iters=12, keep=[k0])['store'][k0]
    h.zero_grad(); window_grad(Dg, h(Dg), st, k0)[0].sum().backward(); ga = prm.grad.clone(); gf = torch.zeros_like(ga)
    for i in range(len(prm)):
        with torch.no_grad():
            prm[i] += 1e-4; a_ = pos(h); prm[i] -= 2e-4; b_ = pos(h); prm[i] += 1e-4
        gf[i] = (a_ - b_) / 2e-4
    print('A8', nm, 'implicit', [round(v, 4) for v in ga.tolist()], 'finite difference', [round(v, 4) for v in gf.tolist()])
# A3 recursion against a batch solution: same linear system, window as long as the record
import smoother
L0 = smoother.L; D3 = {k: (v[:, :30] if v.dim() > 1 and v.shape[1] == K else v) for k, v in simulate(8, 78).items()}
P3 = {k: v.detach() for k, v in h(D3).items()}
oA = run(D3, P3, iters=3); smoother.L = 31; oB = run(D3, P3, iters=3); smoother.L = L0
print('A3 fixed lag vs batch: max position gap (m)', (oA['ph'][:, :, 0] - oB['ph'][:, :, 0]).norm(dim=-1).max().item(),
      'median', (oA['ph'][:, :, 0] - oB['ph'][:, :, 0]).norm(dim=-1).median().item(), 'relative sigma gap',
      ((torch.diagonal(oA['C'], dim1=-2, dim2=-1) / torch.diagonal(oB['C'], dim1=-2, dim2=-1)).sqrt() - 1).abs().max().item(),
      'bias bound gap', (oA['m'] - oB['m']).abs().max().item())
# A3b: satellites only, every factor is linear, so the recursion must equal the batch solution to rounding
D3['av'] = D3['av'].clone(); D3['av'][..., NS:] = False
oA = run(D3, P3, iters=3); smoother.L = 31; oB = run(D3, P3, iters=3); smoother.L = L0
print('A3b linear case, all', NH, 'hypotheses: position gap', (oA['ph'] - oB['ph']).abs().max().item(), 'covariance gap', (oA['C'] - oB['C']).abs().max().item(),
      'bias bound gap', (oA['m'] - oB['m']).abs().max().item(), 're-entry term gap', (oA['ms'] - oB['ms']).abs().max().item(), 'largest re-entry term', oB['ms'].max().item())
