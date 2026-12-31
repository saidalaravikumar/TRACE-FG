"""Protection level, inflation score, tolerance bound and e-detector."""
import torch, numpy as np
from scipy import stats
from simulate import NS, NU, NF, NCH, T, P_FAULT
P_IR = 1e-4                                            # per epoch target of the model based bound
NH = 2 + 2 * NCH
PCH = np.concatenate([np.full(NS, P_FAULT['sat']), np.full(NU, P_FAULT['uwb']), np.full(NF, P_FAULT['ftm'])])
PRI = np.concatenate([[1.0], PCH, [P_FAULT['portal']], P_FAULT['portal'] * PCH])   # upper bounds of P(H_j | context)
P_NM = float(1 - np.prod(1 - PCH) - sum(PCH[i] * np.prod(np.delete(1 - PCH, i)) for i in range(NCH)))   # two or more channel faults
TAU = float(np.log(1 / 1e-3))                         # cost gap below which the second minimum is kept
_q = np.minimum(P_IR / NH / PRI / 4, 0.25)            # budget per tail: two axes, two signs, NH hypotheses
KAP_G = torch.tensor(stats.norm.isf(_q), dtype=T)     # Gaussian quantile (baselines that assume normal errors)
KAP = torch.tensor(np.sqrt(-2 * np.log(_q)), dtype=T)  # Chernoff factor of the MGF overbound (static, meas, trace)


def radius(o, kap, floor=0.):
    if 'sv' in o: s = o['sv'][:, :, :o['m'].shape[2]].clamp(min=floor ** .5)
    else: s = torch.sqrt(torch.diagonal(torch.einsum('bkhij,bkhjl,bkhml->bkhim', o['R'], o['C'], o['R']), dim1=-2, dim2=-1).clamp(min=floor))
    return (o['m'] + kap[:o['m'].shape[2], None] * (s + o['ms'])).norm(dim=-1)


def shape_radius(o, shape):
    """Radius per hypothesis for a certified shape: 'L' learned bound ||m + kappa (s + ms)||, or ('G', w):
    the estimator's own spread kappa_G sigma (from its covariance) plus w times the learned bias bound ||m||."""
    if shape == 'L': return radius(o, KAP)
    H = o['m'].shape[2]
    sg = torch.sqrt(torch.diagonal(torch.einsum('bkhij,bkhjl,bkhml->bkhim', o['R'], o['C'], o['R']), dim1=-2, dim2=-1).clamp(min=1e-12))
    return (KAP_G[:H, None] * sg).norm(dim=-1) + shape[1] * o['m'].norm(dim=-1)


def hpl_h(o, kap, g, a=None):
    """Terms of (19) per hypothesis, plus a last term for the second minimum when its cost is within TAU."""
    a = radius(o, kap) if a is None else a
    t = (o['ph'][:, :, :1] - o['ph']).norm(dim=-1) + g[:, :, None] * a
    amb = torch.where(o['dcost'] < TAU, (o['ph'][:, :, 0] - o['alt']).norm(dim=-1) + g * a[..., 0], torch.zeros_like(g))
    return torch.cat([t, amb[..., None]], -1)


def hpl(o, kap, g):
    return hpl_h(o, kap, g).max(-1).values


def score(o, kap, e, a=None):
    """Smallest gamma >= 0 with HPL(gamma) >= e (ratio per hypothesis, then the minimum)."""
    a = radius(o, kap, 1e-12) if a is None else a.clamp(min=1e-9)
    g = ((e[:, :, None] - (o['ph'][:, :, :1] - o['ph']).norm(dim=-1)) / a).clamp(min=0)
    ga = ((e - (o['ph'][:, :, 0] - o['alt']).norm(dim=-1)) / a[..., 0]).clamp(min=0)
    ga = torch.where(o['dcost'] < TAU, ga, torch.full_like(ga, 1e9))
    return torch.minimum(g.min(-1).values, ga)


def order_index(n, eps, delta):
    """Smallest rank r (1 based) with P(Bin(n,1-eps) >= r) <= delta; None if n is too small."""
    r = int(stats.binom.isf(delta, n, 1 - eps)) + 1
    while r > 1 and stats.binom.sf(r - 2, n, 1 - eps) <= delta: r -= 1
    return r if r <= n else None
