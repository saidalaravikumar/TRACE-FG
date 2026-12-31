"""Bound of an estimate whose weights come from one model (E, accuracy) by the moment heads of another (B, integrity).

The position error of the linearised smoother is a linear map of the raw error sources. Sources (NR = 24, the
same order as the factor rows): 18 radio channels (AR(1) in the bounding model), PDR east, north, up and the
clock bias and drift noise (white), and the barometer (AR(1)). G[b,h,t,s,i] is the gain of source s at epoch t on
the rotated position error along axis i. Given G, the bounding model gives
    raw_s,t = dm_s,t + delta_s + sigma_s,t zeta_s,t,   zeta_t = rho zeta_t-1 + sqrt(1-rho^2) xi_t,
with zeta stationary at the first epoch t_s the source is seen. The error is then sum_t u_t xi_t plus a known
offset, with u_t = q U_t (t > t_s), u_ts = U_ts, U_t = c_t + rho U_t+1, c_t = G_t sigma_t. Bias bound
sum |u| b (b times sqrt((1+rho)/(1-rho)) at t_s; during gaps the largest b seen so far), plus |sum G dm| and
sum_s abar_s |sum_t G_s,t| for the anchor survey error. Variance proxy sum u^2. This is exact through gaps and
re-entries, so no re-entry correction is needed."""
import torch
from simulate import NS, NU, NF, NCH, T
NR = NCH + 6
PDR0, CLK0, BARO = NCH, NCH + 3, NCH + 5


def raw_coefs(P, t, av_t, av_p):
    """Coefficients of each window row on the raw source error at epochs t and t-1. [B,W,NR] each.
    Row values are f = a_cur * raw_t + a_prev * raw_t-1 (radio raw error minus the estimator's mean m)."""
    rho = P['rc']; q = torch.sqrt(1 - rho ** 2); link = av_t & av_p
    s_t, s_p = P['s'][:, t], P['s'][:, t - 1]
    ac = torch.where(link, 1 / (q * s_t), 1 / s_t) * av_t
    ap = torch.where(link, -rho / (q * s_p), torch.zeros_like(s_p)) * av_t
    B, W = ac.shape[:2]; o = torch.ones(B, W, dtype=T)
    sp = P['sp'][:, t]; qb = torch.sqrt(1 - P['rb'] ** 2)
    c6 = torch.stack([1 / sp, 1 / sp, o / P['sv'], o / P['sc'], o / P['sd'], o / (P['sb'] * qb)], -1)
    p6 = torch.stack([0 * o, 0 * o, 0 * o, 0 * o, 0 * o, -P['rb'] * o / (P['sb'] * qb)], -1)
    return torch.cat([ac, c6], -1), torch.cat([ap, p6], -1)


def source_model(D, PB):
    """Scale [B,K,NR], rho [NR], bias b with gap rule [B,K,NR], first epoch mask [B,K,NR], survey bound [NR]."""
    B, K = D['av'].shape[:2]; o = torch.ones(B, K, dtype=T)
    s = torch.cat([PB['s'], torch.stack([PB['sp'], PB['sp'], PB['sv'] * o, PB['sc'] * o, PB['sd'] * o, PB['sb'] * o], -1)], -1)
    rho = torch.cat([PB['rc'], torch.zeros(5, dtype=T), PB['rb'].reshape(1)])
    av = torch.cat([D['av'], torch.ones(B, K, 6, dtype=torch.bool)], -1)
    b = torch.cat([PB['b'], torch.stack([PB['bp'] * o, PB['bp'] * o, PB['bp'] * o, 0 * o, 0 * o, PB['bb'] * o], -1)], -1)
    b = torch.where(av, b, torch.cummax(torch.where(av, b, torch.zeros_like(b)), 1).values)   # gap epochs: largest bound seen
    seen = torch.cumsum(av.to(torch.int32), 1)
    first = av & (seen == 1); alive = seen >= 1
    ea = torch.cat([PB['ea'], torch.zeros(6, dtype=T)])
    return s, rho, b, first, alive, ea


def bound(G, D, PB, PE, k, SM=None):
    """G [B,H,k+1,NR,2] gains up to epoch k. Returns bias bound mb [B,H,2] and variance proxy V [B,H,2]."""
    s, rho, b, first, alive, ea = SM if SM is not None else source_model(D, PB)
    s, b, first, alive = s[:, :k + 1], b[:, :k + 1], first[:, :k + 1], alive[:, :k + 1]
    c = G * s[:, None, :, :, None]
    U = torch.zeros_like(c); acc = torch.zeros_like(c[:, :, 0])
    for t in range(k, -1, -1):
        acc = c[:, :, t] + rho[None, None, :, None] * acc; U[:, :, t] = acc
    q = torch.sqrt(1 - rho ** 2); f = torch.sqrt((1 + rho) / (1 - rho))
    fac_u = torch.where(first, torch.ones_like(s), q.expand_as(s)) * alive          # u = U at t_s, q U after
    fac_b = torch.where(first, f.expand_as(s), torch.ones_like(s))
    u = U * fac_u[:, None, :, :, None]
    mb = (u.abs() * (b * fac_b)[:, None, :, :, None]).sum((2, 3))
    V = (u ** 2).sum((2, 3))
    dm = torch.cat([PB['m'] - PE['m'], torch.zeros(*PB['m'].shape[:2], 6, dtype=T)], -1)[:, :k + 1]
    mb = mb + (G * dm[:, None, :, :, None]).sum((2, 3)).abs() + (G.sum(2).abs() * ea[None, None, :, None]).sum(2)
    return mb, V
