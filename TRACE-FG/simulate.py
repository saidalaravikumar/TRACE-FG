"""Indoor/outdoor crossing simulator for TRACE-FG (all quantities in metres, seconds).

The generator is deliberately NOT the model assumed by the estimator: channel errors
come from a hidden LOS/NLOS state with truncated exponential excess delay, correlated
in time, plus rare channel faults and coherent facade reflections at the portal.
"""
import math, torch
T = torch.float64
import os
for _d in ('results', 'tables', 'figure_data'): os.makedirs(_d, exist_ok=True)   # output folders, relative to this folder
NS, NU, NF = (int(os.environ.get(k, d)) for k, d in (('TFG_NS', 9), ('TFG_NU', 5), ('TFG_NF', 4)))   # satellites, UWB anchors, FTM responders
K = 80                        # epochs per crossing at 1 Hz
NCH = NS + NU + NF
UWB = torch.tensor([[2., 4, 3], [6, -4, 3], [16, 4, 3], [24, -5, 3], [20, 18, 3]], dtype=T)
FTM = torch.tensor([[4., -6, 2.5], [14, -5, 2.5], [26, 6, 2.5], [18, 24, 2.5]], dtype=T)


def _more(A, n, z, seed):
    """Runtime scaling only (environment variables TFG_NU, TFG_NF): extra anchors spread over the building."""
    if n <= len(A): return A[:n]
    g = torch.Generator().manual_seed(seed); x = 2 + 24 * torch.rand(n - len(A), generator=g, dtype=T); y = -6 + 30 * torch.rand(n - len(A), generator=g, dtype=T)
    return torch.cat([A, torch.stack([x, y, torch.full_like(x, z)], -1)])


UWB, FTM = _more(UWB, NU, 3., 1), _more(FTM, NF, 2.5, 2)
ANCH = torch.cat([UWB, FTM])
P_FAULT = dict(sat=1e-4, uwb=5e-4, ftm=1e-3, portal=5e-2)   # per channel and crossing; portal per crossing
SURVEY = (0.05, 0.10)                 # largest anchor survey error (m): UWB, FTM


def ar1(shape, rho, g):
    """Unit variance Gaussian AR(1) along the last axis."""
    w = torch.randn(shape, generator=g, dtype=T)
    out = torch.empty_like(w); out[..., 0] = w[..., 0]; s = math.sqrt(1 - rho ** 2)
    for k in range(1, shape[-1]):
        out[..., k] = rho * out[..., k - 1] + s * w[..., k]
    return out


Phi = torch.special.ndtr


def dnoise(shape, rho, g, mode=None):
    """Direct path noise: AR(1) by default; 'rw' adds a random walk (unit step 0.15); 'nonstat' changes the
    correlation from 0.3 to 0.98 halfway through the crossing."""
    if mode == 'nonstat':
        a, b = ar1(shape, 0.3, g), ar1(shape, 0.98, g); h = shape[-1] // 2
        return torch.cat([a[..., :h], b[..., h:]], -1)
    out = ar1(shape, rho, g)
    if mode == 'rw': out = out + 0.15 * torch.cumsum(torch.randn(shape, generator=g, dtype=T), -1)
    return out


def texp(u, mean, cut=3.0):
    """Truncated exponential quantile (excess delay), truncated at cut*mean."""
    return -mean * torch.log1p(-u * (1 - math.exp(-cut)))


def simulate(B, seed, spoof_rate=0.0, portal_scale=1.0, nlos_scale=1.0, faults=True,
             ftm_shift=0.0, uwb=True, pdr='slow', force=(), gap_rate=0.0, gap_len=0, drop_sat=0, speed=1.0,
             noise_scale=1.0, anchor_keep=1.0, facade_scale=1.0, err_rho=None, err_mode=None, fault_scale=1.0):
    """Version 7 stress options (defaults reproduce version 6):
    gap_rate, gap_len: bursts of gap_len missing epochs starting with probability gap_rate per epoch and indoor channel;
    drop_sat: satellites lost early (from 10 m before the door); speed: walking speed factor;
    noise_scale: direct path noise of all ranges; anchor_keep: probability that each anchor or responder exists;
    facade_scale: masking height and attenuation behind the door; err_rho: one AR(1) coefficient for every error process
    (direct noise and excess delay) in place of 0.85/0.6/0.95; err_mode: 'rw' adds a random walk, 'nonstat' switches the
    correlation of the direct noise from 0.3 to 0.98 halfway; fault_scale: multiplies every fault rate."""
    rq = lambda r0: r0 if err_rho is None else err_rho
    """pdr: white | corr | const | slow (default) | walk, heading error model of PDR.
    force: fault kinds injected in every crossing, e.g. ('ftm', 'uwb') or ('portal', 'ftm')."""
    g = torch.Generator().manual_seed(seed)
    R = lambda *s: torch.rand(*s, generator=g, dtype=T)
    N = lambda *s: torch.randn(*s, generator=g, dtype=T)
    # ---- trajectory: street -> door at the origin -> corridor with a turn -----------
    v = speed * (1.2 + 0.12 * N(B, 1) + 0.10 * ar1((B, K), 0.9, g))
    s = torch.cumsum(v, 1) - 36 * speed + 3 * N(B, 1)                 # arclength, door at 0
    ang = (R(B, 1) - 0.5) * 1.0                               # street approach angle
    turn = 16 + 8 * R(B, 1)
    x = torch.where(s < 0, s * torch.cos(ang), torch.minimum(s, turn))
    y = torch.where(s < 0, s * torch.sin(ang), torch.clamp(s - turn, min=0.0))
    y = y + 0.35 * ar1((B, K), 0.95, g)
    rev = R(B) < 0.5                                          # half are egress
    x = torch.where(rev[:, None], x.flip(1), x); y = torch.where(rev[:, None], y.flip(1), y)
    h = 1.2 + 0.05 * ar1((B, K), 0.9, g)
    p = torch.stack([x, y, h], -1)
    # ---- observable zone context -----------------------------------------------------
    nz = 1.0 * ar1((B, K), 0.8, g)
    xo = x + nz
    z_out, z_in = torch.sigmoid((-6 - xo) / 1.2), torch.sigmoid((xo - 8) / 1.2)
    zp = torch.stack([z_out, (1 - z_out - z_in).clamp(min=0), z_in], -1)
    zone = zp.argmax(-1)
    # ---- GNSS ------------------------------------------------------------------------
    az = 2 * math.pi * (torch.arange(NS, dtype=T) / NS + R(B, 1)) + 0.5 * N(B, NS)
    el = torch.deg2rad(15 + 65 * R(B, NS))
    u = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)
    dist = (-x).clamp(min=0.5)[:, :, None]                     # distance to the facade
    c_az = torch.cos(az)[:, None]
    mask = torch.where(c_az > 0.05, torch.atan(18.0 * facade_scale * c_az / dist), torch.tensor(0., dtype=T))
    pn = 0.05 + 0.30 * torch.exp(-torch.rad2deg(el) / 25)[:, None].expand(B, K, NS)
    depth = (x + 1.5).clamp(min=0)[:, :, None]                 # canopy starts 1.5 m outside
    pn = torch.where(el[:, None] < mask, torch.tensor(0.93, dtype=T), pn)
    pn = torch.where(depth > 0, torch.maximum(pn, (0.55 + 0.08 * depth).clamp(max=.97)), pn)
    pn = (pn * nlos_scale).clamp(max=0.98)
    gl = ar1((B, NS, K), 0.94, g).transpose(1, 2)
    nlos = Phi(gl) < pn
    cn0 = 36 + 9 * torch.sin(el)[:, None] - nlos * (6 + 2.0 * ar1((B, NS, K), 0.9, g).transpose(1, 2)) \
        - 2.2 * facade_scale * depth + 1.5 * ar1((B, NS, K), 0.7, g).transpose(1, 2)
    av_s = (cn0 > 21) & (depth < 9)
    if drop_sat > 0:
        lost = torch.rand(B, NS, generator=g).argsort(1) < drop_sat
        av_s = av_s & ~(lost[:, None] & (x > -10)[:, :, None])
    sig = noise_scale * torch.sqrt(0.6 ** 2 + 1.0 * 10 ** (-(cn0 - 36) / 10))
    mean_ex = torch.where(depth > 0, 7.0 * portal_scale, 9.0)
    ex = nlos * texp(Phi(ar1((B, NS, K), rq(0.95), g).transpose(1, 2)), 1.0) * mean_ex
    eg = sig * dnoise((B, NS, K), rq(0.85), g, err_mode).transpose(1, 2) + ex
    mpi = 0.8 * nlos * (0.5 + R(B, K, NS)) + 0.25 * N(B, K, NS)   # multipath indicator: hidden state plus noise
    # ---- terrestrial ranges ------------------------------------------------------------
    ang_a = 2 * math.pi * R(B, NU + NF); rad = torch.sqrt(R(B, NU + NF)) * torch.tensor([SURVEY[0]] * NU + [SURVEY[1]] * NF, dtype=T)
    da = torch.stack([rad * torch.cos(ang_a), rad * torch.sin(ang_a), 0 * rad], -1)   # survey error, horizontal
    d = torch.linalg.norm(p[:, :, None] - (ANCH + da[:, None]), dim=-1)
    inside_wall = (x < 0)[:, :, None]
    far = torch.cat([torch.full((NU,), 22.), torch.full((NF,), 30.)]).to(T)
    pr = (0.10 + 0.012 * d + 0.45 * inside_wall).clamp(max=.95) * nlos_scale
    nl_r = Phi(ar1((B, NU + NF, K), 0.94, g).transpose(1, 2)) < pr
    av_r = (d < far * torch.where(inside_wall, 0.62, 1.0)) & (R(B, K, NU + NF) > 0.04)
    if not uwb: av_r = av_r & (torch.arange(NU + NF) >= NU)     # building without UWB anchors
    if anchor_keep < 1: av_r = av_r & (torch.rand(B, 1, NU + NF, generator=g) < anchor_keep)
    if gap_rate > 0 and gap_len > 0:
        st = (torch.rand(B, K, NU + NF, generator=g) < gap_rate).to(T)
        blk = torch.nn.functional.max_pool1d(torch.nn.functional.pad(st.transpose(1, 2), (gap_len - 1, 0)), gap_len, 1).transpose(1, 2) > 0
        av_r = av_r & ~blk
    isU = torch.cat([torch.ones(NU), torch.zeros(NF)]).bool()
    s0 = noise_scale * torch.where(isU, 0.10, 0.75) * (1 + d / 40)
    mr = torch.where(isU, 0.55, 2.2)
    exr = nl_r * texp(Phi(ar1((B, NU + NF, K), rq(0.95), g).transpose(1, 2)), 1.0) * mr
    er = s0 * dnoise((B, NU + NF, K), rq(0.6), g, err_mode).transpose(1, 2) + exr
    er = er + ftm_shift * (~isU)
    fpr = 0.8 * nl_r * (0.5 + R(B, K, NU + NF)) + 0.25 * N(B, K, NU + NF)
    # ---- rare faults -------------------------------------------------------------------
    if faults:
        fsc = lambda q: min(0.5, q * fault_scale)
        fs = R(B, NS) < fsc(P_FAULT['sat'])
        pf = torch.cat([torch.full((NU,), fsc(P_FAULT['uwb'])), torch.full((NF,), fsc(P_FAULT['ftm']))])
        fr = R(B, NU + NF) < pf
        fp = R(B) < fsc(P_FAULT['portal'])                          # coherent facade reflection
        for kind in force:                                     # forced faults: one random channel of the kind
            if kind == 'portal': fp = torch.ones_like(fp); continue
            if kind == 'sat': i = torch.randint(0, NS, (B,), generator=g); fs[torch.arange(B), i] = True; continue
            a0, n0 = (0, NU) if kind == 'uwb' else (NU, NF)
            i = a0 + torch.randint(0, n0, (B,), generator=g); fr[torch.arange(B), i] = True
        eg = eg + (fs * (8 + 22 * R(B, NS)))[:, None]
        er = er + (fr * torch.where(isU, 1 + 2 * R(B, NU + NF), 4 + 6 * R(B, NU + NF)))[:, None]
        a2 = 2 * math.pi * R(B); mag = portal_scale * (4 + 8 * R(B))
        sh = torch.stack([torch.cos(a2), torch.sin(a2), 0 * a2], -1) * mag[:, None]
        eg = eg + (fp[:, None, None] & (torch.abs(x - 1) < 7)[:, :, None]) * torch.einsum('bsi,bi->bs', -u, sh)[:, None]
    t_sp = torch.full((B,), K)
    if spoof_rate > 0:                                         # coherent pull off (GNSS only)
        t_sp = torch.where(rev, (x < -8).to(T).argmax(1) + 3, torch.randint(8, 16, (B,), generator=g))
        a2 = 2 * math.pi * R(B)
        ramp = spoof_rate * (torch.arange(K, dtype=T)[None] - t_sp[:, None]).clamp(min=0)
        sh = torch.stack([torch.cos(a2), torch.sin(a2), 0 * a2], -1)
        eg = eg + torch.einsum('bsi,bi->bs', -u, sh)[:, None] * ramp[:, :, None]
        cn0 = cn0 + 1.0 * (ramp[:, :, None] > 0)
    # ---- clock, PDR, barometer -----------------------------------------------------------
    dr = torch.cumsum(0.05 * N(B, K), 1) + 0.5 * N(B, 1)
    wb = 0.05 * N(B, K); b = 5 * N(B, 1) + torch.cumsum(dr + wb, 1)
    dp = torch.zeros(B, K, 3, dtype=T); dp[:, 1:] = p[:, 1:] - p[:, :-1]
    gait = (ar1((B, K), 0.9, g) > 1.3).to(T)                   # irregular gait indicator
    hb = math.radians(2.0) * N(B, 1) + math.radians(1.5) * ar1((B, K), 0.98, g)
    if pdr in ('white', 'corr'): hb = 0 * hb
    if pdr == 'const': hb = math.radians(2.0) * N(B, 1).expand(B, K)
    if pdr == 'walk': hb = math.radians(2.0) * N(B, 1) + math.radians(0.35) * torch.cumsum(N(B, K), 1)
    c, sn = torch.cos(hb), torch.sin(hb)
    sc = 1 + 0.02 * N(B, 1)
    dm = torch.stack([sc * (c * dp[..., 0] - sn * dp[..., 1]), sc * (sn * dp[..., 0] + c * dp[..., 1]), dp[..., 2]], -1)
    wn = N(B, K, 2) if pdr != 'corr' else torch.stack([ar1((B, K), 0.8, g), ar1((B, K), 0.8, g)], -1)
    dm[..., :2] += (0.06 + 0.12 * gait)[..., None] * wn; dm[..., 2] += 0.03 * N(B, K)
    baro = h + 0.4 * ar1((B, K), 0.9, g)
    pr_s = -torch.einsum('bsi,bki->bks', u, p) + b[..., None] + eg
    rr = d + er
    o = torch.ones(B, K, NS, dtype=T); o2 = torch.ones(B, K, NU + NF, dtype=T)
    fg = torch.stack([(cn0 - 36) / 8, torch.sin(el)[:, None] * o, mpi, (cn0 - 36 - 9 * torch.sin(el)[:, None]) / 8,
                      zp[:, :, None, 0] * o, zp[:, :, None, 1] * o], -1)
    rx = -1.0 - d / 25 - 0.35 * nl_r + 0.15 * N(B, K, NU + NF)
    frn = torch.stack([rx, fpr, fpr * rx, zp[:, :, None, 0] * o2, zp[:, :, None, 1] * o2], -1)   # no measured range
    x0 = p[:, 0] + 4 * N(B, 3) * torch.tensor([1, 1, .25], dtype=T)
    return dict(p=p, b=b, dr=dr, u=u, av=torch.cat([av_s, av_r], -1), yg=pr_s, yr=rr, dm=dm, baro=baro, gait=gait,
                fg=fg, fr=frn, zone=zone, zp=zp, x0=x0, b0=b[:, 0] + 20 * N(B), eg=eg, er=er, rev=rev, t_sp=t_sp,
                nlos=torch.cat([nlos, nl_r], -1), x=x, fault=torch.cat([fs, fr], -1) if faults else None,
                portal=fp if faults else None)


if __name__ == '__main__':
    D = simulate(2000, 1)
    for z in range(3):
        m = D['zone'] == z
        av = D['av'][m].double()
        print(z, m.double().mean().item(), 'sat', av[:, :NS].sum(1).mean().item(), 'uwb', av[:, NS:NS+NU].sum(1).mean().item(),
              'ftm', av[:, NS+NU:].sum(1).mean().item(), 'nlos sat', D['nlos'][m][:, :NS][D['av'][m][:, :NS]].double().mean().item(),
              'nlos r', D['nlos'][m][:, NS:][D['av'][m][:, NS:]].double().mean().item())
