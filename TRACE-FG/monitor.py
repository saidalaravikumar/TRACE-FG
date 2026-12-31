"""Cross modal e-detector: GNSS against terrestrial + inertial, on disjoint blocks of epochs."""
import math, torch
from simulate import NS, NU, NF, NCH, K, T
from smoother import epoch_rows, entry_info, NX, NR
BL = 10                                             # epochs per block
LG = torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=T)    # lambda grid of the mixture e-value


def block_evalues(D, P, Xlin):
    """Xlin [B,K,5]: linearisation points. Returns e-values [B, nblocks] and block end epochs."""
    B = Xlin.shape[0]; av = D['av']; aux = entry_info(av, P); ends = list(range(BL, K, BL)); E = torch.ones(B, len(ends), dtype=T); En = E.clone()
    Mg = torch.zeros(NR, dtype=T); Mg[:NS] = 1; Mg[NCH + 3:] = 1           # GNSS, clock, barometer
    Mt = torch.zeros(NR, dtype=T); Mt[NS:NCH + 3] = 1; Mt[NCH + 5] = 1     # ranges, PDR, barometer
    for n, k in enumerate(ends):
        t0 = k - BL; tt = torch.arange(t0 + 1, k + 1); N = (BL + 1) * NX
        Jp, Jc, r, bb, bs = epoch_rows(D, P, Xlin[:, tt], Xlin[:, tt - 1], tt, av[:, tt], av[:, tt - 1], aux)
        keep = (bs == 0).to(T)                                                  # re-entering rows are left out
        Jp, Jc, r, bb = Jp * keep[..., None], Jc * keep[..., None], r * keep, bb * keep
        J = torch.zeros(B, BL, NR, N, dtype=T)
        for w in range(BL): J[:, w, :, w * NX:(w + 1) * NX] = Jp[:, w]; J[:, w, :, (w + 1) * NX:(w + 2) * NX] = Jc[:, w]
        J = J.reshape(B, BL * NR, N); r_ = r.reshape(B, -1); b_ = bb.reshape(B, -1)
        W = []
        for M in (Mg, Mt):
            m = M.repeat(BL); H = torch.einsum('bri,r,brj->bij', J, m, J) + 1e-6 * torch.eye(N, dtype=T)
            W.append((m, torch.linalg.cholesky(H)))
        best = None
        for kind in ('disp', 'pos'):
            c = torch.zeros(N, 2, dtype=T); c[-NX, 0] = 1; c[-NX + 1, 1] = 1
            if kind == 'disp': c[0, 0] = -1; c[1, 1] = -1
            s = 0; bad = torch.zeros(B, dtype=torch.bool); side = []
            for sg, (m, Ch) in zip((1., -1.), W):
                lam = torch.cholesky_solve(c.expand(B, N, 2), Ch)
                # a position that one side cannot observe would leave the true state in the difference
                bad |= (1e-6 * lam).abs().amax((1, 2)) > 1e-2
                si = torch.einsum('bri,bij,r->brj', J, lam, m); side.append(si)
                s = s - sg * si                                                # error sensitivities of the difference
            # naive monitor: the two solutions treated as independent (shared rows counted twice, no cancellation)
            sdn = ((side[0] ** 2).sum(1) + (side[1] ** 2).sum(1)).sqrt()
            mbn = torch.einsum('brj,br->bj', side[0].abs() + side[1].abs(), b_)
            d = torch.einsum('brj,br->bj', s, r_)                              # both solutions start at the same point
            sd = (s ** 2).sum(1).sqrt(); mb = torch.einsum('brj,br->bj', s.abs(), b_)
            sd = torch.where(bad[:, None], torch.full_like(sd, 1e6), sd); sdn = torch.where(bad[:, None], torch.full_like(sdn, 1e6), sdn)
            if best is None: best = (d, sd, mb, sdn, mbn)
            else:
                i = (sd.sum(-1) + mb.sum(-1) < best[1].sum(-1) + best[2].sum(-1))[:, None]
                best = tuple(torch.where(i, a, b) for a, b in zip((d, sd, mb, sdn, mbn), best))
        d, sd, mb, sdn, mbn = best
        an = torch.stack([LG * (g * d[..., None] - mbn[..., None]) / sdn[..., None] - 0.5 * LG ** 2 for g in (1., -1.)], -1)
        en = torch.exp(an).mean(dim=(1, 2, 3))
        a = torch.stack([LG * (g * d[..., None] - mb[..., None]) / sd[..., None] - 0.5 * LG ** 2 for g in (1., -1.)], -1)
        e = torch.exp(a).mean(dim=(1, 2, 3))
        ok = (av[:, tt, :NS].sum(-1) >= 5).all(-1)                             # context determined: GNSS usable
        E[:, n] = torch.where(ok, e, torch.ones_like(e)); En[:, n] = torch.where(ok, en, torch.ones_like(en))
    return E, torch.tensor(ends), En


def detector(E, used=None):
    """Shiryaev Roberts e-detector R_t = (R_{t-1}+1) e_t on the blocks that were tested."""
    R = torch.zeros(E.shape[0], dtype=T); out = []
    for n in range(E.shape[1]):
        t = E[:, n] != 1.0
        R = torch.where(t, (R + 1) * E[:, n], R); out.append(R)
    return torch.stack(out, 1)
