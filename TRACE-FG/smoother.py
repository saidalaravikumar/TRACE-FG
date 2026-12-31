"""Batched fixed lag factor graph smoother with exact error sensitivities.

State per epoch x = (p_E, p_N, p_U, clock bias tau (m), clock drift (m/s)). Every factor row is whitened so
that its error is one innovation with unit variance proxy and bias bound b.
Hypothesis bank (NH = 2 + 2 NCH): 0 full graph; 1..NCH one channel removed; NCH+1 portal (satellite rows in the
transition and indoor context removed); NCH+2.. portal and one channel removed.
All hypotheses share the linearisation points of the full graph.
Re-entry of a channel after a gap of g epochs: the first factor is treated as entering, and its correlation
rho^(g+1) with the stored innovations of the same channel enters the bound through a second accumulator (bs).
"""
import math, time, torch
from simulate import NS, NU, NF, NCH, ANCH, T
NX, L = 5, 6
NR = NCH + 6                       # channel rows, PDR(3), clock(2), baro(1)
NH = 2 + 2 * NCH
BASE = torch.tensor([0] * (1 + NCH) + [1] * (1 + NCH))            # 0 full rows, 1 portal rows
DROP = torch.tensor([-1] + list(range(NCH)) + [-1] + list(range(NCH)))


def hyp_mask():
    M = torch.ones(NH, NR, dtype=T)
    for h in range(NH):
        if DROP[h] >= 0: M[h, DROP[h]] = 0.
    return M


def entry_info(av, P):
    """For each epoch and channel: rho^(g+1) for a re-entry after a gap (0 for a first entry or a linked factor)
    and the bound on sum |c| b of the stored part. av [B,K,NCH]."""
    B, K, C = av.shape; rho = P['rc']
    idx = torch.arange(K)[None, :, None].expand(B, K, C)
    seen = torch.where(av, idx, torch.full_like(idx, -1))
    last = torch.cummax(seen, 1).values                             # last available epoch up to k
    lastp = torch.full_like(last, -1); lastp[:, 1:] = last[:, :-1]   # strictly before k
    reent = av & (lastp >= 0) & (lastp < idx - 1)
    gap = (idx - lastp).to(T)
    rp = torch.where(reent, rho ** gap, torch.zeros_like(gap))
    f = torch.sqrt((1 + rho) / (1 - rho))
    braw = torch.where(av, P['b'] * f + P['ea'] / P['s'], torch.zeros_like(P['b']))
    bm = torch.cummax(braw, 1).values; bmp = torch.zeros_like(bm); bmp[:, 1:] = bm[:, :-1]
    return dict(rp=rp, bm=2 * bmp)


def epoch_rows(D, P, X, Xp, t, av_t, av_p, aux):
    """Rows for epochs t (index tensor [W]); X, Xp [B,W,5] are the linearisation states at t and t-1.
    Returns Jp, Jc [B,W,NR,5], residuals r [B,W,NR], bias bounds bb [B,W,NR], re-entry coefficients bs [B,W,NR]."""
    B, W = X.shape[:2]
    def half(tt, X):
        d = X[:, :, None, :3] - ANCH; rg = torch.linalg.norm(d, dim=-1).clamp(min=0.3)
        hs = -torch.einsum('bsi,bwi->bws', D['u'], X[..., :3]) + X[..., 3:4]
        e = torch.cat([D['yg'][:, tt] - hs, D['yr'][:, tt] - rg], -1)
        Jh = torch.zeros(B, W, NCH, NX, dtype=T)
        Jh[:, :, :NS, :3] = -D['u'][:, None]; Jh[:, :, :NS, 3] = 1.
        Jh[:, :, NS:, :3] = d / rg[..., None]
        s = P['s'][:, tt]
        return (e - P['m'][:, tt]) / s, -Jh / s[..., None]
    c, Jc = half(t, X); cp, Jp = half(t - 1, Xp)
    link = av_t & av_p; rho = P['rc']; q = torch.sqrt(1 - rho ** 2)
    rch = torch.where(link, (c - rho * cp) / q, c) * av_t
    Jcc = torch.where(link[..., None], Jc / q[:, None], Jc) * av_t[..., None]
    Jpp = -Jp * (rho / q)[:, None] * link[..., None]
    s_t, s_p = P['s'][:, t], P['s'][:, t - 1]
    sv_l = P['ea'] * (1 / s_t - rho / s_p).abs() / q                  # survey error after whitening, linked row
    sv_e = P['ea'] / s_t                                               # entering row
    b_ent = P['b'][:, t] * torch.sqrt((1 + rho) / (1 - rho)) + sv_e
    rp = aux['rp'][:, t]
    bb = torch.where(link, P['b'][:, t] + sv_l, b_ent + rp * aux['bm'][:, t]) * av_t
    bs = torch.where(link, torch.zeros_like(rp), rp) * av_t
    # PDR, clock, barometer
    sp = P['sp'][:, t]; J6c = torch.zeros(B, W, 6, NX, dtype=T); J6p = torch.zeros(B, W, 6, NX, dtype=T)
    s3 = torch.stack([sp, sp, P['sv'] * torch.ones_like(sp)], -1)
    r3 = (D['dm'][:, t] - (X[..., :3] - Xp[..., :3])) / s3
    for i in range(3):
        J6c[:, :, i, i] = -1 / s3[..., i]; J6p[:, :, i, i] = 1 / s3[..., i]
    rb = -(X[..., 3] - Xp[..., 3] - X[..., 4]) / P['sc']
    J6c[:, :, 3, 3] = -1 / P['sc']; J6p[:, :, 3, 3] = 1 / P['sc']; J6c[:, :, 3, 4] = 1 / P['sc']
    rd = -(X[..., 4] - Xp[..., 4]) / P['sd']
    J6c[:, :, 4, 4] = -1 / P['sd']; J6p[:, :, 4, 4] = 1 / P['sd']
    qb = torch.sqrt(1 - P['rb'] ** 2)
    rh = ((D['baro'][:, t] - X[..., 2]) - P['rb'] * (D['baro'][:, t - 1] - Xp[..., 2])) / P['sb'] / qb
    J6c[:, :, 5, 2] = -1 / P['sb'] / qb; J6p[:, :, 5, 2] = P['rb'] / P['sb'] / qb
    r6 = torch.cat([r3, torch.stack([rb, rd, rh], -1)], -1)
    o = torch.ones_like(sp)
    b6 = torch.stack([P['bp'] * o, P['bp'] * o, P['bp'] * o, 0 * o, 0 * o, P['bb'] * o], -1)
    return (torch.cat([Jpp, J6p], 2), torch.cat([Jcc, J6c], 2), torch.cat([rch, r6], -1),
            torch.cat([bb, b6], -1), torch.cat([bs, 0 * b6], -1))


def stack_h(R, Q, M):
    """Rows per hypothesis: full rows R or portal rows Q, with the dropped channel masked. Returns tuple of [B,H,...]."""
    out = []
    for a, b in zip(R, Q):
        sel = torch.where(BASE[:M.shape[0]].view(1, -1, *([1] * (a.dim() - 1))).bool(), b[:, None], a[:, None])
        m = M.view(1, M.shape[0], 1, NR, *([1] * (a.dim() - 3)))
        out.append(sel * m)
    return out


def cost(Jp, Jc, r, X, Xl, Lam, eta):
    """Objective (6) at X for rows linearised at Xl (full graph). Used to compare two local minima."""
    z = torch.einsum('bwrj,bwj->bwr', Jp, X[:, :-1] - Xl[:, :-1]) + torch.einsum('bwrj,bwj->bwr', Jc, X[:, 1:] - Xl[:, 1:]) - r
    x0 = X[:, 0]
    return 0.5 * (z ** 2).sum((1, 2)) + 0.5 * torch.einsum('bi,bij,bj->b', x0, Lam, x0) - torch.einsum('bi,bi->b', eta, x0)


def run(D, P, hyps=True, iters=2, keep=None, nostore=False, Xlin=None, restart=True, PB=None, keepG=None, robust=None, H_use=None):
    """Forward pass. Returns position estimates, covariance, bias bound m and re-entry term ms per hypothesis.
    keep: epochs whose window problem is stored for implicit differentiation.
    nostore: ignore the stored bias of marginalised innovations (conventional fixed lag, ablation).
    Xlin [B,K,5]: linearise every factor at these states (the true path), giving the frozen linear graph.
    restart: second Gauss Newton start from the window mirrored across the line of the two nearest anchors.
    PB: bounding heads. If given, P only weights the estimate and the bound of that estimate is computed from the
    raw source gains with PB (rawbound.py); out['sv'] holds the square root of the exact variance proxy.
    keepG: epochs whose gain tensors G are returned (for training the bounding heads)."""
    B, K = D['yg'].shape[:2]
    H = (NH if H_use is None else H_use) if hyps else 1; M = hyp_mask()[:H]
    av = D['av']; flag = (D['zone'] > 0)
    avp = av.clone(); avp[..., :NS] &= ~flag[..., None]
    aux, auxp = entry_info(av, P), entry_info(avp, P)
    X = torch.zeros(B, K, NX, dtype=T)
    X[:, 0, :3] = D['x0']; X[:, 0, 3] = D['b0']
    Lam0 = torch.diag(torch.tensor([1 / 16., 1 / 16., 1., 1 / 900., 1.0], dtype=T))
    Lam = Lam0.expand(B, H, NX, NX).clone(); eta = torch.einsum('ij,bj->bi', Lam0, X[:, 0])[:, None].expand(B, H, NX).clone()
    A = torch.zeros(B, H, NX, 0, dtype=torch.float32); cb = torch.zeros(B, H, 0, dtype=torch.float32); cs = cb.clone()
    out = {k: torch.zeros(B, K, H, 2, dtype=T) for k in ('ph', 'm', 'ms')}
    out['C'] = torch.zeros(B, K, H, 2, 2, dtype=T); out['C'][:, 0] = 16 * torch.eye(2, dtype=T)
    out['R'] = torch.eye(2, dtype=T).expand(B, K, H, 2, 2).clone()
    out['ph'][:, 0] = X[:, 0, None, :2]
    out['alt'] = torch.zeros(B, K, 2, dtype=T); out['dcost'] = torch.full((B, K), 1e9, dtype=T); out['take'] = torch.zeros(B, K, dtype=torch.bool)
    store = {}
    if PB is not None:
        import rawbound as RB
        Araw = torch.zeros(B, H, NX, K, NR, dtype=T); SM = RB.source_model(D, PB); out['sv'] = torch.zeros(B, K, H, 2, dtype=T)
        Apri = torch.diag(torch.sqrt(torch.diagonal(Lam0))).expand(B, H, NX, NX).clone()   # prior error, whitened
        Gk = {}
    rows0 = lambda Xw, tt, a, ax: epoch_rows(D, P, Xw[:, 1:], Xw[:, :-1], tt, a[:, tt], a[:, tt - 1], ax)
    rows = rows0 if robust is None else (lambda Xw, tt, a, ax: reweight(rows0(Xw, tt, a, ax), robust))
    out['tk'] = torch.zeros(K, dtype=T); _tk = time.perf_counter()
    for k in range(1, K):
        out['tk'][k - 1] = time.perf_counter() - _tk; _tk = time.perf_counter()
        t0 = max(0, k - L + 1); W = k - t0; tt = torch.arange(t0 + 1, k + 1); n = W + 1
        X[:, k] = X[:, k - 1]; X[:, k, :3] += D['dm'][:, k]; X[:, k, 3] += X[:, k - 1, 4]
        def gn(Xs, it_n):
            Xs = Xs.clone()
            for it in range(it_n):
                Xl = Xs if Xlin is None else Xlin[:, t0:k + 1]
                Jp, Jc, r, bb, bs = rows(Xl, tt, av, aux)
                Hm, g = assemble(Jp[:, None], Jc[:, None], r[:, None], Xl, Lam[:, :1], eta[:, :1])
                Xs = torch.cholesky_solve(g[..., None], torch.linalg.cholesky(Hm))[:, 0, :, 0].reshape(B, n, NX)
            return Xs
        Xa = gn(X[:, t0:k + 1], iters if Xlin is None else 1)
        if restart and Xlin is None:
            nt = av[:, k, NS:].sum(-1); ns = av[:, k, :NS].sum(-1)
            dd = torch.linalg.norm(Xa[:, -1, None, :2] - ANCH[None, :, :2], dim=-1) + 1e6 * (~av[:, k, NS:])
            i2 = dd.topk(2, largest=False).indices; a1, a2 = ANCH[i2[:, 0], :2], ANCH[i2[:, 1], :2]
            nv = torch.stack([-(a2 - a1)[:, 1], (a2 - a1)[:, 0]], -1); nv = nv / nv.norm(dim=-1, keepdim=True)
            Xm = Xa.clone(); dist = torch.einsum('bwi,bi->bw', Xa[..., :2] - a1[:, None], nv)
            Xm[..., :2] = Xa[..., :2] - 2 * dist[..., None] * nv[:, None]
            Xb = gn(Xm, iters + 1)
            ca = cost(*rows(Xa, tt, av, aux)[:3], Xa, Xa, Lam[:, 0], eta[:, 0])
            cb_ = cost(*rows(Xb, tt, av, aux)[:3], Xb, Xb, Lam[:, 0], eta[:, 0])
            use = (nt >= 2) & (ns <= 3)
            take = use & (cb_ < ca)
            X[:, t0:k + 1] = torch.where(take[:, None, None], Xb, Xa)
            other = torch.where(take[:, None], Xa[:, -1, :2], Xb[:, -1, :2])
            out['take'][:, k] = take; out['alt'][:, k] = other; out['dcost'][:, k] = torch.where(use, (ca - cb_).abs(), torch.full_like(ca, 1e9))
        else:
            X[:, t0:k + 1] = Xa
        Xl = X[:, t0:k + 1] if Xlin is None else Xlin[:, t0:k + 1]
        Rf = rows(Xl, tt, av, aux)
        if H > 1:
            Rq = rows(Xl, tt, avp, auxp); Jp, Jc, r, bb, bs = stack_h(Rf, Rq, M)
        else:
            Jp, Jc, r, bb, bs = [a[:, None] for a in Rf]
        Hm, g = assemble(Jp, Jc, r, Xl, Lam, eta)
        E = torch.zeros(n * NX, 2, dtype=T); E[-NX, 0] = 1; E[-NX + 1, 1] = 1
        Ch = torch.linalg.cholesky(Hm); lam = torch.cholesky_solve(E.expand(B, H, -1, 2), Ch)
        out['ph'][:, k] = torch.einsum('bhni,bhn->bhi', lam, g)
        C = lam[:, :, -NX:-NX + 2, :]; C = 0.5 * (C + C.transpose(-1, -2)); out['C'][:, k] = C
        th = 0.5 * torch.atan2(2 * C[..., 0, 1], C[..., 0, 0] - C[..., 1, 1])
        Rm = torch.stack([torch.stack([th.cos(), th.sin()], -1), torch.stack([-th.sin(), th.cos()], -1)], -2)
        out['R'][:, k] = Rm
        la = torch.einsum('bhnj,bhij->bhni', lam, Rm).reshape(B, H, n, NX, 2)
        sw = torch.einsum('bhwrj,bhwji->bhwri', Jp, la[:, :, :-1]) + torch.einsum('bhwrj,bhwji->bhwri', Jc, la[:, :, 1:])
        mb = torch.einsum('bhwri,bhwr->bhi', sw.abs(), bb); ms = torch.einsum('bhwri,bhwr->bhi', sw.abs(), bs)
        if A.shape[-1] > 0 and not nostore:
            sa = torch.einsum('bhjc,bhji->bhci', A, la[:, :, 0].float()).abs()
            mb = mb + torch.einsum('bhci,bhc->bhi', sa, cb).double(); ms = ms + torch.einsum('bhci,bhc->bhi', sa, cs).double()
        if PB is not None:
            cf = [RB.raw_coefs(P, tt, av[:, tt], av[:, tt - 1]), RB.raw_coefs(P, tt, avp[:, tt], avp[:, tt - 1])]
            sel = BASE[:H].view(1, H, 1, 1).bool()
            ac = torch.where(sel, cf[1][0][:, None], cf[0][0][:, None]); ap = torch.where(sel, cf[1][1][:, None], cf[0][1][:, None])
            G = torch.einsum('bhjts,bhji->bhtsi', Araw[:, :, :, :k + 1], la[:, :, 0])
            if nostore: Gw = torch.zeros_like(G)
            for G_ in ((G, Gw) if nostore else (G,)):
                G_.index_add_(2, tt, -sw * ac[..., None]); G_.index_add_(2, tt - 1, -sw * ap[..., None])
            mb, V = RB.bound(G, D, PB, P, k, SM); ms = torch.zeros_like(mb)
            if nostore: mb = RB.bound(Gw, D, PB, P, k, SM)[0]          # ablation: bias of the marginalised part ignored
            Vp = (torch.einsum('bhjc,bhji->bhci', Apri, la[:, :, 0]) ** 2).sum(2); V = V + Vp
            out['sv'][:, k] = torch.sqrt(V.clamp(min=1e-12))
            if keepG is not None and k in keepG: Gk[k] = (G, Vp, out['ph'][:, k, 0], Rm[:, 0])
        out['m'][:, k] = mb; out['ms'][:, k] = ms
        if keep is not None and k in keep:
            store[k] = (t0, X[:, t0:k + 1].clone(), Lam[:, :1].clone(), eta[:, :1].clone(),
                        None if A.shape[-1] == 0 else (A[:, :1].clone(), cb[:, :1].clone(), cs[:, :1].clone()))
        if n == L:                                                  # marginalise the oldest state
            jp, jc, r0, b0, s0 = Jp[:, :, 0], Jc[:, :, 0], r[:, :, 0], bb[:, :, 0], bs[:, :, 0]
            z = torch.einsum('bhrj,bj->bhr', jp, Xl[:, 0]) + torch.einsum('bhrj,bj->bhr', jc, Xl[:, 1]) - r0
            Hpp = Lam + jp.transpose(-1, -2) @ jp; Hcp = jc.transpose(-1, -2) @ jp
            G = torch.linalg.solve(Hpp, Hcp.transpose(-1, -2)).transpose(-1, -2)
            gp = eta + torch.einsum('bhrj,bhr->bhj', jp, z)
            Lam = jc.transpose(-1, -2) @ jc - G @ Hcp.transpose(-1, -2); Lam = 0.5 * (Lam + Lam.transpose(-1, -2))
            eta = torch.einsum('bhrj,bhr->bhj', jc, z) - torch.einsum('bhij,bhj->bhi', G, gp)
            new = (jc.transpose(-1, -2) - G @ jp.transpose(-1, -2)).float()
            keepc = (b0.abs().sum((0, 1)) + s0.abs().sum((0, 1))) > 0          # rows that can carry a bound
            if PB is not None:
                ac0, ap0 = (torch.where(BASE[:H].view(1, H, 1).bool(), c_[1][:, None, 0], c_[0][:, None, 0]) for c_ in zip(*cf))
                Araw = -torch.einsum('bhij,bhjtr->bhitr', G, Araw); Apri = -(G @ Apri)
                Araw[:, :, :, t0 + 1] -= new * ac0[:, :, None]; Araw[:, :, :, t0] -= new * ap0[:, :, None]
            A = torch.cat([-(G.float() @ A), new[..., keepc]], -1)
            cb = torch.cat([cb, b0[..., keepc].float()], -1); cs = torch.cat([cs, s0[..., keepc].float()], -1)
    out['tk'][K - 1] = time.perf_counter() - _tk; out['tk'] = out['tk'].roll(-1)
    out['store'] = store; out['X'] = X
    if PB is not None and keepG is not None: out['G'] = Gk
    return out


def reweight(Rt, kind):
    """Robust factor graph baseline: iteratively reweighted rows of the range channels, weights from the whitened
    residual at the current linearisation point (Huber, k = 1.345, or Cauchy, c = 2.385)."""
    Jp, Jc, r, bb, bs = Rt; a = r[..., :NCH].abs()
    w = (1.345 / a.clamp(min=1e-9)).clamp(max=1.) if kind == 'huber' else 1 / (1 + (a / 2.385) ** 2)
    q = torch.cat([w.sqrt(), torch.ones_like(r[..., NCH:])], -1)
    return Jp * q[..., None], Jc * q[..., None], r * q, bb, bs


def assemble(Jp, Jc, r, X, Lam, eta):
    """Normal equations of the window for every hypothesis. Rows [B,H,W,NR,5], X [B,n,5] linearisation states."""
    B, H, W = r.shape[:3]; n = W + 1
    z = torch.einsum('bhwrj,bwj->bhwr', Jp, X[:, :-1]) + torch.einsum('bhwrj,bwj->bhwr', Jc, X[:, 1:]) - r
    J = torch.cat([Jp, Jc], -1)
    HH = J.transpose(-1, -2) @ J; V = (J.transpose(-1, -2) @ z[..., None])[..., 0]
    N = n * NX
    Hm = torch.zeros(B, H, N, N, dtype=T); g = torch.zeros(B, H, N, dtype=T)
    for w in range(W):
        a = w * NX; Hm[:, :, a:a + 10, a:a + 10] += HH[:, :, w]; g[:, :, a:a + 10] += V[:, :, w]
    Hm[:, :, :NX, :NX] += Lam; g[:, :, :NX] += eta
    return Hm + 1e-9 * torch.eye(N, dtype=T), g


def run_chunked(D, P, PB=None, chunk=25, **kw):
    """run() on batch slices (the raw gain path needs memory proportional to the batch); outputs are concatenated."""
    B = D['yg'].shape[0]
    if PB is None or B <= chunk: return run(D, P, PB=PB, **kw)
    sl = lambda d, a, b: {k: (v[a:b] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v) for k, v in d.items()}
    sk = lambda a, b: {k: (v[a:b] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v) for k, v in kw.items()}
    outs = [run(sl(D, a, a + chunk), sl(P, a, a + chunk), PB=sl(PB, a, a + chunk), **sk(a, a + chunk)) for a in range(0, B, chunk)]
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0] if torch.is_tensor(outs[0][k])}
