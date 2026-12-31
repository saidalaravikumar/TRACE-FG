"""Training of the overbound heads. Stage A: innovation level. Stage B: position level through the smoother."""
import sys, math, time, torch
from scipy import stats
from simulate import simulate, NS, NU, NF, NCH, K, T, ANCH
from heads import Heads, whiten
from smoother import run, epoch_rows, assemble, entry_info, NX
LAM = torch.tensor([0.5, 1., 1.5, 2., 2.5, 3., 3.5], dtype=T)
KT = 4.5


def hinge(z, b, grp, ng):
    """Relaxed MGF overbound: mean over groups, signs and lambda of
    [log E exp(+-lambda z - lambda b) - lambda^2/2]_+ ; zero when the empirical moment bound holds."""
    pen = 0.; cnt = 0
    for q in range(ng):
        i = grp == q; n = int(i.sum())
        if n < 300: continue
        for s in (1., -1.):
            a = LAM * (s * z[i] - b[i])[:, None] - 0.5 * LAM ** 2
            pen = pen + torch.relu(torch.logsumexp(a, 0) - math.log(n)).mean()
        cnt += 2
    return pen / max(cnt, 1)


def meas_terms(D, P):
    av = D['av']; er = D['yr'] - torch.linalg.norm(D['p'][:, :, None] - ANCH, dim=-1)   # includes the survey error
    e = torch.cat([D['eg'], er], -1)
    xi, bb, link = whiten((e - P['m']) / P['s'], av, P['rc'], P['b'])
    sp_ = torch.ones_like(P['s']); sp_[:, 1:] = P['s'][:, :-1]; qq = torch.sqrt(1 - P['rc'] ** 2)
    bb = bb + torch.where(link, P['ea'] * (1 / P['s'] - P['rc'] / sp_).abs() / qq, P['ea'] / P['s'])
    q = torch.where(link, torch.sqrt(1 - P['rc'] ** 2).expand_as(xi), torch.ones_like(xi))
    dp = torch.zeros_like(D['p']); dp[:, 1:] = D['p'][:, 1:] - D['p'][:, :-1]
    w = (D['dm'] - dp)[:, 1:]; sp = P['sp'][:, 1:]
    w = torch.stack([w[..., 0] / sp, w[..., 1] / sp, w[..., 2] / P['sv']], -1)
    zb = (D['baro'] - D['p'][..., 2]) / P['sb']; xb = (zb[:, 1:] - P['rb'] * zb[:, :-1]) / torch.sqrt(1 - P['rb'] ** 2)
    ck = (D['b'][:, 1:] - D['b'][:, :-1] - D['dr'][:, 1:]) / P['sc']; cd = (D['dr'][:, 1:] - D['dr'][:, :-1]) / P['sd']
    return xi, bb, q, w, xb, ck, cd


def loss_meas(D, P, bounds=True):
    xi, bb, q, w, xb, ck, cd = meas_terms(D, P); av = D['av']
    f = lambda x, b: 0.5 * torch.relu(x.abs() - b) ** 2
    nll = 0.
    for a, z in ((0, NS), (NS, NS + NU), (NS + NU, NCH)):
        m = av[..., a:z]; nll = nll + (torch.log(P['s'][..., a:z]) + torch.log(q[..., a:z]) + f(xi[..., a:z], bb[..., a:z]))[m].mean()
    nll = nll + (torch.log(P['sp'][:, 1:, None]) + f(w[..., :2], P['bp'])).mean() + (torch.log(P['sv']) + f(w[..., 2], P['bp'])).mean()
    nll = nll + (torch.log(P['sb']) + .5 * torch.log(1 - P['rb'] ** 2) + f(xb, P['bb'])).mean()
    nll = nll + (torch.log(P['sc']) + .5 * ck ** 2).mean() + (torch.log(P['sd']) + .5 * cd ** 2).mean()
    if not bounds: return nll
    size = 0.; pen = 0.
    zn = D['zone'][..., None]
    for k, (a, z) in enumerate(((0, NS), (NS, NS + NU), (NS + NU, NCH))):
        m = av[..., a:z]; x, b, s = xi[..., a:z][m], bb[..., a:z][m], P['s'][..., a:z][m].detach()
        zz = zn.expand_as(m)[m]; qs = torch.quantile(s[:100000], torch.tensor([.25, .5, .75, .9], dtype=T))
        g = zz * 5 + torch.bucketize(s, qs)
        pen = pen + 2 * hinge(x, b, g, 15); size = size + b.mean()
    gg = D['gait'][:, 1:].long()
    for i in range(2): pen = pen + hinge(w[..., i].reshape(-1), P['bp'].expand(gg.numel()), gg.reshape(-1), 2)
    pen = pen + hinge(xb.reshape(-1), P['bb'].expand(gg.numel()), 0 * gg.reshape(-1), 1)
    return nll + 0.3 * size + 2.0 * pen


def window_grad(D, P, st, k):
    """One Gauss Newton step from the converged window: value = smoother output, gradient = implicit gradient."""
    t0, X, Lam, eta, A = st; tt = torch.arange(t0 + 1, k + 1); B, n = X.shape[:2]
    Jp, Jc, r, bb, bs = epoch_rows(D, P, X[:, 1:], X[:, :-1], tt, D['av'][:, tt], D['av'][:, tt - 1], entry_info(D['av'], P))
    Hm, g = assemble(Jp[:, None], Jc[:, None], r[:, None], X, Lam, eta)
    E = torch.zeros(n * NX, 2, dtype=T); E[-NX, 0] = 1; E[-NX + 1, 1] = 1
    lam = torch.cholesky_solve(E.expand(B, 1, -1, 2), torch.linalg.cholesky(Hm))[:, 0]
    ph = torch.einsum('bni,bn->bi', lam, g[:, 0]); sd = torch.sqrt(torch.stack([lam[:, -NX, 0], lam[:, -NX + 1, 1]], -1))
    la = lam.reshape(B, n, NX, 2)
    sw = torch.einsum('bwrj,bwji->bwri', Jp, la[:, :-1]) + torch.einsum('bwrj,bwji->bwri', Jc, la[:, 1:])
    mb = torch.einsum('bwri,bwr->bi', sw.abs(), bb); ms = torch.einsum('bwri,bwr->bi', sw.abs(), bs)
    if A is not None:
        sa = torch.einsum('bjc,bji->bci', A[0][:, 0], la[:, 0].float()).abs()
        mb = mb + torch.einsum('bci,bc->bi', sa, A[1][:, 0]).double(); ms = ms + torch.einsum('bci,bc->bi', sa, A[2][:, 0]).double()
    return ph, sd + ms, mb


def train(mode, seed=0, log=print):
    torch.manual_seed(seed)
    net = Heads('net' if mode in ('nll', 'meas', 'trace', 'trace_rho0') else mode, bias=mode in ('static', 'meas', 'trace', 'trace_rho0'))
    if mode == 'trace_rho0': net.zero_rho = True
    bounds = net.bias
    opt = torch.optim.Adam(net.parameters(), 4e-3); nA = 500
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-3, total_steps=nA)
    for it in range(nA):
        D = simulate(500, 10_000 + it + 100_000 * seed, faults=False)
        l = loss_meas(D, net(D), bounds); opt.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sch.step()
        if it % 100 == 99: log(mode, 'A', it, round(l.item(), 3), 'rho', [round(x, 3) for x in net.rho().tolist()], flush=True)
    if mode in ('nll', 'trace', 'trace_rho0'):
        nB = 250; opt = torch.optim.Adam(net.parameters(), 1.5e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, nB)
        rg = torch.Generator().manual_seed(seed + 7)
        for it in range(nB):
            D = simulate(400, 500_000 + it + 100_000 * seed, faults=False); P = net(D)
            ks = sorted(set((torch.randint(6, K, (12,), generator=rg)).tolist()))
            with torch.no_grad(): st = run(D, {a: b.detach() for a, b in P.items()}, hyps=False, keep=ks, restart=False)['store']
            e, s, m, z = [], [], [], []
            for k in ks:
                ph, sd, mb = window_grad(D, P, st[k], k)
                e.append(ph - D['p'][:, k, :2]); s.append(sd); m.append(mb); z.append(D['zone'][:, k])
            e, s, m, z = torch.cat(e), torch.cat(s), torch.cat(m), torch.cat(z)
            if mode == 'nll':
                lp = (torch.log(s) + 0.5 * (e / s) ** 2).mean(); l = lp + 0.1 * loss_meas(D, P, False)
            else:
                za = (e / s).reshape(-1); zb = (m / s).reshape(-1); zz = z[:, None].expand_as(e).reshape(-1)
                ph_ = hinge(za, zb, zz, 3)
                tight = sum(torch.log((m + KT * s).norm(dim=-1))[z == q].mean() for q in range(3)) / 3
                acc = sum(torch.log(e.norm(dim=-1) + .1)[z == q].mean() for q in range(3)) / 3
                lp = 3.0 * ph_ + 1.0 * tight + 0.3 * acc; l = lp + 0.05 * loss_meas(D, P, True)
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step(); sch.step()
            if it % 25 == 24:
                log(mode, 'B', it, 'pos loss', round(lp.item(), 3), *( [] if mode == 'nll' else ['hinge', round(ph_.item(), 3), 'tight', round(tight.item(), 3), 'acc', round(acc.item(), 3)]), 'rho', [round(x, 3) for x in net.rho().tolist()], flush=True)
    torch.save(net.state_dict(), f'results/head_{mode}.pt')
    return net


if __name__ == '__main__':
    torch.set_num_threads(1); t = time.time(); train(sys.argv[1]); print('done', sys.argv[1], time.time() - t)
