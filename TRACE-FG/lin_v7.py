"""Version 7: gains at the converged estimate against gains at the true path (review item 1.1), and the second
minimum (item 2.2).
A  2000 fault free crossings, smoother linearised at its own estimate (as deployed) and at the true path:
   remainder of the error in units of sigma, relative change of the learned radius ||m + kappa sigma|| and of its
   parts, and the Jacobian turn eps_J = max over window ranges of D/(d - D) (D position error of the linearisation
   point, d range) that enters the perturbation bound of Proposition 4.
B  second start: how often it runs, how often the other start wins, whether the kept solution is the closer one,
   how often the cost gap is below ln 1000, and the model HPL with and without the ambiguity term.
C  multi start check on 300 crossings: 8 random starts per epoch where the second start runs; number of distinct
   minima (more than 0.5 m apart) whose cost is within ln 1000 of the best."""
import os, json, math, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np, torch, multiprocessing as mp
from simulate import simulate, T, K, NS, NU, NF, NCH, ANCH
from smoother import run, epoch_rows, entry_info, assemble, cost, NX, L
from evaluate import load, run_m, K0, models
from metrics import KAP, hpl_h, TAU
ZN = ('outdoor', 'transition', 'indoor')


def part_ab(seed):
    torch.set_num_threads(1)
    with torch.no_grad():
        D = simulate(100, seed, faults=False); B = 100
        P, PB = models('trace6', D)
        o = run(D, P, PB=PB, hyps=False, restart=True, keep=set(range(1, K)))
        Xt = torch.cat([D['p'], D['b'][..., None], D['dr'][..., None]], -1)
        ol = run(D, P, PB=PB, hyps=False, Xlin=Xt)
        R = o['R'][:, :, 0]; s = o['sv'][:, :, 0]
        e = o['ph'][:, :, 0] - D['p'][:, :, :2]; el = ol['ph'][:, :, 0] - D['p'][:, :, :2]
        dn = torch.einsum('bkij,bkj->bki', R, e - el).abs() / s
        k0 = KAP[0]
        rad = (o['m'][:, :, 0] + k0 * o['sv'][:, :, 0]).norm(dim=-1); radl = (ol['m'][:, :, 0] + k0 * ol['sv'][:, :, 0]).norm(dim=-1)
        rr = (rad - radl).abs() / radl; rs = (o['sv'][:, :, 0] - ol['sv'][:, :, 0]).norm(dim=-1) / ol['sv'][:, :, 0].norm(dim=-1)
        rm = (o['m'][:, :, 0] - ol['m'][:, :, 0]).norm(dim=-1) / ol['m'][:, :, 0].norm(dim=-1).clamp(min=1e-9)
        epsJ = torch.zeros(B, K, dtype=T); avr = D['av'][..., NS:]
        for k in range(1, K):
            t0, Xw = o['store'][k][0], o['store'][k][1]
            tt = torch.arange(t0, k + 1); Dl = (Xw[..., :3] - D['p'][:, tt]).norm(dim=-1)                  # [B,n]
            d = (D['p'][:, tt, None] - ANCH).norm(dim=-1)                                                    # [B,n,NU+NF]
            q = torch.where(avr[:, tt], Dl[..., None] / (d - Dl[..., None]).clamp(min=1e-3), torch.zeros_like(d))
            q = torch.where(avr[:, tt] & (d <= Dl[..., None]), torch.full_like(d, float('inf')), q)
            epsJ[:, k] = q.amax((1, 2))
        z = D['zone'][:, K0:]; sl = lambda x: x[:, K0:]
        A = dict(dn=[sl(dn)[z == q].numpy().ravel() for q in range(3)], rr=[sl(rr)[z == q].numpy() for q in range(3)],
                 rs=[sl(rs)[z == q].numpy() for q in range(3)], rm=[sl(rm)[z == q].numpy() for q in range(3)], ej=[sl(epsJ)[z == q].numpy() for q in range(3)])
        # second start
        use = sl(o['dcost'] < 1e8); take = sl(o['take']); ea = sl((o['alt'] - D['p'][:, :, :2]).norm(dim=-1)); ek = sl(e.norm(dim=-1))
        amb = sl(o['dcost'] < TAU)
        g1 = torch.ones(B, K, dtype=T); hh = hpl_h(o, KAP, g1)
        h_with, h_wo = sl(hh.max(-1).values), sl(hh[..., :-1].max(-1).values)
        Bd = dict(epochs=[int((z == q).sum()) for q in range(3)], use=[int((use & (z == q)).sum()) for q in range(3)],
                  take=[int((take & (z == q)).sum()) for q in range(3)], kept_closer=[int((use & (ek <= ea) & (z == q)).sum()) for q in range(3)],
                  kept_wrong_1m=[int((use & (ek > ea + 1.0) & (z == q)).sum()) for q in range(3)],
                  amb=[int((amb & (z == q)).sum()) for q in range(3)], amb_sets=[int((amb & (h_with > h_wo + 1e-9) & (z == q)).sum()) for q in range(3)],
                  fail_with=[int(((ek > h_with) & (z == q)).sum()) for q in range(3)], fail_wo=[int(((ek > h_wo) & (z == q)).sum()) for q in range(3)],
                  h_with=[h_with[z == q].numpy() for q in range(3)], h_wo=[h_wo[z == q].numpy() for q in range(3)])
        return A, Bd


def part_c(seed):
    torch.set_num_threads(1); g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        D = simulate(20, seed, faults=False); B = 20
        P = load('nll')(D); av = D['av']; aux = entry_info(av, P)
        o = run(D, P, hyps=False, restart=True, keep=set(range(K0, K)))
        cnt = []
        for k in range(K0, K):
            use = (o['dcost'][:, k] < 1e8)
            if not use.any(): continue
            t0, Xw, Lam, eta, _ = o['store'][k]; tt = torch.arange(t0 + 1, k + 1); n = Xw.shape[1]
            rows = lambda X: epoch_rows(D, P, X[:, 1:], X[:, :-1], tt, av[:, tt], av[:, tt - 1], aux)
            sols, costs = [], []
            for st in range(8):
                Xs = Xw.clone(); Xs[..., :2] += 4.0 * torch.randn(B, 1, 2, generator=g, dtype=T)
                for it in range(8):
                    Jp, Jc, r, bb, bs = rows(Xs)
                    Hm, gg = assemble(Jp[:, None], Jc[:, None], r[:, None], Xs, Lam, eta)
                    Xs = torch.cholesky_solve(gg[..., None], torch.linalg.cholesky(Hm))[:, 0, :, 0].reshape(B, n, NX)
                Jp, Jc, r = rows(Xs)[:3]; c = cost(Jp, Jc, r, Xs, Xs, Lam[:, 0], eta[:, 0])
                sols.append(Xs[:, -1, :2]); costs.append(c)
            S = torch.stack(sols, 1); C = torch.stack(costs, 1); best = C.min(1).values
            for b in torch.nonzero(use).ravel().tolist():
                ok = (C[b] <= best[b] + TAU) & torch.isfinite(C[b]); pts = S[b][ok]; reps = []
                for p in pts:
                    if all((p - q).norm() > 0.5 for q in reps): reps.append(p)
                cnt.append((int(D['zone'][b, k]), len(reps)))
        return cnt


if __name__ == '__main__':
    t0 = time.time(); out = {}
    with mp.get_context('spawn').Pool(int(os.environ.get('NP', 10))) as pool:
        R = pool.map(part_ab, range(17_000_000, 17_000_020))
        A = {k: [np.concatenate([r[0][k][q] for r in R]) for q in range(3)] for k in R[0][0]}
        qs = lambda x: dict(q50=float(np.quantile(x, .5)), q99=float(np.quantile(x, .99)), q999=float(np.quantile(x, .999)), max=float(x.max()))
        out['A'] = {k: {ZN[q]: qs(A[k][q][np.isfinite(A[k][q])]) for q in range(3)} for k in A}
        for q in range(3): out['A']['ej'][ZN[q]]['frac_lt_0p1'] = float((A['ej'][q] < 0.1).mean()); out['A']['ej'][ZN[q]]['frac_inf'] = float((~np.isfinite(A['ej'][q])).mean())
        Bk = {k: [sum(r[1][k][q] for r in R) for q in range(3)] for k in R[0][1] if not k.startswith('h_')}
        for k in ('h_with', 'h_wo'):
            Bk[k + '_med'] = [float(np.median(np.concatenate([r[1][k][q] for r in R]))) for q in range(3)]
        out['B'] = Bk; print(json.dumps(out, indent=0), flush=True)
        Cc = sum(pool.map(part_c, range(18_000_000, 18_000_015)), [])
        out['C'] = {ZN[q]: {str(m): sum(1 for z, c in Cc if z == q and c == m) for m in range(1, 6)} for q in range(3)}
        print(out['C'], flush=True)
    out['time_s'] = time.time() - t0; json.dump(out, open('results/lin_v7.json', 'w'), indent=1)
