"""Stage B for the bounding heads of an estimate whose weights are fixed (version 6).
The estimator (likelihood heads) is frozen, so the gains G of every raw error source on the position error are
constants; the bias bound and the variance proxy are differentiable functions of the bounding heads only
(rawbound.bound). The loss is the position level loss of Stage B: MGF hinge on the rotated position errors,
log of the radius at KT, and a small weight on the Stage A loss so that the innovation level bound keeps holding."""
import sys, time, torch
from simulate import simulate, K, T
from heads import Heads
from smoother import run
import rawbound as RB
from train import hinge, loss_meas, KT
from evaluate import load


def train_bound(name='trace6', est='nll', init='trace', nB=250, seed=0, log=print):
    torch.manual_seed(seed)
    PEh = load(est)
    net = Heads('net', bias=True); net.load_state_dict(torch.load(f'results/head_{init}.pt'))
    opt = torch.optim.Adam(net.parameters(), 1.5e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, nB)
    rg = torch.Generator().manual_seed(seed + 11)
    for it in range(nB):
        D = simulate(400, 700_000 + it + 100_000 * seed, faults=False)
        ks = sorted(set((torch.randint(8, K, (12,), generator=rg)).tolist()))
        with torch.no_grad():
            PE = PEh(D); PBd = {a: b.detach() for a, b in net(D).items()}
            Gk = run(D, PE, hyps=False, restart=False, PB=PBd, keepG=set(ks))['G']
        P = net(D); SM = RB.source_model(D, P)
        e, s, m, z = [], [], [], []
        for k in ks:
            G, Vp, ph, R = Gk[k]
            mb, V = RB.bound(G, D, P, PE, k, SM)
            mb, V = mb[:, 0], V[:, 0] + Vp[:, 0]
            e.append(torch.einsum('bij,bj->bi', R, ph - D['p'][:, k, :2])); s.append(torch.sqrt(V)); m.append(mb); z.append(D['zone'][:, k])
        e, s, m, z = torch.cat(e), torch.cat(s), torch.cat(m), torch.cat(z)
        za = (e / s).reshape(-1); zb = (m / s).reshape(-1); zz = z[:, None].expand_as(e).reshape(-1)
        ph_ = hinge(za, zb, zz, 3)
        tight = sum(torch.log((m + KT * s).norm(dim=-1))[z == q].mean() for q in range(3)) / 3
        lp = 3.0 * ph_ + tight; l = lp + 0.05 * loss_meas(D, P, True)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step(); sch.step()
        if it % 25 == 24 or it == 0:
            log(name, 'B', it, 'pos loss', round(lp.item(), 3), 'hinge', round(ph_.item(), 4), 'tight', round(tight.item(), 3),
                'rho', [round(x, 3) for x in net.rho().tolist()], flush=True)
    torch.save(net.state_dict(), f'results/head_{name}.pt')
    return net


if __name__ == '__main__':
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2); t = time.time()
    train_bound(sys.argv[1] if len(sys.argv) > 1 else 'trace6', nB=int(sys.argv[3]) if len(sys.argv) > 3 else 250)
    print('done', time.time() - t)
