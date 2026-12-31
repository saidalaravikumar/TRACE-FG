"""Empirical tail of the normalised position error, fault free crossings, full graph only (check of Theorem 1)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np, torch, multiprocessing as mp
from simulate import simulate, T
from smoother import run
from evaluate import run_m, sigma_x, K0
TG = np.linspace(0, 6, 121)


def work(a):
    method, seed = a; torch.set_num_threads(1)
    with torch.no_grad():
        D = simulate(200, seed, faults=False); o = run_m(method, D, hyps=False)[0]
        R = o['R'][:, :, 0]
        e = torch.einsum('bkij,bkj->bki', R, o['ph'][:, :, 0] - D['p'][:, :, :2])
        s = sigma_x(o)
        t = ((e.abs() - o['m'][:, :, 0]) / s)[:, K0:]; z = D['zone'][:, K0:]
        return [np.array([(t[z == q] > x).sum().item() for x in TG] + [2 * int((z == q).sum())]) for q in range(3)]


if __name__ == '__main__':
    out = dict(t=TG)
    with mp.get_context('spawn').Pool(int(os.environ.get('NP', 8))) as pool:
        for m in ('nominal', 'nll', 'static6', 'meas6', 'trace6'):
            r = np.sum(pool.map(work, [(m, 4_000_000 + s) for s in range(50)]), 0); out[m] = r[:, :-1] / r[:, -1:]
            print(m, 'n per zone', r[:, -1], 'worst ratio to 2exp(-t^2/2)', [float((out[m][q] / np.minimum(1, 2 * np.exp(-TG ** 2 / 2))).max()) for q in range(3)], flush=True)
    np.savez('results/bounding.npz', **out)
