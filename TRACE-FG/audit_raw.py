"""Check of Proposition 4 (version 6): estimate weighted by the likelihood heads, errors drawn from the bounding
model with AR(1) processes that run on through gaps. The Monte Carlo spread of the rotated position error must
match the exact proxy sqrt(V) of rawbound, and the Monte Carlo mean must match sum G (m_B - m_E)."""
import torch, sys
from simulate import *
from smoother import run
from evaluate import load
torch.set_num_threads(4); gen = torch.Generator().manual_seed(3)
D = simulate(1, 5, faults=False); D = {k: (v.expand(1000, *v.shape[1:]).clone() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 1 else v) for k, v in D.items()}
with torch.no_grad():
    PE = {k: v.detach() for k, v in load('nll')(D).items()}; PB = {k: v.detach() for k, v in load('trace6')(D).items()}
PB['ea'] = 0 * PB['ea']

def ideal(D, P):
    D = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in D.items()}; B = D['yg'].shape[0]
    xi = torch.randn(B, K, NCH, generator=gen, dtype=T); z = torch.zeros_like(xi); rho = P['rc']; q = torch.sqrt(1 - rho ** 2)
    for k in range(K): z[:, k] = rho * z[:, k - 1] + q * xi[:, k] if k else xi[:, k]      # runs on through gaps
    e = P['m'] + P['s'] * z; p = D['p'] * 1
    dr = torch.zeros(B, K, dtype=T); b = torch.zeros(B, K, dtype=T)
    b[:, 0] = D['b0'] + 30 * torch.randn(B, generator=gen, dtype=T); dr[:, 0] = torch.randn(B, generator=gen, dtype=T)
    for k in range(1, K):
        dr[:, k] = dr[:, k - 1] + P['sd'] * torch.randn(B, generator=gen, dtype=T); b[:, k] = b[:, k - 1] + dr[:, k] + P['sc'] * torch.randn(B, generator=gen, dtype=T)
    D['yg'] = -torch.einsum('bsi,bki->bks', D['u'], p) + b[..., None] + e[..., :NS]
    D['yr'] = torch.linalg.norm(p[:, :, None] - ANCH, dim=-1) + e[..., NS:]
    dp = torch.zeros_like(p); dp[:, 1:] = p[:, 1:] - p[:, :-1]
    D['dm'] = dp + torch.stack([P['sp'], P['sp'], P['sv'] * torch.ones_like(P['sp'])], -1) * torch.randn(B, K, 3, generator=gen, dtype=T)
    w = torch.randn(B, K, generator=gen, dtype=T); zb = torch.zeros(B, K, dtype=T)
    for k in range(1, K): zb[:, k] = P['rb'] * zb[:, k - 1] + torch.sqrt(1 - P['rb'] ** 2) * w[:, k]
    D['baro'] = p[..., 2] + P['sb'] * zb
    D['x0'] = p[:, 0] + torch.randn(B, 3, generator=gen, dtype=T) * torch.tensor([4., 4., 1.], dtype=T)
    return D

Xl = torch.cat([D['p'], D['b'][..., None], D['dr'][..., None]], -1)
ax = []
for rep in range(4):
    DI = ideal(D, PB)
    with torch.no_grad(): o = run(DI, PE, hyps=False, restart=False, PB=PB, Xlin=Xl)
    ax.append(torch.einsum('bkij,bkj->bki', o['R'][:, :, 0], o['ph'][:, :, 0] - DI['p'][:, :, :2])[:, 8:])
ax = torch.cat(ax); sd = ax.std(0); sv = o['sv'][0, 8:, 0]; r = sd / sv
gap = ~D['av'][0, 8:, NS:].all(-1)          # epochs with some indoor channel missing
print('epochs', r.shape[0], 'sd / sqrt(V): min %.3f median %.3f max %.3f' % (r.min(), r.median(), r.max()),
      'at epochs with gaps: max %.3f' % r[gap].max() if gap.any() else '', 'n MC', ax.shape[0])
print('mean |MC mean| / sqrt(V): %.3f, max %.3f' % ((ax.mean(0).abs() / sv).mean(), (ax.mean(0).abs() / sv).max()))
