"""Context conditioned paired overbound heads: (m, sigma, b) per factor and rho per modality."""
import torch, torch.nn as nn, torch.nn.functional as F
from simulate import NS, NU, NF, NCH, T, SURVEY


def mlp(nin, nout, h=32):
    return nn.Sequential(nn.Linear(nin, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, nout))


class Heads(nn.Module):
    """mode: 'net' (all context), 'static' (one bound per modality), 'nominal' (signal strength only, zero mean, white)."""
    S0 = (2.0, 0.25, 1.2)

    def __init__(self, mode='net', bias=True):
        super().__init__()
        self.mode, self.bias = mode, bias
        self.nets = nn.ModuleList([mlp(6, 3), mlp(5, 3), mlp(5, 3)])   # GNSS context 6, range context 5
        for n in self.nets:
            n[-1].weight.data.mul_(0.1); n[-1].bias.data.copy_(torch.tensor([0., 0., -1.0]))
        self.rho_raw = nn.Parameter(torch.tensor([1.0, 0.3, 0.3, 1.5]))     # GNSS, UWB, FTM, baro
        self.ls = nn.Parameter(torch.log(torch.tensor([0.08, 0.10, 0.04, 0.06, 0.06, 0.45])))  # pdr, +gait, vert, clk, drift, baro
        self.lb = nn.Parameter(torch.tensor([-2.0, -2.5]))                  # pdr bias, baro/clock bias
        self.double()

    def rho(self):
        r = torch.sigmoid(self.rho_raw) * 0.985
        return r * 0 if (self.mode == 'nominal' or getattr(self, 'zero_rho', False)) else r

    def _one(self, k, f):
        if self.mode == 'static': f = f * 0
        if self.mode == 'nominal': f = f * torch.tensor([1., 1. if k == 0 else 0, 0, 0, 0, 0][:f.shape[-1]], dtype=T)
        o = self.nets[k](f); s0 = self.S0[k]
        m = s0 * 2 * o[..., 0]; s = s0 * torch.exp(1.5 * o[..., 1].clamp(-2.5, 2.5)); b = F.softplus(o[..., 2])
        if self.mode == 'nominal': m = m * 0
        if not self.bias: b = b * 0
        return m, s, b

    def forward(self, D):
        g = self._one(0, D['fg']); u = self._one(1, D['fr'][:, :, :NU]); f = self._one(2, D['fr'][:, :, NU:])
        m, s, b = (torch.cat(t, -1) for t in zip(g, u, f))
        ls = torch.exp(self.ls); bb = F.softplus(self.lb) * (1. if self.bias else 0.)
        sp = torch.sqrt(ls[0] ** 2 + D['gait'] * ls[1] ** 2)
        r = self.rho()
        rc = torch.cat([r[0].expand(NS), r[1].expand(NU), r[2].expand(NF)])
        ea = torch.cat([torch.zeros(NS), torch.full((NU,), SURVEY[0]), torch.full((NF,), SURVEY[1])]).to(T) * (1. if self.bias else 0.)
        return dict(ea=ea, m=m, s=s, b=b, rc=rc, rb=r[3], sp=sp, sv=ls[2], sc=ls[3], sd=ls[4], sb=ls[5], bp=bb[0], bb=bb[1])


def whiten(c, av, rho, b):
    """Normalised channel errors c [B,K,C] -> independent innovations and their bias bounds."""
    cp = torch.zeros_like(c); cp[:, 1:] = c[:, :-1]
    ap = torch.zeros_like(av); ap[:, 1:] = av[:, :-1]
    link = av & ap
    q = torch.sqrt(1 - rho ** 2)
    xi = torch.where(link, (c - rho * cp) / q, c)
    bb = torch.where(link, b, b * torch.sqrt((1 + rho) / (1 - rho)))
    return xi, bb, link
