"""Draw the result figures of the paper (Figs. 3 and 4) from figure_data/ into figures/:
sizes in inches, Times New Roman, IEEE two column layout."""
import json, os, re, numpy as np, matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.io import loadmat
H = os.path.dirname(os.path.abspath(__file__)); DD = os.path.join(H, 'figure_data'); FD = os.path.join(H, 'figures'); os.makedirs(FD, exist_ok=True)
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman',
                     'mathtext.it': 'Times New Roman:italic', 'pdf.fonttype': 42, 'axes.linewidth': .6})
MK = {'o': 'o', 's': 's', 'd': 'D', '^': '^', 'v': 'v', 'none': 'None'}


def tex(s):
    """TeX style labels to mathtext: {\\itt} -> $t$."""
    s = re.sub(r'\{\\it\\?([^}]*)\}', lambda m: '$' + ('\\' if m.group(1) in ('epsilon', 'delta', 'sigma') else '') + m.group(1) + '$', s)
    return s.replace('||\\sigma||', '$\\|\\sigma\\|$').replace('\\sigma', '$\\sigma$')


def axfmt(ax, fs):
    ax.tick_params(direction='in', length=3, width=.6, labelsize=fs, top=True, right=True)
    ax.grid(True, color=(.15, .15, .15), alpha=.15, linewidth=.5); ax.set_axisbelow(False)
    ax.minorticks_off()


def trio(name):
    S = json.load(open(os.path.join(DD, name + '.json'))); W, Hh, fs, ls = 2.36, 2.10, 7.5, 6.5
    f = plt.figure(figsize=(W, Hh)); ax = f.add_axes([.46 / W, .40 / Hh, (W - .56) / W, (Hh - .48) / Hh])
    for s in S['series']:
        c = s.get('color', [0, 0, 0]); lab = tex(s.get('label', '')) or None
        if s.get('kind') == 'ref':
            ax.plot(s['x'], s['y'], color=c, linestyle={'-': '-', ':': ':'}[s.get('line', ':')], linewidth=1.1 * .94, label=lab)
        else:
            lw = 1.5 * .94 + (.3 if s.get('proposed') else 0); m = MK[s.get('marker', 'o')]
            ax.plot(s['x'], s['y'], color=c, linestyle=s.get('line', '-'), marker=m, markersize=5 * .94 + (0.8 if m in 'D^v' else 0),
                    markerfacecolor=c, markeredgecolor=c, linewidth=lw, label=lab)
    ax.set_yscale('log'); ax.set_xlim(S['xlim']); ax.set_ylim(S['ylim']); ax.set_xticks(S['xticks']); ax.set_yticks(S['yticks'])
    ax.set_yticklabels([f'$10^{{{int(np.log10(y))}}}$' if y != 1 else '1' for y in S['yticks']])
    ax.set_xlabel(tex(S['xlabel']), fontsize=fs, labelpad=1.5); ax.set_ylabel(tex(S['ylabel']), fontsize=fs, labelpad=1.5); axfmt(ax, fs)
    if any(s.get('label') for s in S['series']):
        lg = ax.legend(loc='lower left', fontsize=ls, frameon=True, fancybox=False, edgecolor='k', framealpha=1, handlelength=2.2, borderpad=.35, labelspacing=.25)
        lg.get_frame().set_linewidth(.5)
    f.savefig(os.path.join(FD, name + '.pdf')); plt.close(f); print(' ', name)


def stanford():
    D = loadmat(os.path.join(DD, 'stanford.mat')); W, Hh = 7.16, 2.25; f = plt.figure(figsize=(W, Hh)); fs, ls = 8, 7
    blue, verm, amb, grey = (0, .447, .698), (.835, .369, 0), (.902, .624, 0), (.35, .35, .35)
    cm = LinearSegmentedColormap.from_list('b', [(0, (1, 1, 1)), (.25, (.78, .87, .94)), (.55, (.34, .62, .82)), (.8, blue), (1, (.02, .18, .36))])
    x0 = [.42, 2.72, 5.02]; w, h = 1.83, 1.62; nm = ['Outdoor', 'Transition', 'Indoor']
    for q in range(3):
        ax = f.add_axes([x0[q] / W, .4 / Hh, w / W, h / Hh]); N = D[f'N{q+1}']; xe = D[f'x{q+1}'].ravel(); L = xe[-1]; al = D['AL'].ravel()[q]
        ax.fill([0, L, L], [0, 0, L], color=(.98, .90, .86), lw=0); ax.fill([0, al, L, L, 0], [al, al, L, L, L], color=(.94, .94, .94), lw=0)
        C = np.log10(np.where(N.T > 0, N.T, np.nan)); im = ax.pcolormesh(xe, xe, C, cmap=cm, vmin=0, vmax=5.5, shading='flat', rasterized=True)
        ax.plot([0, L], [0, L], '-', color=verm, lw=1.2); ax.text(.62 * L, .62 * L, ' HPL = error', fontsize=ls, color=verm, rotation=45, ha='center', va='bottom', rotation_mode='anchor')
        Fa, Wi = D[f'f{q+1}'], D[f'w{q+1}']
        if Fa.size: ax.plot(np.minimum(Fa[:, 0], L * .99), np.minimum(Fa[:, 1], L * .99), 'x', color=verm, ms=3.5, mew=.7)
        if Wi.size: ax.plot(np.minimum(Wi[:, 0], L * .99), np.minimum(Wi[:, 1], L * .99), '^', color=tuple(.8 * np.array(amb)), mfc=amb, ms=3, mew=.5)
        ax.plot([0, al], [al, al], '--', color=grey, lw=.9); ax.text(.04 * L, al + .045 * L, 'AL', fontsize=ls, color=grey)
        ax.text(.04 * L, .955 * L, 'unavailable: HPL > AL', fontsize=ls, color=(.3, .3, .3), va='top')
        ax.text(.04 * L, al - .05 * L, 'protected', fontsize=ls, color=(.3, .3, .3), va='top')
        ax.text(.70 * L, .58 * L, 'failure: error > HPL', fontsize=ls, color=verm, rotation=45, ha='center', va='top', rotation_mode='anchor')
        ax.set_xlim(0, L); ax.set_ylim(0, L); t = D['tick'].ravel()[q]; ax.set_xticks(np.arange(0, L + 1e-9, t)); ax.set_yticks(np.arange(0, L + 1e-9, t))
        ax.set_xlabel('Horizontal error (m)', fontsize=fs, labelpad=1.5)
        if q == 0: ax.set_ylabel('Certified HPL (m)', fontsize=fs, labelpad=1.5)
        ax.set_title(nm[q], fontsize=fs, fontweight='bold', pad=3); axfmt(ax, fs)
        txt = D['txt'].ravel()[q]; txt = txt[0] if isinstance(txt, np.ndarray) else txt
        ax.text(.97, .03, str(txt), transform=ax.transAxes, fontsize=ls, ha='right', va='bottom', color=tuple(.85 * np.array(verm)),
                bbox=dict(facecolor='w', edgecolor=(.8, .8, .8), pad=1.5, linewidth=.5))
    ca = f.add_axes([6.9 / W, .4 / Hh, .07 / W, h / Hh]); cb = f.colorbar(im, cax=ca, ticks=range(6))
    cb.ax.set_yticklabels([f'$10^{k}$' for k in range(6)], fontsize=ls); cb.outline.set_linewidth(.5); cb.ax.tick_params(direction='in', width=.5)
    f.text(6.85 / W, (.4 + h + .06) / Hh, 'epochs', fontsize=ls)
    f.savefig(os.path.join(FD, 'stanford.pdf'), dpi=400); plt.close(f); print('  stanford')


def timeline():
    D = loadmat(os.path.join(DD, 'timeline.mat')); W, Hh = 3.5, 3.35; fs, ls = 8, 7; f = plt.figure(figsize=(W, Hh))
    blue, verm, green, purp = (0, .447, .698), (.835, .369, 0), (0, .62, .451), (.482, .196, .58)
    t = D['t'].ravel(); xl = [t[0] - .5, t[-1] + .5]; w = 2.92
    a1 = f.add_axes([.48 / W, 2.1 / Hh, w / W, .98 / Hh]); M = np.log10(D['sig'])
    cm = LinearSegmentedColormap.from_list('s', [blue, (.96, .9, .62), verm])
    im = a1.pcolormesh(np.r_[t - .5, t[-1] + .5], np.arange(.5, M.shape[0] + 1), np.ma.masked_invalid(M), cmap=cm, vmin=-1, vmax=1, shading='flat', rasterized=True)
    a1.set_ylim(M.shape[0] + .5, .5); a1.set_xlim(xl); a1.axhline(9.5, color='k', lw=.4); a1.axhline(14.5, color='k', lw=.4)
    a1.set_yticks([5, 12, 16.5]); a1.set_yticklabels(['GNSS', 'UWB', 'FTM']); a1.set_xticklabels([]); axfmt(a1, fs); a1.grid(False); a1.tick_params(length=0)
    ca = f.add_axes([2.3 / W, 3.24 / Hh, 1.1 / W, .05 / Hh]); cb = f.colorbar(im, cax=ca, orientation='horizontal', ticks=[-1, 0, 1])
    cb.ax.set_xticklabels(['0.1', '1', '10'], fontsize=6.5); cb.ax.tick_params(direction='in', width=.5, length=2, pad=1); cb.outline.set_linewidth(.5)
    f.text(1.36 / W, 3.21 / Hh, 'learned $\\sigma$ (m)', fontsize=ls)
    a2 = f.add_axes([.48 / W, .38 / Hh, w / W, 1.64 / Hh]); z = D['z'].ravel().astype(int); yl = [.015, float(D['ymax'].ravel()[0]) * 6]
    cz = [(.93, .96, .985), (.995, .95, .85), (.92, .97, .95)]
    for k in range(len(t)): a2.fill_between([t[k] - .5, t[k] + .5], yl[0], yl[1], color=cz[z[k]], lw=0)
    a2.plot(t, D['nll'].ravel(), '-.', color=purp, lw=1.2, label='certified HPL, likelihood')
    a2.plot(t, D['trace'].ravel(), '-', color=blue, lw=1.8, label='certified HPL, TRACE-FG')
    a2.plot(t, D['scl'].ravel(), '--', color=green, lw=1.1, label='predicted spread $\\|\\bar{\\sigma}\\|$')
    a2.plot(t, D['mb'].ravel(), '-', color=(.6, .6, .6), lw=1.0, label='learned bias $\\|\\bar{m}\\|$')
    a2.plot(t, D['e'].ravel(), ':', color='k', lw=1.4, label='actual error')
    a2.set_yscale('log'); a2.set_ylim(yl); a2.set_xlim(xl); a2.set_yticks([.1, 1, 10, 100]); a2.set_yticklabels(['0.1', '1', '10', '100']); a2.set_ylim(yl)
    axfmt(a2, fs); a2.grid(axis='x', visible=False)
    a2.set_xlabel('Time (s)', fontsize=fs, labelpad=1.5); a2.set_ylabel('Radius or error (m)', fontsize=fs, labelpad=1.5)
    lg = a2.legend(loc='upper center', ncol=2, fontsize=ls, frameon=True, fancybox=False, edgecolor='k', framealpha=1, handlelength=2.2, columnspacing=1, borderpad=.35, labelspacing=.25)
    lg.get_frame().set_linewidth(.5)
    f.savefig(os.path.join(FD, 'timeline.pdf'), dpi=400); plt.close(f); print('  timeline')


if __name__ == '__main__':
    for z in ('outdoor', 'transition', 'indoor'): trio('bound_' + z)
    stanford(); timeline()
