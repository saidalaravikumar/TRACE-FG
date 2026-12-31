"""Main results table from results/eval_*.json."""
import json, os
from studies import cp
M = [('nominal', 'Signal strength'), ('nll', 'Likelihood'), ('static6', 'Static bound'), ('meas6', 'Range bound'), ('trace6', 'TRACE-FG')]; Z = ('outdoor', 'transition', 'indoor')
E = {m: json.load(open(f'results/eval_{m}.json')) for m, _ in M}
def sci(x): 
    if x < 5e-7: return '0'
    a, b = f'{x:.1e}'.split('e'); return f'${a}\\times10^{{{int(b)}}}$'
NT = 40000
def ci3(p):
    k = round(p * NT); lo, hi = cp(k, NT); return f'{1e3*p:.2f} ({1e3*hi:.2f})'
best = lambda k, f, z: min(E, key=lambda m: f(E[m]['cert'][z][k]))
rows = []
for m, n in M:
    c = E[m]['cert']; r = [n] + [f"{E[m]['model'][z]['mi_epoch']*1e4:.2f}" if E[m]['model'][z]['mi_epoch']*1e4 < 10 else f"{E[m]['model'][z]['mi_epoch']*1e4:.0f}" for z in Z] + [f'{g:.2f}' for g in E[m]['gamma']] + [ci3(c[z]['mi_cross']) for z in Z]
    for k, f in (('p95', lambda x: x), ('hpl50', lambda x: x), ('avail', lambda x: -x)):
        for z in Z:
            s = f"{100*c[z][k]:.1f}" if k == 'avail' else f"{c[z][k]:.2f}" if c[z][k] < 10 else f"{c[z][k]:.1f}"
            r.append(f'\\textbf{{{s}}}' if best(k, f, z) == m else s)
    rows.append(' & '.join(r) + ' \\\\')
open('tables/table_main.tex', 'w').write(r'''\begin{table*}[t]
\caption{Validity Before Calibration and Certified HPL on 40\,000 Test Crossings (O: Outdoor, T: Transition, I: Indoor). The Model Mode Targets $10^{-4}$ per Epoch ($\gamma=1$); the Certified Mode $10^{-3}$ per Crossing and Zone}\label{tab:main}
\centering\scriptsize\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{l|ccc|ccc|ccc|ccc|ccc|ccc}
\hline
 & \multicolumn{3}{c|}{Model mode: epoch} & \multicolumn{3}{c|}{Certified: factor $\gamma_z$} & \multicolumn{3}{c|}{Certified: crossing} & \multicolumn{3}{c|}{95\% error} & \multicolumn{3}{c|}{Certified median} & \multicolumn{3}{c}{Certified avail-}\\
 & \multicolumn{3}{c|}{failures $\times10^{4}$} & \multicolumn{3}{c|}{} & \multicolumn{3}{c|}{failures $\times10^{3}$ (95\% up.)} & \multicolumn{3}{c|}{(m)} & \multicolumn{3}{c|}{HPL (m)} & \multicolumn{3}{c}{ability (\%)}\\
Method & O & T & I & O & T & I & O & T & I & O & T & I & O & T & I & O & T & I\\
\hline
''' + '\n'.join(rows) + r'''
\hline
\end{tabular}
\end{table*}
''')
for m, _ in M: print(m, E[m]['gamma'], [(z, E[m]['cert'][z]['mi_cross'], E[m]['model'][z]['mi_epoch'], E[m]['model'][z]['mi_cross'], round(E[m]['cert'][z]['hpl50'], 3), round(E[m]['cert'][z]['hpl95'], 2), round(E[m]['noportal'][z]['hpl50'], 3)) for z in Z])

# ---------------- ablations and simultaneous faults ----------------
A = [('trace6', 'cert', 'gamma', 'TRACE-FG'), ('trace6_rho0', 'cert', 'gamma', 'without AR(1), $\\rho=0$'), ('trace6_nostore', 'cert', 'gamma', 'without stored bias'),
     ('trace6_norestart', 'cert', 'gamma', 'without second start'), ('trace', 'cert', 'gamma', 'one set of heads (first version)'), ('trace6', 'noportal', 'gamma_noportal', 'without portal hypotheses')]
def fmt_ci(p, n=NT):
    k = round(p * n); lo, hi = cp(k, n); return f'{k} [{1e3*lo:.2f}, {1e3*hi:.2f}]'
rows = []
for m, key, gk, name in A:
    if not os.path.exists(f'results/eval_{m}.json'): continue
    e = json.load(open(f'results/eval_{m}.json')); g = e[gk]; nn = e.get('n_test', NT)
    mk = 'model' if key == 'cert' else 'noportal'
    rows.append(' & '.join([name, '/'.join(f'{x:.2f}' for x in g), fmt_ci(e[key]['cross'], nn), fmt_ci(e['model']['cross'], nn) if key == 'cert' else 'n/a',
                            f"{e[key]['transition']['hpl50']:.2f}", f"{e[key]['indoor']['hpl50']:.2f}"]) + ' \\\\')
P = json.load(open('results/studies.json')).get('pairs', {}) if os.path.exists('results/studies.json') else {}
nm = dict(sat='GNSS', uwb='UWB', ftm='FTM', portal='portal')
prow = []
for f, d in P.items():
    c, mo = d['cert'], d['model']
    prow.append(' & '.join([' + '.join(nm[x] for x in f.split('+')), f"{c['k']}/{c['n']} [{1e3*c['ci'][0]:.1f}, {1e3*c['ci'][1]:.1f}]", f"{mo['k']} [{1e3*mo['ci'][0]:.1f}, {1e3*mo['ci'][1]:.1f}]", f"{d['hpl50'][1]:.2f}"]) + ' \\\\')
open('tables/table_abl.tex', 'w').write(r'''\begin{table}[t]
\caption{Ablations (Top) and Forced Faults (Bottom, 1000 Crossings Each): Failing Crossings $k$, Any Zone, With 95\% Interval of the Rate ($\times10^{-3}$), and Median Certified HPL in m}\label{tab:abl}
\centering\scriptsize\setlength{\tabcolsep}{1.6pt}
\resizebox{\columnwidth}{!}{\begin{tabular}{lccccc}
\hline
Variant & $\gamma_z$ (O/T/I) & Certified, any zone & Model mode & T & I\\
\hline
''' + '\n'.join(rows) + r'''
\hline
\end{tabular}}
\\[4pt]
\begin{tabular}{lccc}
\hline
Forced faults & Certified, $k/n$ & Model mode, $k$ & HPL T\\
\hline
''' + '\n'.join(prow) + r'''
\hline
\end{tabular}
\end{table}
''')
