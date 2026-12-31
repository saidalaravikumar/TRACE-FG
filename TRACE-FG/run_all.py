"""TRACE-FG: reproduce every table and figure of the paper from the simulator.

Run from this folder:  python3 run_all.py
Requirements: Python 3.10 or later, torch, numpy, scipy, matplotlib. CPU only, float64.
Environment variable NP sets the number of worker processes (default 8).
The full run simulates more than 300 000 crossings and takes many hours.

Order of the steps:
 1. train.py (nominal, nll, static, meas, trace) and train_bound.py trace6: trained networks in results/head_*.pt
 2. evaluate.py: calibration on 20 000 and test on 40 000 crossings per method (Table VI);
    ablations on 10 000 + 10 000 crossings (Table VII)
 3. bounding.py (Fig. 3), studies.py, extras.py, spoof.py, lin_v7.py, studies_v7.py (Table VIII),
    monitor_v7.py (Table IX), runtime_v7.py
 4. audit_math.py, audit_raw.py: numerical checks of the theory (Appendix III)
 5. export_figs.py, make_table.py, py_figs.py: figure data in figure_data/, LaTeX tables in tables/,
    figures in figures/

Method names: trace6 = TRACE-FG, nll = likelihood, nominal = Gaussian solution separation,
robust / cauchy = Huber / Cauchy factor graphs, nll_rho0 = likelihood with rho = 0,
static6 / meas6 = static and range bounds, trace6_rho0 / trace6_nostore / trace6_norestart = ablations.
"""
import os, subprocess, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
for d in ('results', 'tables', 'figure_data', 'figures'):
    os.makedirs(d, exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', NP=os.environ.get('NP', '8'))


def run(*args, log=None):
    """Run one script with its arguments; its output goes to results/<log>.log."""
    log = log or args[0].replace('.py', '')
    print('running', ' '.join(args), flush=True)
    with open(f'results/{log}.log', 'w') as f:
        subprocess.run([sys.executable, '-u', *args], check=True, stdout=f, stderr=subprocess.STDOUT, env=env)


# 1. Training
for m in ('nominal', 'nll', 'static', 'meas', 'trace'):
    run('train.py', m, log=f'train_{m}')
run('train_bound.py', 'trace6', '4', '300', log='train_trace6')

# 2. Calibration, certification and test
for m in ('trace6', 'nll', 'nominal', 'static6', 'meas6', 'robust', 'cauchy', 'nll_rho0'):
    run('evaluate.py', m, '20000', '40000', log=f'eval_{m}')
for m in ('trace6_rho0', 'trace6_nostore', 'trace6_norestart'):
    run('evaluate.py', m, '10000', '10000', log=f'eval_{m}')

# 3. Studies
run('bounding.py')
run('studies.py', 'pairs', 'lin', 'pdr')
run('extras.py')
run('spoof.py')
run('lin_v7.py')
run('studies_v7.py', 'E1', 'E2', 'E3', 'E4')
run('monitor_v7.py')
run('runtime_v7.py')

# 4. Numerical checks of the theory
run('audit_math.py')
run('audit_raw.py')

# 5. Figures and tables
run('export_figs.py')
run('make_table.py')
run('py_figs.py')
print('done: tables/, figures/ and results/')
