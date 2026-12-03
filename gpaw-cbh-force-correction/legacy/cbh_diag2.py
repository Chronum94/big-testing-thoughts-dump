# LEGACY: written against an earlier FD-only revision of cbh_proto.py (run(), forces_all with
# B/C variants, standard-force base) that was not preserved. Does not run against ../cbh_proto.py.
# Kept for the record; results are quoted in ../README.md section 4.1.
import sys, numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
from cbh_proto import run
name = sys.argv[1]
ref = run(name, 1e-9)['std']
keys = ['corr', 'corr_eps', 'corr_epsinv']
print(f'# {name}: err = max|F-F_ref| eV/A; alpha = best-fit scale (1 = exact)')
for tol in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
    r = run(name, tol)
    d = (r['std'] - ref).ravel()
    s = f'{tol:6.0e} std={abs(d).max()*Ha/Bohr:.4f}'
    for k in keys:
        c = r[k].ravel()
        s += f' | {k}: {abs(d+c).max()*Ha/Bohr:.4f} a={-(d@c)/(c@c):+.2f}'
    print(s, flush=True)
