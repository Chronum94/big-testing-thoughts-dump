# LEGACY: written against an earlier FD-only revision of cbh_proto.py (run(), forces_all with
# B/C variants, standard-force base) that was not preserved. Does not run against ../cbh_proto.py.
# Kept for the record; results are quoted in ../README.md section 4.1.
import sys, numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
from cbh_proto import run
name = sys.argv[1]
r0 = run(name, 1e-9)
ref = r0['std']
print('ref self-check (eV/A): |std-B|', abs(r0['B_rho_out']-ref).max()*Ha/Bohr,
      '|std-C|', abs(r0['C_all_out']-ref).max()*Ha/Bohr, '|corr|', abs(r0['corr']).max()*Ha/Bohr)
r1 = run(name, 1e-9)
print('ref reproducibility', abs(r1['std']-ref).max()*Ha/Bohr)
for tol in [1e-3, 1e-4, 1e-5, 1e-6]:
    r = run(name, tol)
    for k in ['std', 'C_all_out']:
        d = (r[k] - ref).ravel(); c = r['corr'].ravel()
        alpha = -(d @ c) / (c @ c)
        print(f'{tol:6.0e} {k:10s} err={abs(d).max()*Ha/Bohr:.4f} err+c={abs(d+c).max()*Ha/Bohr:.4f} '
              f'err-c={abs(d-c).max()*Ha/Bohr:.4f} alpha_fit={alpha:+.2f}', flush=True)
