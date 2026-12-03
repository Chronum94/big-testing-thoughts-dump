# LEGACY: written against an earlier FD-only revision of cbh_proto.py (run(), forces_all with
# B/C variants, standard-force base) that was not preserved. Does not run against ../cbh_proto.py.
# Kept for the record; results are quoted in ../README.md section 4.1.
import sys, numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
from cbh_proto import run, run_history, diis
name = sys.argv[1]
ref = run(name, 1e-9)['std']
E = lambda F: abs(F - ref).max() * Ha / Bohr
def alpha(d, c): return -(d @ c) / (c @ c)
print(f'# {name}  max|F-F_ref| eV/A')
print('## part 1: one-centre (frozen-psi dD/dR) term; lam = best-fit scale of it on top of corr')
for tol in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
    h = run_history(name, tol)
    r = h[-1]
    d = (r['std'] + r['corr'] - ref).ravel(); o = r['onec'].ravel()
    lam = alpha(d, o)
    s = (f'{tol:6.0e} it={len(h):2d} std={E(r["std"]):.4f} +cbh={E(r["std"]+r["corr"]):.4f} '
         f'+cbh+1c={E(r["std"]+r["corr"]+r["onec"]):.4f} +cbh-1c={E(r["std"]+r["corr"]-r["onec"]):.4f} lam={lam:+.2f}')
    # part 2: DIIS force extrapolation from the last k iterates
    for k in (2, 3):
        if len(h) >= k:
            Fd, c = diis(h, 'std', k)
            Fdc, _ = diis(h, 'cbh', k) if False else diis([dict(x, cbh=x['std'] + x['corr']) for x in h], 'cbh', k)
            s += f' | diis{k}={E(Fd):.4f} diis{k}+cbh={E(Fdc):.4f}'
    print(s, flush=True)
