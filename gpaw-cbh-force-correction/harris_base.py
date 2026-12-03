"""Std vs Harris base (B: rho_out, V_in), each with/without rigid CBH. usage: CBH_MODE=pw python -I harris_base.py si8"""
import sys
import numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import cbh_proto as cp

name = sys.argv[1]
ref, _ = cp.reference(name)
eV = Ha / Bohr
mx = lambda d: abs(d).max() * eV
rms = lambda d: np.sqrt((d**2).mean()) * eV
fit = lambda d, c: -(d.ravel() @ c.ravel()) / (c.ravel() @ c.ravel())
print(f'# {cp.MODE} {name}: max / rms error eV/A ; alpha = best-fit scale of corr (1 = theory)')
for psi_conv in (False, True):
    print(f'## psi {"converged in V_in" if psi_conv else "as SCF left them"}')
    for tol in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
        calc, hist = cp.run_history(name, tol)
        if psi_conv:
            cp.converge_psi(calc.dft)
        o = cp.forces_all(calc.dft, extras=False)
        S, B, c = o['std'] - ref, o['B'] - ref, o['corr']
        print(f'{tol:6.0e} |R|={np.linalg.norm(o["R"]):.1e}  '
              f'std {mx(S):.4f}/{rms(S):.4f}  std+c {mx(S+c):.4f}/{rms(S+c):.4f} a={fit(S,c):+.2f}  |  '
              f'B {mx(B):.4f}/{rms(B):.4f}  B+c {mx(B+c):.4f}/{rms(B+c):.4f} a={fit(B,c):+.2f}', flush=True)
