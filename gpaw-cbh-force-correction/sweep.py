"""Grid over (density tol, eigenstates tol): iterations, max force error vs truth (meV/A) for std and Harris+rigid CBH.
usage: CBH_MODE=pw python -I sweep.py so2"""
import sys
import numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import cbh_proto as cp
from practical import scf  # noqa  (re-uses the same SCF helper)
import practical
practical.name = sys.argv[1]
eV = Ha / Bohr
mx = lambda F, R: abs(F - R).max() * eV * 1e3
_, _, truth, _ = scf(1e-9, 1e-12)
n6, _, F6, _ = scf(1e-6, 1e-8)
print(f'# {practical.name}: baseline 1e-6/1e-8 = {n6} it, err {mx(F6, truth):.2f} meV/A.  cells: iterations  std-err  CBH-err (meV/A)')
dens = [1e-2, 3e-3, 1e-3, 1e-4]
print('eig\\dens ' + ''.join(f'{d:>22.0e}' for d in dens))
for e in [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, np.inf]:
    row = f'{e:8.0e} '
    for d in dens:
        n, _, Fs, Fc = scf(d, e)
        row += f'   {n:3d} {mx(Fs, truth):7.2f} {mx(Fc, truth):7.2f}'
    print(row, flush=True)
