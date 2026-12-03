"""Practical test: SCF with GPAW's normal criteria (PW, default PPCG eigensolver).
Errors vs truth (1e-9/1e-12) and vs the usual 1e-6/1e-8 run.  usage: CBH_MODE=pw python -I practical.py so2
"""
import sys, time
import numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import cbh_proto as cp

name = sys.argv[1] if __name__ == '__main__' else None
eV = Ha / Bohr


def scf(dens_tol, eig_tol):
    atoms, kw = cp.system(name)
    calc = cp.GPAW(xc='PBE', txt=None, **kw,
                   convergence={'density': dens_tol, 'eigenstates': eig_tol, 'energy': np.inf})
    calc.create_new_calculation(atoms)
    t = time.time()
    n = sum(1 for _ in calc.dft.iconverge())
    t = time.time() - t
    o = cp.forces_all(calc.dft, extras=False)
    return n, t, o['std'], o['B'] + o['corr']


if __name__ == '__main__':
    _, _, truth, _ = scf(1e-9, 1e-12)
    n6, t6, F6, _ = scf(1e-6, 1e-8)
    mx = lambda F, R: abs(F - R).max() * eV
    print(f'# {name}: |F|max={abs(truth).max()*eV:.3f} eV/A.  baseline 1e-6/1e-8: {n6} it, {t6:.1f} s, '
          f'max err vs truth {mx(F6, truth)*1e3:.2f} meV/A')
    print(f'{"dens/eig":>10} {"it":>3} {"time":>6} | {"vs truth: std":>14} {"CBH":>8} | {"vs 1e-6: std":>13} {"CBH":>8}   (meV/A)')
    for dt in [1e-5, 1e-4, 1e-3]:
        n, t, Fs, Fc = scf(dt, 1e-8)
        print(f'{dt:.0e}/1e-8 {n:3d} {t:6.1f} | {mx(Fs, truth)*1e3:14.2f} {mx(Fc, truth)*1e3:8.2f} | '
              f'{mx(Fs, F6)*1e3:13.2f} {mx(Fc, F6)*1e3:8.2f}', flush=True)
