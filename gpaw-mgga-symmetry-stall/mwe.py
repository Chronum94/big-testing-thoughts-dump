"""MWE: meta-GGA SCF stalls under point-group symmetrization in GPAW's new code (PW mode).

Symmetric CH4 (24 point-group operations), 2 A of vacuum, PW 800 eV, all other settings GPAW
defaults. With LAK (and TPSS) the eigenstate residual never reaches the default criterion
on this grid; with symmetry='off' the same calculation converges. r2SCAN is the control.

Run (serial is enough):  OMP_NUM_THREADS=1 python mwe.py
"""
import time

from ase.build import molecule
from gpaw import KohnShamConvergenceError
from gpaw.dft import GPAW, PW

CASES = [('MGGA_X_LAK+MGGA_C_LAK', 'default'),
         ('MGGA_X_LAK+MGGA_C_LAK', 'off'),
         ('MGGA_X_R2SCAN+MGGA_C_R2SCAN', 'default'),
         ('TPSS', 'default'),
         ('TPSS', 'off')]

for xc, sym in CASES:
    atoms = molecule('CH4')
    atoms.center(vacuum=2.0)
    atoms.pbc = True
    kw = {} if sym == 'default' else {'symmetry': 'off'}
    tag = f"{xc.split('+')[0]}_sym-{sym}"
    atoms.calc = GPAW(mode=PW(800), xc=xc, maxiter=40, txt=f'{tag}.txt', **kw)
    t = time.time()
    try:
        atoms.get_potential_energy()
        result = 'converged'
    except KohnShamConvergenceError:
        result = 'NOT converged in 40 iterations'
    except Exception as e:  # report and continue with the next case
        result = f'{type(e).__name__}: {e}'.splitlines()[0][:80]
    last = [l for l in open(f'{tag}.txt') if l.startswith('|iter:')][-1].split('|')
    print(f'{tag:38s} {result:32s} last iter: energy {last[3].strip():>13s} '
          f'eigst {last[4].strip():>6s} dens {last[5].strip():>6s}  ({time.time() - t:.0f} s)', flush=True)
