"""Consistent vacuum mask: where nt < NMIN on the fine grid, set e = v = de/dsigma = de/dtau = 0
(libxc's own density-threshold semantics), instead of GPAW's clip n -> 1e-10.

usage: OMP_NUM_THREADS=1 [SYM=off] [TAUFLOOR=1] python probe_vacuum_mask.py NMIN XC [ECUT] [GPTS]
"""
import os
import sys

import numpy as np
from ase.build import molecule

import gpaw.new.xc as gx
from gpaw import KohnShamConvergenceError
from gpaw.dft import GPAW, PW

NMIN = float(sys.argv[1])
XC = sys.argv[2]
ECUT = int(sys.argv[3]) if len(sys.argv) > 3 else 800
GPTS = int(sys.argv[4]) if len(sys.argv) > 4 else None

cls = next(c for c in gx.MGGAFunctional.__mro__ if '_evaluate_xc_cpu' in c.__dict__)
orig = cls._evaluate_xc_cpu


TAUFLOOR = os.environ.get('TAUFLOOR') == '1'  # tau <- max(tau, tau_W) on the fine grid before libxc


def evaluate(self, args):
    if TAUFLOOR and len(args) == 7:
        n, sigma, tau = args[1], args[3], args[5]
        tau[0] = np.maximum(tau[0], sigma[0] / (8 * np.maximum(n[0], 1e-10)))
    orig(self, args)
    if len(args) == 7:  # MGGA: e, n, v, sigma, dedsigma, tau, dedtau
        e, n, v, sigma, dedsigma, tau, dedtau = args
        m = n[0] < NMIN
        e[m] = 0.0
        v[0][m] = 0.0
        dedsigma[0][m] = 0.0
        dedtau[0][m] = 0.0


cls._evaluate_xc_cpu = evaluate

atoms = molecule('CH4')
atoms.center(vacuum=2.0)
atoms.pbc = True
kw = {'gpts': (GPTS,) * 3} if GPTS else {}
SYM = os.environ.get('SYM', 'default')
if SYM == 'off':
    kw['symmetry'] = 'off'
atoms.calc = GPAW(mode=PW(ECUT), xc=XC, maxiter=40, txt=None, **kw)
try:
    E = atoms.get_potential_energy()
    res = f'converged E={E:.6f}'
except KohnShamConvergenceError:
    res = 'NOT converged'
print(f'mask n<{NMIN:.0e} {XC.split("+")[0]:14s} {ECUT} eV grid {GPTS or "default"} sym {SYM} taufloor {TAUFLOOR}: {res}  '
      f'niter {getattr(getattr(atoms.calc.dft, "scf_loop", None), "niter", "?")}', flush=True)
