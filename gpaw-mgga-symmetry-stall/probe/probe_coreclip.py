"""Source fix: clip the pseudo-core grids nct_R and tauct_R to >= 0 (rescaled to keep their integrals),
optionally with the vacuum mask (nt < NMIN -> all xc outputs zero). Logs the fine-grid minimum of nt and tau
at the last libxc call.

usage: OMP_NUM_THREADS=1 [SYM=off] [RENORM=0] python probe_coreclip.py XC [NMIN]
RENORM=0 clips without rescaling (default rescales to keep the integral). CLIP=0: no clip (stock).
ECUT: plane-wave cutoff in eV (default 800).
"""
import os
import sys

import numpy as np
from ase.build import molecule

import gpaw.new.density as gd
import gpaw.new.xc as gx
from gpaw import KohnShamConvergenceError
from gpaw.dft import GPAW, PW

XC = sys.argv[1]
NMIN = float(sys.argv[2]) if len(sys.argv) > 2 else None
RENORM = os.environ.get('RENORM', '1') == '1'
CLIP = os.environ.get('CLIP', '1') == '1'
ECUT = int(os.environ.get('ECUT', 800))


def clipped(getter, cache):
    def prop(self):
        fresh = getattr(self, cache) is None
        x = getter(self)
        if fresh:
            d = x.data
            total = d.sum()
            d[d < 0] = 0.0
            if RENORM:
                d *= total / d.sum()
        return x
    return property(prop)


if CLIP:
    gd.Density.nct_R = clipped(gd.Density.nct_R.fget, '_nct_R')
    gd.Density.tauct_R = clipped(gd.Density.tauct_R.fget, '_tauct_R')

cls = next(c for c in gx.MGGAFunctional.__mro__ if '_evaluate_xc_cpu' in c.__dict__)
orig = cls._evaluate_xc_cpu
last = {}


def evaluate(self, args):
    orig(self, args)
    if len(args) != 7:
        return
    e, n, v, sigma, dedsigma, tau, dedtau = args
    last.update(nmin=n[0].min(), nneg=int((n[0] < 0).sum()), tmin=tau[0].min(), tneg=int((tau[0] < 0).sum()))
    if NMIN is not None:
        m = n[0] < NMIN
        e[m] = 0.0; v[0][m] = 0.0; dedsigma[0][m] = 0.0; dedtau[0][m] = 0.0


cls._evaluate_xc_cpu = evaluate
atoms = molecule('CH4')
atoms.center(vacuum=2.0)
atoms.pbc = True
SYM = os.environ.get('SYM', 'default')
atoms.calc = GPAW(mode=PW(ECUT), xc=XC, maxiter=40, txt=None, **({'symmetry': 'off'} if SYM == 'off' else {}))
try:
    res = f'converged E={atoms.get_potential_energy():.6f}'
except KohnShamConvergenceError:
    res = 'NOT converged'
niter = getattr(getattr(atoms.calc.dft, 'scf_loop', None), 'niter', '?')
print(f'{ECUT} eV clip {CLIP} renorm {RENORM} mask {NMIN} {XC.split("+")[0]:14s} sym {SYM}: {res:28s} niter {niter} | fine grid: '
      f'min n {last["nmin"]:.1e} ({last["nneg"]} < 0), min tau {last["tmin"]:.1e} ({last["tneg"]} < 0)', flush=True)
