"""Candidate fixes for the LAK vacuum tau 2-cycle (stock symmetry, MWE system).

usage: OMP_NUM_THREADS=1 python probe_fix.py CASE [XC]
  tauclip   clip taut >= 1e-7 after every density update (scf.py does it only before the loop)
  cutN      zero dedtau (fine grid) where nt < 1e-N
  stock     no patch
env: ECUT (default 800), GPTS (cubic grid, default GPAW's)
"""
import os
import sys

import numpy as np
from ase.build import molecule

import gpaw.new.density as gd
import gpaw.new.xc as gx
from gpaw import KohnShamConvergenceError
from gpaw.dft import GPAW, PW

case = sys.argv[1]
xc = sys.argv[2] if len(sys.argv) > 2 else 'MGGA_X_LAK+MGGA_C_LAK'

if case == 'tauclip':
    orig_update = gd.Density.update

    def update(self, ibzwfs, ked=False):
        orig_update(self, ibzwfs, ked)
        if self.taut_sR is not None:
            self.taut_sR.data[self.taut_sR.data < 1e-7] = 1e-7

    gd.Density.update = update
elif case.startswith('cut'):
    thr = 10.0 ** -int(case[3:])
    orig_calc = gx.MGGAFunctional.calculate

    def calculate(self, nt_sr, taut_sr=None):
        e, vxct_sr, dedtaut_sr = orig_calc(self, nt_sr, taut_sr)
        dedtaut_sr.data[np.asarray(nt_sr.data) < thr] = 0.0
        return e, vxct_sr, dedtaut_sr

    gx.MGGAFunctional.calculate = calculate

atoms = molecule('CH4')
atoms.center(vacuum=2.0)
atoms.pbc = True
ecut = int(os.environ.get('ECUT', 800))
gkw = {'gpts': (int(os.environ['GPTS']),) * 3} if 'GPTS' in os.environ else {}
tag = f'fix_{case}_{xc.split("+")[0]}_{ecut}' + (f'_g{os.environ["GPTS"]}' if gkw else '')
atoms.calc = GPAW(mode=PW(ecut), xc=xc, maxiter=40, txt=f'{tag}.txt', **gkw)
try:
    e = atoms.get_potential_energy()
    res = f'converged E={e:.6f}'
except KohnShamConvergenceError:
    res = 'NOT converged'
it = [l for l in open(f'{tag}.txt') if l.startswith('|iter:')]
print(f'{tag:28s} {res:26s} niter {len(it)}  last: {it[-1].strip()}', flush=True)
