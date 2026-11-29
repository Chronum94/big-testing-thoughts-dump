"""Which symmetrized object (nt, tau, D_asii) causes the LAK CH4 SCF 2-cycle?

usage: OMP_NUM_THREADS=1 python probe_sym.py CASE   (CASE: comma list from nt,tau,D, or 'none')
Same system as the MWE: CH4, 2 A vacuum, PW 800 eV, 35^3 grid, GPAW defaults.
Each iteration also logs ||x - S x|| / ||x|| for the wavefunction-derived nt and tau before
they are symmetrized (S = projection onto the 24-op symmetric subspace).
"""
import sys

import numpy as np
from ase.build import molecule

import gpaw.new.density as gd
from gpaw import KohnShamConvergenceError
from gpaw.dft import GPAW, PW

case = sys.argv[1]
FLAGS = set() if case == 'none' else set(case.split(','))
LOG = open(f'probe_{case.replace(",", "+")}.asym', 'w')


def asym(arr, rot, tr):
    x = arr.copy()
    x.symmetrize(rot, tr)
    a, b = arr.data[0], x.data[0]
    return np.linalg.norm(a - b) / np.linalg.norm(a)


orig_update_ked = gd.Density.update_ked


def update_ked(self, ibzwfs, symmetrize=True):
    orig_update_ked(self, ibzwfs, symmetrize=False)
    if symmetrize:
        s = ibzwfs.ibz.symmetries
        LOG.write(f'init tau {asym(self.taut_sR, s.rotation_scc, s.translation_sc):.3e}\n')
        if 'tau' in FLAGS:
            self.taut_sR.symmetrize(s.rotation_scc, s.translation_sc)


def symmetrize(self, symmetries):
    rot, tr = symmetries.rotation_scc, symmetries.translation_sc
    LOG.write(f'nt {asym(self.nt_sR, rot, tr):.3e} tau {asym(self.taut_sR, rot, tr):.3e}\n')
    LOG.flush()
    if 'nt' in FLAGS:
        self.nt_sR.symmetrize(rot, tr)
    if 'tau' in FLAGS:
        self.taut_sR.symmetrize(rot, tr)
    if 'D' in FLAGS:
        D_asii = self.D_asii.gather(broadcast=True, copy=True)
        if self.symplan is None:
            self.symplan = gd.SymmetrizationPlan(symmetries, self.l_aj)
        self.symplan.apply_distributed(D_asii, self.D_asii)


gd.Density.update_ked = update_ked
gd.Density.symmetrize = symmetrize

atoms = molecule('CH4')
atoms.center(vacuum=2.0)
atoms.pbc = True
atoms.calc = GPAW(mode=PW(800), xc='MGGA_X_LAK+MGGA_C_LAK', maxiter=40,
                  txt=f'probe_{case.replace(",", "+")}.txt')
try:
    atoms.get_potential_energy()
    res = 'converged'
except KohnShamConvergenceError:
    res = 'NOT converged'
print(case, res, flush=True)
