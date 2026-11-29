"""Where does negative nt come from? Log min(nt) and min(tau) at each stage of the density build.

usage: OMP_NUM_THREADS=1 python probe_negative_n.py XC [off]
Stages: valence sum_n f|psi|^2 on the coarse grid, + pseudo-core nct, after symmetrization,
after mixing (input to the potential), and on the fine grid (input to libxc).
"""
import sys

import numpy as np
from ase.build import molecule

import gpaw.new.density as gd
import gpaw.new.pot_calc as pc
import gpaw.new.xc as gx
from gpaw.dft import GPAW, PW

XC = sys.argv[1]
SYM = sys.argv[2] if len(sys.argv) > 2 else 'default'
LOG = {}


def note(stage, x):
    x = np.asarray(x)
    LOG.setdefault(stage, []).append((x.min(), int((x < 0).sum()), x.size))


def update(self, ibzwfs, ked=False):
    ibzwfs.calculate_density(self.nt_sR, self.D_asii)
    note('nt valence (coarse)', self.nt_sR.data[0])
    note('nct pseudo-core (coarse)', self.nct_R.data)
    self.nt_sR.data[:self.ndensities] += self.nct_R.data
    note('nt valence + core (coarse)', self.nt_sR.data[0])
    ibzwfs.normalize_density(self)
    if ked:
        self.update_ked(ibzwfs, symmetrize=False)
        note('tauct pseudo-core (coarse)', self.tauct_R.data)
        note('tau valence (coarse)', self.taut_sR.data[0] - self.tauct_R.data)
    self.symmetrize(ibzwfs.ibz.symmetries)
    note('nt after symmetrize (coarse)', self.nt_sR.data[0])


orig_pot = pc.PotentialCalculator.calculate


def pot(self, density, ibzwfs=None, vHt_x=None):
    note('nt after mixing (coarse)', density.nt_sR.data[0])
    return orig_pot(self, density, ibzwfs, vHt_x)


orig_mgga = gx.MGGAFunctional.calculate


def mgga(self, nt_sr, taut_sr=None):
    note('nt to libxc (fine)', nt_sr.data[0])
    note('tau to libxc (fine)', taut_sr.data[0])
    return orig_mgga(self, nt_sr, taut_sr)


gd.Density.update = update
pc.PotentialCalculator.calculate = pot
gx.MGGAFunctional.calculate = mgga

atoms = molecule('CH4')
atoms.center(vacuum=2.0)
atoms.pbc = True
atoms.calc = GPAW(mode=PW(800), xc=XC, maxiter=40, txt=None,
                  **({} if SYM == 'default' else {'symmetry': 'off'}))
try:
    atoms.get_potential_energy()
except Exception as e:  # the LAK + symmetry case does not converge; we only want the logs
    print('SCF:', type(e).__name__)
print(f'{XC}, symmetry {SYM}: last SCF iteration')
for stage, rows in LOG.items():
    mn, nneg, size = rows[-1]
    print(f'  {stage:30s} min {mn: .2e}   negative points {nneg:6d} / {size}')
