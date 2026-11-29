"""Pseudo-cores on the fine grid: for the xc input only, replace the interpolated coarse-grid cores
(PW sphere 2*E_cut) by nct/tauct evaluated directly on the fine grid's PW sphere (~8*E_cut).
Hartree / zero-potential (nt0_g) and the kinetic-energy correction (coarse, valence only) are unchanged.

usage: OMP_NUM_THREADS=1 [FINECORE=0] [SYM=off] [ECUT=800] [MASK=1e-10] [SYSTEM=ch4|dimerAB|dimerA|dimerB|diamond|diamond_vac] [REALSPACE=1] python probe_finecore.py XC
Prints E, iterations, and the fine-grid minimum / negative count of nt and tau at the last xc call.
"""
import os
import sys
import time

import numpy as np
from ase.build import molecule

import gpaw.new.pw.pot_calc as ppc
import gpaw.new.xc as gx
from gpaw import KohnShamConvergenceError
from gpaw.core import PWDesc
from gpaw.dft import GPAW, PW

XC = sys.argv[1]
FINECORE = os.environ.get('FINECORE', '1') == '1'
REALSPACE = os.environ.get('REALSPACE', '0') == '1'  # sample radial splines on the fine grid (O(N))
SYM = os.environ.get('SYM', 'default')
ECUT = int(os.environ.get('ECUT', 800))
MASK = float(os.environ['MASK']) if 'MASK' in os.environ else None
cache = {}
stats = {}


def fine_cores(self, density):
    """(fine-grid core minus interpolated coarse core) for nt and tau, built once."""
    if 'dn' not in cache:
        t0 = time.time()
        fg = self.fine_grid
        pw = PWDesc(ecut=0.99 * fg.ekin_max(), cell=fg.cell, comm=fg.comm)
        atomdist = density.nct_aX.atomdist
        scale = 1.0 / (density.ncomponents % 3)
        out = {}
        for key, make, coarse in [('dn', self.setups.create_pseudo_core_densities, density.nct_R),
                                  ('dt', self.setups.create_pseudo_core_ked, density.tauct_R)]:
            acf = make(fg if REALSPACE else pw, self.relpos_ac, atomdist)
            f = fg.empty()
            acf.to_uniform_grid(out=f, scale=scale)
            c = self.interpolate(coarse)
            out[key] = (f.data - c.data, f.data.min(), c.data.min())
        cache.update(out)
        print(f'fine cores ({"real space" if REALSPACE else "PW sphere"}) built in {time.time() - t0:.1f} s on {fg.size_c} with {pw.shape[0]} G '
              f'(min fine nct {out["dn"][1]:.1e} vs interpolated coarse {out["dn"][2]:.1e}; '
              f'tauct {out["dt"][1]:.1e} vs {out["dt"][2]:.1e})', flush=True)
    return cache['dn'][0], cache['dt'][0]


def _interpolate_and_calculate_xc(self, xc, density):
    nt_sr, nt0_g = self._interpolate_density(density.nt_sR)
    taut_sr = self.interpolate(density.taut_sR) if density.taut_sR is not None else None
    if FINECORE:
        dn, dt = fine_cores(self, density)
        nt_sr.data[:density.ndensities] += dn
        if taut_sr is not None:
            taut_sr.data[:density.ndensities] += dt
    stats.update(nmin=nt_sr.data[0].min(), nneg=int((nt_sr.data[0] < 0).sum()),
                 tmin=taut_sr.data[0].min() if taut_sr is not None else np.nan,
                 tneg=int((taut_sr.data[0] < 0).sum()) if taut_sr is not None else -1)
    e_xc, vxct_sr, dedtaut_sr = xc.calculate(nt_sr, taut_sr)
    return nt_sr, nt0_g, taut_sr, e_xc, vxct_sr, dedtaut_sr


ppc.PlaneWavePotentialCalculator._interpolate_and_calculate_xc = _interpolate_and_calculate_xc

if MASK is not None:
    cls = next(c for c in gx.MGGAFunctional.__mro__ if '_evaluate_xc_cpu' in c.__dict__)
    orig = cls._evaluate_xc_cpu

    def evaluate(self, args):
        orig(self, args)
        if len(args) == 7:
            e, n, v, sigma, dedsigma, tau, dedtau = args
            m = n[0] < MASK
            e[m] = 0.0; v[0][m] = 0.0; dedsigma[0][m] = 0.0; dedtau[0][m] = 0.0

    cls._evaluate_xc_cpu = evaluate

SYSTEM = os.environ.get('SYSTEM', 'ch4')  # ch4 | ch4_shift | benzene | dimerAB | dimerA | dimerB | diamond | diamond_vac
kw = {'symmetry': 'off'} if SYM == 'off' else {}
if SYSTEM == 'ch4':
    atoms = molecule('CH4')
    atoms.center(vacuum=2.0)
elif SYSTEM == 'ch4_shift':  # SHIFT = fraction of the coarse grid spacing along x (cell unchanged)
    atoms = molecule('CH4')
    atoms.center(vacuum=2.0)
    h = atoms.cell[0, 0] / {500: 28, 800: 35}[ECUT]
    atoms.positions[:, 0] += float(os.environ['SHIFT']) * h
elif SYSTEM == 'benzene':  # ROT = 0 | z30 | generic; fixed 11 A cube, centred
    atoms = molecule('C6H6')
    rot = os.environ.get('ROT', '0')
    if rot == 'z30':
        atoms.rotate(30, 'z')
    elif rot == 'generic':
        atoms.euler_rotate(37, 23, 11)
    atoms.cell = [11.0, 11.0, 11.0]
    atoms.center()
elif SYSTEM.startswith('dimer'):
    from ase.data.s22 import create_s22_system
    atoms = create_s22_system('Methane_dimer')
    atoms.center(vacuum=3.0)
    if SYSTEM == 'dimerA':
        del atoms[5:]
    if SYSTEM == 'dimerB':
        del atoms[:5]
else:
    from ase.build import bulk
    atoms = bulk('C', 'diamond', a=3.567, cubic=True)
    if SYSTEM == 'diamond_vac':
        del atoms[0]
    kw = dict(kpts={'size': (3, 3, 3), 'gamma': True}, occupations={'name': 'fermi-dirac', 'width': 0.05},
              symmetry={'point_group': False, 'time_reversal': True})
atoms.pbc = True
atoms.calc = GPAW(mode=PW(ECUT), xc=XC, maxiter=100, txt=None, **kw)
t0 = time.time()
try:
    res = f'converged E={atoms.get_potential_energy():.6f}'
except KohnShamConvergenceError:
    res = 'NOT converged'
niter = getattr(getattr(atoms.calc.dft, 'scf_loop', None), 'niter', '?')
name = XC.split('+')[0]
tag = SYSTEM + (f" s={os.environ['SHIFT']}" if SYSTEM == 'ch4_shift' else f" {os.environ.get('ROT', '0')}" if SYSTEM == 'benzene' else '')
print(f'{tag:18s} {ECUT} eV finecore {int(FINECORE)}{"rs" if REALSPACE else ""} mask {MASK} sym {SYM:7s} {name:14s}: {res:28s} '
      f'niter {niter} ({time.time() - t0:.0f} s) | fine grid min n {stats["nmin"]:.1e} ({stats["nneg"]} < 0), '
      f'min tau {stats["tmin"]:.1e} ({stats["tneg"]} < 0)', flush=True)
