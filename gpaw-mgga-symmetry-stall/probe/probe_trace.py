"""Locate the LAK 2-cycle in space: snapshot nt, tau, vt, dedtau at every potential update.

usage: OMP_NUM_THREADS=1 python probe_trace.py TAG [MIXER_JSON]
Stock GPAW symmetry. At the end, compares the last iterates: a 2-cycle has
|X_k - X_{k-2}| << |X_k - X_{k-1}|. The flip |X_k - X_{k-1}| is binned by log10(nt).
"""
import json
import sys

import numpy as np
from ase.build import molecule

import gpaw.new.pot_calc as pc
from gpaw import KohnShamConvergenceError
from gpaw.dft import GPAW, PW

tag = sys.argv[1]
mixer = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
SNAP = []
orig = pc.PotentialCalculator.calculate


def calculate(self, density, ibzwfs=None, vHt_x=None):
    out = orig(self, density, ibzwfs, vHt_x)
    pot = out[0]
    SNAP.append({'nt': density.nt_sR.data[0].copy(),
                 'tau': density.taut_sR.data[0].copy(),
                 'vt': pot.vt_sR.data[0].copy(),
                 'dedtau': pot.dedtaut_sR.data[0].copy()})
    del SNAP[:-5]
    return out


pc.PotentialCalculator.calculate = calculate

atoms = molecule('CH4')
atoms.center(vacuum=2.0)
atoms.pbc = True
kw = {} if mixer is None else {'mixer': mixer}
atoms.calc = GPAW(mode=PW(800), xc='MGGA_X_LAK+MGGA_C_LAK', maxiter=40,
                  txt=f'trace_{tag}.txt', **kw)
try:
    atoms.get_potential_energy()
    print(tag, 'converged', flush=True)
except KohnShamConvergenceError:
    print(tag, 'NOT converged', flush=True)

a, b, c = SNAP[-1], SNAP[-2], SNAP[-3]
n = a['nt']
bins = [(1e-1, np.inf), (1e-2, 1e-1), (1e-3, 1e-2), (1e-4, 1e-3), (1e-5, 1e-4), (0, 1e-5)]
for key in ['nt', 'tau', 'vt', 'dedtau']:
    d1 = a[key] - b[key]
    d2 = a[key] - c[key]
    ref = np.abs(a[key]).max()
    print(f'{key:7s} max|X_k-X_k-1|/max|X| {np.abs(d1).max() / ref:.2e}  '
          f'max|X_k-X_k-2|/max|X| {np.abs(d2).max() / ref:.2e}')
    parts = []
    tot = (d1 ** 2).sum()
    for lo, hi in bins:
        m = (n >= lo) & (n < hi)
        parts.append(f'n[{lo:.0e},{hi:.0e}) pts {m.sum():6d} share {(d1[m] ** 2).sum() / tot:5.1%} '
                     f'max {np.abs(d1[m]).max() if m.any() else 0:.1e}')
    print('   ' + '\n   '.join(parts))
i = np.unravel_index(np.abs(a['dedtau'] - b['dedtau']).argmax(), n.shape)
print('worst dedtau flip at grid index', i, 'of', n.shape, 'nt there', n[i], 'tau there', a['tau'][i])
