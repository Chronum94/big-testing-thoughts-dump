"""Where does TPSS blow up? Per xc call: max |dE/dtau|, the (n, s, alpha, tau) there, and the number of
fine-grid points with 1 + mu < 0. Optional vacuum mask (n < NMIN -> all outputs zero).

usage: OMP_NUM_THREADS=1 [SYM=off] python probe_tpss.py XC [NMIN]
"""
import os
import sys

import numpy as np
from ase.build import molecule

import gpaw.new.xc as gx
from gpaw.dft import GPAW, PW

XC = sys.argv[1]
NMIN = float(sys.argv[2]) if len(sys.argv) > 2 else None
CF = 0.3 * (3 * np.pi**2)**(2 / 3)
KF = (3 * np.pi**2)**(1 / 3)
cls = next(c for c in gx.MGGAFunctional.__mro__ if '_evaluate_xc_cpu' in c.__dict__)
orig = cls._evaluate_xc_cpu
calls = []


def evaluate(self, args):
    orig(self, args)
    if len(args) != 7:
        return
    e, n, v, sigma, dedsigma, tau, dedtau = args
    if NMIN is not None:
        m = n[0] < NMIN
        e[m] = 0.0; v[0][m] = 0.0; dedsigma[0][m] = 0.0; dedtau[0][m] = 0.0
    mu = dedtau[0]
    i = np.unravel_index(np.nanargmax(np.abs(mu)), mu.shape)
    nn = max(n[0][i], 1e-10)
    s = np.sqrt(abs(sigma[0][i])) / (2 * KF * nn**(4 / 3))
    a = (tau[0][i] - sigma[0][i] / (8 * nn)) / (CF * nn**(5 / 3))
    calls.append(f'call {len(calls):3d}: max|mu| {abs(mu[i]):9.3e} (mu {mu[i]: .3e}) at n {n[0][i]: .2e} '
                 f's {s:.2e} alpha {a: .2e} tau {tau[0][i]: .2e} | 1+mu<0 at {(mu < -1).sum()} pts, '
                 f'nan {np.isnan(mu).sum()}')


cls._evaluate_xc_cpu = evaluate
atoms = molecule('CH4')
atoms.center(vacuum=2.0)
atoms.pbc = True
kw = {'symmetry': 'off'} if os.environ.get('SYM') == 'off' else {}
atoms.calc = GPAW(mode=PW(800), xc=XC, maxiter=15, txt=f'tpss_{XC.split("+")[0]}_{NMIN}.txt', **kw)
try:
    atoms.get_potential_energy()
except Exception as err:
    print('SCF:', type(err).__name__)
print(f'{XC} mask {NMIN} sym {os.environ.get("SYM", "default")}')
print('\n'.join(calls[:16]))
