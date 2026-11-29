"""Do the fine-grid points that drive the dE/dtau flip have alpha changing sign each iteration?

Stock symmetry, MWE system. Records n, sigma, tau, dedtau on the fine grid at every xc call,
then looks at the last two iterates of the 2-cycle.
"""
import sys

import numpy as np
from ase.build import molecule

import gpaw.new.xc as gx
from gpaw import KohnShamConvergenceError
from gpaw.dft import GPAW, PW

XC = sys.argv[1] if len(sys.argv) > 1 else 'MGGA_X_LAK+MGGA_C_LAK'
SNAP = []
orig = gx.MGGAFunctional.calculate
CF = 0.3 * (3 * np.pi**2)**(2 / 3)


def calculate(self, nt_sr, taut_sr=None):
    e, v, dedtau = orig(self, nt_sr, taut_sr)
    _, sigma_xr = gx.gradient_and_sigma(self.grad_v, nt_sr)
    SNAP.append({'n': np.asarray(nt_sr.data[0]).copy(), 'sig': np.asarray(sigma_xr.data[0]).copy(),
                 'tau': np.asarray(taut_sr.data[0]).copy(), 'mu': np.asarray(dedtau.data[0]).copy()})
    del SNAP[:-3]
    return e, v, dedtau


gx.MGGAFunctional.calculate = calculate

atoms = molecule('CH4')
atoms.center(vacuum=2.0)
atoms.pbc = True
SYM = sys.argv[2] if len(sys.argv) > 2 else 'default'
atoms.calc = GPAW(mode=PW(800), xc=XC, maxiter=30, txt=f'alpha_flip_{XC.split("+")[0]}_{SYM}.txt',
                  **({} if SYM == 'default' else {'symmetry': 'off'}))
try:
    atoms.get_potential_energy()
except KohnShamConvergenceError:
    pass


def alpha(s):
    n = np.maximum(s['n'], 1e-10)  # GPAW clips n, not sigma or tau
    return (s['tau'] - s['sig'] / (8 * n)) / (CF * n**(5 / 3)), n


a, b = SNAP[-1], SNAP[-2]
aa, na = alpha(a)
ab, _ = alpha(b)
dmu2 = (a['mu'] - b['mu'])**2
flip = np.sign(aa) != np.sign(ab)
neg = a['n'] < 0
kf = (3 * np.pi**2 * na)**(1 / 3)
s_red = np.sqrt(np.abs(a['sig'])) / (2 * kf * na)
print(f'fine grid {a["n"].shape}, {a["n"].size} points')
print(f'points with n < 0: {neg.sum()}  share of |d mu|^2: {dmu2[neg].sum() / dmu2.sum():.1%}')
print(f'points where sign(alpha) flips between the two iterates: {flip.sum()}  '
      f'share of |d mu|^2: {dmu2[flip].sum() / dmu2.sum():.1%}')
for lo, hi in [(-np.inf, 0), (0, 1e-8), (1e-8, 1e-6), (1e-6, 1e-4), (1e-4, np.inf)]:
    m = (a['n'] >= lo) & (a['n'] < hi)
    print(f'  n in [{lo:.0e},{hi:.0e}): pts {m.sum():7d}  alpha-sign flips {(flip & m).sum():6d}  '
          f'share of |d mu|^2 {dmu2[m].sum() / dmu2.sum():6.1%}')
top = np.argsort(dmu2.ravel())[::-1][:12]
print('top |d mu| points: n, s, alpha(k-1), alpha(k), mu(k-1), mu(k)')
for i in top:
    j = np.unravel_index(i, a['n'].shape)
    print(f'  {str(j):16s} n {a["n"][j]: .2e}  s {s_red[j]:8.2e}  alpha {ab[j]: .2e} -> {aa[j]: .2e}  '
          f'mu {b["mu"][j]: .3f} -> {a["mu"][j]: .3f}')

j = (35, 0, 0)
print(f"s at {j}: {s_red[j]:.2e}  sigma {a['sig'][j]:.2e}")
print(f'at {j}: n {b["n"][j]: .2e} -> {a["n"][j]: .2e}  tau {b["tau"][j]: .2e} -> {a["tau"][j]: .2e}  '
      f'mu {b["mu"][j]: .3f} -> {a["mu"][j]: .3f}')
print(f'min mu {a["mu"].min():.2f} / {b["mu"].min():.2f}; points with tau < 0: {(a["tau"] < 0).sum()} / {(b["tau"] < 0).sum()}; '
      f'points with 1 + mu < 0: {(a["mu"] < -1).sum()} / {(b["mu"] < -1).sum()}')
