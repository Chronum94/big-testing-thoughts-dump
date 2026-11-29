"""Radial test of core apodization: carbon PBE setup nct(r), tauct(r).

Band-limit each to G_c (the core plane-wave sphere, 2*E_cut) with different windows A(G) and back-transform:
  f_A(r) = 1/(2 pi^2) int_0^Gc F(G) A(G) j0(G r) G^2 dG,  F(G) = 4 pi int f(r) j0(G r) r^2 dr.
Reports the most negative tail value (ringing), the largest change inside r < 1.5 bohr, and the change
in the integral. Continuous radial transforms; the periodic grid adds aliasing on top of this.

usage: python core_apodization.py [ECUT_eV=800]
"""
import sys

import numpy as np
from gpaw.setup_data import SetupData

ECUT = float(sys.argv[1]) if len(sys.argv) > 1 else 800.0
Gc = np.sqrt(2 * 2 * ECUT / 27.211386)  # core sphere: G^2/2 <= 2*E_cut (Ha)
s = SetupData('C', 'PBE', 'paw')
r = s.rgd.r_g
dr = s.rgd.dr_g
G = np.linspace(0, Gc, 4000)
x = G / Gc
windows = {
    'sharp': np.ones_like(x),
    'Hann': np.cos(np.pi * x / 2)**2,
    'Fejer-3D (ball autocorr.)': (1 - x)**2 * (1 + x / 2),
    'Gaussian G0=Gc/4': np.exp(-(G / (Gc / 4))**2),
}
rr = np.linspace(1e-4, 15, 3000)


def j0(z):
    return np.sinc(z / np.pi)


print(f'E_cut {ECUT:.0f} eV -> core sphere G_c = {Gc:.2f} bohr^-1')
for name, f in [('nct', s.nct_g), ('tauct', s.tauct_g)]:
    F = 4 * np.pi * (j0(np.outer(G, r)) * (f * r**2 * dr)).sum(1)
    f0 = np.interp(rr, r, f)
    total = 4 * np.pi * (f * r**2 * dr).sum()
    print(f'{name}: max {f.max():.3e}, integral {total:.4f}, |F(Gc)|/F(0) {abs(F[-1]) / abs(F[0]):.1e}')
    for wname, A in windows.items():
        fa = (j0(np.outer(rr, G)) * (F * A * G**2)).sum(1) * (G[1] - G[0]) / (2 * np.pi**2)
        inner = rr < 1.5
        tail = rr > 1.5
        dint = 4 * np.pi * np.trapezoid(fa * rr**2, rr) - total
        print(f'  {wname:26s} min tail {fa[tail].min(): .2e}  max|change| r<1.5 {np.abs(fa - f0)[inner].max():.2e} '
              f'({np.abs(fa - f0)[inner].max() / f.max():.1%} of max)  d(integral) {dint: .1e}')
