"""libxc outputs at the cell-edge input (n clipped to 1e-10, sigma ~ 1e-32) for candidate tau
patches: tau as GPAW passes it (< 0), tau clipped to tau_W (alpha = 0), tau floored at 1e-7."""
import numpy as np
from gpaw.xc.libxc import LibXC

taus = {'tau = -4.3e-5 (as passed)': -4.3e-5,
        'tau = tau_W (alpha = 0)': 1e-32 / 8e-10 + 1e-40,
        'tau = 1e-7 (floor)': 1e-7}
for xc in ['MGGA_X_LAK+MGGA_C_LAK', 'MGGA_X_R2SCAN+MGGA_C_R2SCAN']:
    print(xc)
    for label, t0 in taus.items():
        n = np.array([[1e-10]]); s = np.array([[1e-32]]); t = np.array([[t0]])
        e = np.zeros(1)
        dn, ds, dt = np.zeros_like(n), np.zeros_like(s), np.zeros_like(t)
        LibXC(xc).calculate(e, n, dn, s, ds, t, dt)
        print(f'  {label:27s} de/dtau {dt[0, 0]:9.3f}  de/dn {dn[0, 0]:7.3f}  de/dsigma {ds[0, 0]:10.3e}')
