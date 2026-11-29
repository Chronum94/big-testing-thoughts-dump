"""dE/dtau along a density tail (alpha -> 0+, s large): LAK x vs r2SCAN x.
Prediction from the LAK form: mu_x * n^(1/3) -> const (alpha-term not damped by g_x(s));
r2SCAN: mu_x * n^(1/3) decays like s^(-1/2)."""
import numpy as np
from gpaw.xc.libxc import LibXC

kf = (3 * np.pi**2)**(1 / 3)
for xc in ['MGGA_X_LAK', 'MGGA_X_R2SCAN', 'MGGA_C_LAK', 'MGGA_C_R2SCAN']:
    print(xc)
    for n0 in [1e-4, 1e-6, 1e-8]:
        row = []
        for sr in [1, 3, 10, 30, 100]:
            tunif = 0.3 * (3 * np.pi**2)**(2 / 3) * n0**(5 / 3)
            sigma = (sr * 2 * kf * n0**(4 / 3))**2
            n = np.array([[n0]]); s = np.array([[sigma]]); t = np.array([[1e-3 * tunif + sigma / (8 * n0)]])
            e = np.zeros(1); dn, ds, dt = np.zeros_like(n), np.zeros_like(s), np.zeros_like(t)
            LibXC(xc).calculate(e, n, dn, s, ds, t, dt)
            row.append(dt[0, 0] * n0**(1 / 3))
        print(f'  n={n0:.0e}  mu*n^(1/3) at s=1,3,10,30,100: ' + ' '.join(f'{x:9.5f}' for x in row))
