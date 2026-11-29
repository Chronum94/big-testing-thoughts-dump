"""libxc dE/dtau for the inputs GPAW passes at the cell-edge points: n clipped to 1e-10,
sigma ~ 0 (symmetry), tau from the two iterates of the LAK 2-cycle."""
import numpy as np
from gpaw.xc.libxc import LibXC

n = np.array([[1e-10, 1e-10]])
s = np.array([[1e-31, 1e-31]])
t = np.array([[-4.3e-5, 1.8e-4]])
for xc in ['MGGA_X_LAK', 'MGGA_C_LAK', 'MGGA_X_R2SCAN', 'MGGA_C_R2SCAN']:
    e = np.zeros(2)
    dn, ds, dt = np.zeros_like(n), np.zeros_like(s), np.zeros_like(t)
    LibXC(xc).calculate(e, n.copy(), dn, s.copy(), ds, t.copy(), dt)
    print(f'{xc:14s} mu(tau=-4.3e-5) {dt[0, 0]:10.3f}   mu(tau=+1.8e-4) {dt[0, 1]:10.3f}')
