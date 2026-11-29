"""Fine alpha scan of dE/dtau at low density: smoothness (max |d dedtau / d alpha|) LAK vs r2SCAN."""
import numpy as np
from gpaw.xc.libxc import LibXC

al = np.linspace(0, 3, 3001)
kf = (3 * np.pi**2)**(1/3)
for n0 in [1e-6, 1e-5, 1e-4, 1e-3]:
    for s_red in [0.0, 1.0, 3.0]:
        tunif = 0.3 * kf**2 * n0**(5/3)
        sigma = (s_red * 2 * kf * n0**(4/3))**2
        tw = sigma / (8 * n0)
        n = np.full((1, al.size), n0); s = np.full_like(n, sigma + 1e-30); t = (al * tunif + tw + 1e-30)[None]
        row = []
        for xc in ['MGGA_X_LAK+MGGA_C_LAK', 'MGGA_X_R2SCAN+MGGA_C_R2SCAN']:
            f = LibXC(xc); e = np.zeros(al.size); dn = np.zeros_like(n); ds = np.zeros_like(s); dt = np.zeros_like(t)
            f.calculate(e, n.copy(), dn, s.copy(), ds, t.copy(), dt)
            d = np.abs(np.diff(dt[0]) / np.diff(al))
            flips = int((np.diff(np.sign(np.diff(dt[0]))) != 0).sum())
            row.append(f'max|dV/da| {d.max():9.2e}  turning pts {flips:4d}')
        print(f'n={n0:.0e} s={s_red:3.1f}  LAK: {row[0]}   r2SCAN: {row[1]}')
