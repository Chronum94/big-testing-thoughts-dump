"""LAK x and c separately across alpha = 0, including alpha < 0 (tau < tau_W, which PAW
pseudo-quantities and vacuum noise produce). Prints e (energy density / n, Ha) and dE/dtau."""
import numpy as np
from gpaw.xc.libxc import LibXC

kf = (3 * np.pi**2)**(1 / 3)
al = np.array([-1e-2, -1e-6, -1e-10, 0.0, 1e-10, 1e-6, 1e-2])
for n0, sr in [(1e-6, 1.0), (1e-3, 3.0)]:
    tunif = 0.3 * kf**2 * n0**(5 / 3)
    sigma = (sr * 2 * kf * n0**(4 / 3))**2
    tw = sigma / (8 * n0)
    print(f'n={n0:.0e} s={sr}     alpha: ' + ' '.join(f'{a:10.0e}' for a in al))
    for xc in ['MGGA_X_LAK', 'MGGA_C_LAK', 'MGGA_X_R2SCAN', 'MGGA_C_R2SCAN']:
        n = np.full((1, al.size), n0)
        s = np.full_like(n, sigma)
        t = (al * tunif + tw)[None]
        f = LibXC(xc)
        e = np.zeros(al.size)
        dn, ds, dt = np.zeros_like(n), np.zeros_like(s), np.zeros_like(t)
        f.calculate(e, n.copy(), dn, s.copy(), ds, t.copy(), dt)
        print(f'  {xc:14s} e/n    ' + ' '.join(f'{x:10.5f}' for x in e / n0))
        print(f'  {"":14s} dedtau ' + ' '.join(f'{x:10.4f}' for x in dt[0]))
