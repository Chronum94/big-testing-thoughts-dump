"""dE/dtau vs alpha at low density (s=0): how hard does each functional's tau-potential kick in the vacuum?"""
import numpy as np
from gpaw.xc.libxc import LibXC

alphas = np.array([0.0, 0.02, 0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0])
for n0 in [1e-6, 1e-5, 1e-4]:
    tunif = 0.3 * (3 * np.pi**2)**(2/3) * n0**(5/3)
    n = np.full((1, len(alphas)), n0); s = np.full_like(n, 1e-30); t = alphas[None] * tunif + 1e-30
    print(f'n={n0:.0e}  alpha: ' + ' '.join(f'{a:8.2f}' for a in alphas))
    for xc in ['MGGA_X_LAK+MGGA_C_LAK', 'MGGA_X_R2SCAN+MGGA_C_R2SCAN', 'TPSS']:
        f = LibXC(xc); e = np.zeros(len(alphas)); dn = np.zeros_like(n); ds = np.zeros_like(s); dt = np.zeros_like(t)
        f.calculate(e, n.copy(), dn, s.copy(), ds, t.copy(), dt)
        print(f'  {xc.split("+")[0][7:] or xc:8s} dedtau ' + ' '.join(f'{x:8.2f}' for x in dt[0]))
