"""Diamond vacancy formation energy, stock vs pseudo-core clip (negative nct_R/tauct_R -> 0, no rescale).

usage: OMP_NUM_THREADS=1 python probe_vacancy.py [XC]
Cubic 8-atom diamond (ase.build.bulk, a = 3.567 A) and the same cell with one atom removed (unrelaxed).
PW 800 eV, Gamma-centred 3x3x3 k-points, time-reversal symmetry only, Fermi-Dirac 0.05 eV, spin-paired.
E_f = E(7) - 7/8 E(8). The four calculations run as parallel serial processes. Each also reports the
fine-grid minimum of nt and tau at the last libxc call.
"""
import subprocess
import sys

XC = sys.argv[1] if len(sys.argv) > 1 else 'MGGA_X_LAK+MGGA_C_LAK'
CHILD = r'''
import sys
import numpy as np
from ase.build import bulk
import gpaw.new.density as gd
import gpaw.new.xc as gx
from gpaw.dft import GPAW, PW
xc, cell, clip = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
if clip:
    def clipped(getter, cache):
        def prop(self):
            fresh = getattr(self, cache) is None
            x = getter(self)
            if fresh:
                x.data[x.data < 0] = 0.0
            return x
        return property(prop)
    gd.Density.nct_R = clipped(gd.Density.nct_R.fget, '_nct_R')
    gd.Density.tauct_R = clipped(gd.Density.tauct_R.fget, '_tauct_R')
cls = next(c for c in gx.MGGAFunctional.__mro__ if '_evaluate_xc_cpu' in c.__dict__)
orig = cls._evaluate_xc_cpu
last = {}
def evaluate(self, args):
    orig(self, args)
    if len(args) == 7:
        last.update(n=float(args[1][0].min()), t=float(args[5][0].min()))
cls._evaluate_xc_cpu = evaluate
a = bulk('C', 'diamond', a=3.567, cubic=True)
if cell == 'vac':
    del a[0]
a.calc = GPAW(mode=PW(800), xc=xc, kpts={'size': (3, 3, 3), 'gamma': True},
              symmetry={'point_group': False, 'time_reversal': True},
              occupations={'name': 'fermi-dirac', 'width': 0.05}, maxiter=100,
              txt=f'vacancy_{xc.split("+")[0]}_{cell}_clip{int(clip)}.txt')
print(a.get_potential_energy(), last.get('n', np.nan), last.get('t', np.nan))
'''

jobs = {(cell, clip): subprocess.Popen([sys.executable, '-c', CHILD, XC, cell, str(int(clip))],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for cell in ('bulk', 'vac') for clip in (False, True)}
res = {}
for k, p in jobs.items():
    out, err = p.communicate()
    if p.returncode:
        raise SystemExit(f'{k} failed:\n{err[-2000:]}')
    e, nmin, tmin = map(float, out.strip().splitlines()[-1].split())
    res[k] = e
    print(f'{k[0]:4s} clip {int(k[1])}: E {e:.6f} eV  fine-grid min n {nmin:.2e}  min tau {tmin:.2e}', flush=True)
for clip in (False, True):
    ef = res[('vac', clip)] - 7 / 8 * res[('bulk', clip)]
    print(f'{"clipped" if clip else "stock  "}: E_f(vacancy) = {ef:.4f} eV')
print(f'shift bulk {1000 * (res[("bulk", True)] - res[("bulk", False)]):+.2f} meV '
      f'({1000 * (res[("bulk", True)] - res[("bulk", False)]) / 8:+.2f} meV/atom), '
      f'vacancy cell {1000 * (res[("vac", True)] - res[("vac", False)]):+.2f} meV, '
      f'E_f(clipped) - E_f(stock) = '
      f'{1000 * ((res[("vac", True)] - 7 / 8 * res[("bulk", True)]) - (res[("vac", False)] - 7 / 8 * res[("bulk", False)])):+.2f} meV')
