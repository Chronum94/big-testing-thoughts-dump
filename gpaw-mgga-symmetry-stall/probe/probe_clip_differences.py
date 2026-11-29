"""Does the pseudo-core clip (negative nct_R/tauct_R -> 0, no rescale) cancel in energy differences?

usage: OMP_NUM_THREADS=1 python probe_clip_differences.py box|dimer
  box:   CH4 with 2, 3, 4 A vacuum, stock vs clipped -> is the shift a per-molecule constant across cells?
  dimer: S22 methane dimer E_int (fragments in the dimer cell), stock vs clipped
LAK, PW 800 eV, symmetry off. Each energy runs in a fresh process.
"""
import subprocess
import sys

CHILD = r'''
import sys
import numpy as np
from ase.build import molecule
from ase.data.s22 import create_s22_system
import gpaw.new.density as gd
from gpaw.dft import GPAW, PW
kind, arg, clip = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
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
if kind == 'box':
    a = molecule('CH4'); a.center(vacuum=float(arg))
else:
    a = create_s22_system('Methane_dimer'); a.center(vacuum=3.0)
    if arg == 'A': del a[5:]
    if arg == 'B': del a[:5]
a.pbc = True
a.calc = GPAW(mode=PW(800), xc='MGGA_X_LAK+MGGA_C_LAK', symmetry='off', txt=None)
print(a.get_potential_energy())
'''


def energy(kind, arg, clip):
    out = subprocess.run([sys.executable, '-c', CHILD, kind, arg, str(int(clip))],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip().splitlines()[-1])


mode = sys.argv[1]
if mode == 'box':
    for vac in ['2.0', '3.0', '4.0']:
        s, c = energy('box', vac, False), energy('box', vac, True)
        print(f'CH4 vacuum {vac} A: stock {s:.6f}  clipped {c:.6f}  shift {1000 * (c - s):+.3f} meV', flush=True)
else:
    e = {(f, c): energy('dimer', f, c) for f in ['AB', 'A', 'B'] for c in (False, True)}
    for c in (False, True):
        eint = e[('AB', c)] - e[('A', c)] - e[('B', c)]
        print(f'methane dimer {"clipped" if c else "stock  "}: E_int {1000 * eint:+.3f} meV  '
              f'(AB {e[("AB", c)]:.6f}, A {e[("A", c)]:.6f}, B {e[("B", c)]:.6f})', flush=True)
    for f in ['AB', 'A', 'B']:
        print(f'  shift {f}: {1000 * (e[(f, True)] - e[(f, False)]):+.3f} meV')
