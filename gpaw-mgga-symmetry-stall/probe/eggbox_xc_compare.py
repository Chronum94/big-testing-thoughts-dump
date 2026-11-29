"""Benzene orientation dependence (as built vs a generic rotation) for PBE vs meta-GGAs, stock GPAW.
Splits plane-wave basis anisotropy (affects PBE too) from meta-GGA xc quadrature on the fine grid.
usage: OMP_NUM_THREADS=1 python eggbox_xc_compare.py XC ROT [ECUT] [GPTS]"""
import sys
from ase.build import molecule
from gpaw.dft import GPAW, PW
xc, rot = sys.argv[1], sys.argv[2]
ecut = int(sys.argv[3]) if len(sys.argv) > 3 else 500
gpts = int(sys.argv[4]) if len(sys.argv) > 4 else None
a = molecule('C6H6')
if rot == 'generic':
    a.euler_rotate(37, 23, 11)
a.cell = [11.0, 11.0, 11.0]
a.center()
a.pbc = True
a.calc = GPAW(mode=PW(ecut), xc=xc, symmetry='off', txt=None, **({'gpts': (gpts,) * 3} if gpts else {}))
print(f'{xc.split("+")[0]:12s} {ecut} eV grid {gpts or "default"} {rot:8s} E = {a.get_potential_energy():.6f}', flush=True)
