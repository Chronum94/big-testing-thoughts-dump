"""Harris base (rho_out, V_in) + CBH: rigid-atom vs EXACT finite-difference d rho_SC/dR, all atoms.
Exact correction is full PAW and per spin:
  corr_a = -[ sum_s int dvt_s d nt_s/dR_a + sum_b,s,ij dH^b_sij dD^b_sij/dR_a ] + ghat_a(Q_in, dvHt)
usage: CBH_MODE=pw python -I exact2.py no2
"""
import sys
import numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import cbh_proto as cp

name = sys.argv[1]
h = 0.01  # Angstrom
eV = Ha / Bohr


def converged(disp=None):
    atoms, kw = cp.system(name)
    if disp is not None:
        atoms.positions[disp[0], disp[1]] += disp[2]
    calc = cp.GPAW(xc='PBE', txt=None, **kw,
                   convergence={'density': 1e-9, 'eigenstates': 1e-12, 'energy': np.inf})
    calc.create_new_calculation(atoms)
    for _ in calc.dft.iconverge():
        pass
    return calc


ref_calc = converged()
F_ref = cp.forces_all(ref_calc.dft, extras=False)['std']
nat = len(F_ref)
drho = {}
for a in range(nat):
    for v in range(3):
        dp = converged((a, v, +h)).dft.density
        dm = converged((a, v, -h)).dft.density
        hb = 2 * h / Bohr
        drho[a, v] = ((dp.nt_sR.data - dm.nt_sR.data) / hb,
                      {b: (dp.D_asii[b] - dm.D_asii[b]) / hb for b in range(nat)})
print(f'# {cp.MODE} {name}: spin components={ref_calc.dft.density.ncomponents}, '
      f'|F_ref|max={abs(F_ref).max()*eV:.3f} eV/A, d rho/dR by +-{h} A', flush=True)


def exact_corr(dft, pot_in, pot_out, Q_in):
    dv = dft.density.nt_sR.desc.dv
    dvt_s = pot_out.vt_sR.data - pot_in.vt_sR.data
    dH = {b: pot_out.dH_asii[b] - pot_in.dH_asii[b] for b in range(nat)}
    dvHt = pot_out.vHt_x.copy()
    dvHt.data -= pot_in.vHt_x.data
    F = cp.ghat_force(dft.pot_calc, Q_in, dvHt).copy()
    parts = np.zeros((3, nat, 3))  # grid, onecentre, ghat
    parts[2] = F
    for (a, v), (dnt, dD) in drho.items():
        parts[0, a, v] = -(dvt_s * dnt).sum() * dv
        parts[1, a, v] = -sum(np.vdot(dH[b], dD[b]).real for b in dD)
    return parts


mx = lambda d: abs(d).max() * eV
rms = lambda d: np.sqrt((d**2).mean()) * eV
fit = lambda d, c: -(d.ravel() @ c.ravel()) / (c.ravel() @ c.ravel())
for psi_conv in (False, True):
    print(f'## psi {"converged in V_in" if psi_conv else "as SCF left them"}   max/rms eV/A, a=best-fit scale')
    for tol in [1e-2, 3e-3, 1e-3, 3e-4]:
        calc, hist = cp.run_history(name, tol)
        dft = calc.dft
        if psi_conv:
            cp.converge_psi(dft)
        o = cp.forces_all(dft, extras=False)
        pot_out = cp.potential_at(dft, o['x'] + o['R'])
        p = exact_corr(dft, dft.potential, pot_out, o['_ctx'][1])
        S, B, cr, ce = o['std'] - F_ref, o['B'] - F_ref, o['corr'], p.sum(0)
        print(f'{tol:6.0e} it={len(hist):2d} std {mx(S):.4f}/{rms(S):.4f} | B {mx(B):.4f}/{rms(B):.4f}'
              f' | B+rigid {mx(B+cr):.4f}/{rms(B+cr):.4f} a={fit(B,cr):+.2f}'
              f' | B+exact {mx(B+ce):.4f}/{rms(B+ce):.4f} a={fit(B,ce):+.2f}'
              f' | |exact-rigid| {mx(ce-cr):.4f}  parts(rms) grid {rms(p[0]):.4f} 1c {rms(p[1]):.4f} ghat {rms(p[2]):.4f}',
              flush=True)
