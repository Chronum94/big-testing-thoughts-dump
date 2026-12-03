"""All ideas, one table per system.  usage: CBH_MODE=pw python -I cbh_all.py si8"""
import sys
import numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import cbh_proto as cp

name = sys.argv[1]
ref, ref_corr = cp.reference(name)
E = lambda F: abs(F - ref).max() * Ha / Bohr
print(f'# {cp.MODE} {name}: |F_ref|max={abs(ref).max()*Ha/Bohr:.3f}, |corr at SC|={abs(ref_corr).max()*Ha/Bohr:.1e} eV/A')
cols = ['std', 'cbh', 'cbh+TFeps', 'cbh+TFepsinv', 'cbh+1c', 'diis3', 'diis3+cbh',
        'B2inv', 'B3inv', 'B3eps']
for psi_conv in (False, True):
    print(f'## psi {"converged in V_in" if psi_conv else "as SCF left them"}')
    print(f'{"tol":>6} {"it":>3} ' + ' '.join(f'{c:>12}' for c in cols))
    for tol in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
        calc, hist = cp.run_history(name, tol)
        dft = calc.dft
        if psi_conv:
            cp.converge_psi(dft)
        last = cp.forces_all(dft, cp.thomas_fermi_k(calc))
        hist[-1] = last
        F, c = last['std'], last['corr']
        hc = [dict(h, cbh=h['std'] + h['corr']) for h in hist]
        v = {'std': F, 'cbh': F + c,
             'cbh+TFeps': F + last['corr_eps'], 'cbh+TFepsinv': F + last['corr_epsinv'],
             'cbh+1c': F + c + last['onec']}
        if len(hist) >= 3:
            v['diis3'] = cp.diis(hist, 'std', 3)
            v['diis3+cbh'] = cp.diis(hc, 'cbh', 3)
            v['B2inv'] = F + cp.broyden_corrections(dft, hist, 2)['epsinv']
        if len(hist) >= 4:
            b3 = cp.broyden_corrections(dft, hist, 3)
            v['B3inv'], v['B3eps'] = F + b3['epsinv'], F + b3['eps']
        print(f'{tol:6.0e} {len(hist):3d} ' + ' '.join(
            f'{E(v[k]):12.4f}' if k in v else f'{"-":>12}' for k in cols), flush=True)
