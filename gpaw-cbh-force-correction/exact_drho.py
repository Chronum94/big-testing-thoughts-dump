"""CBH with the EXACT d rho_SC/dR (central finite differences of converged densities).

Full PAW form, GPAW force sign convention (F = -dE/dR):
  corr_a = -[ int dvt * d nt/dR_a  (coarse grid, nt includes nct)
            + sum_b sum_ij dH^b_ij d D^b_ij / dR_a ]      (includes ghat*dQ via dH)
           + ghat_a explicit motion at fixed Q_in        (= ghat_force(Q_in, dvHt))
usage: CBH_MODE=pw python -I exact_drho.py si8
"""
import sys
import numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import cbh_proto as cp
from gpaw.new import spinsum

name = sys.argv[1]
h = 0.01  # Angstrom
comps = [(0, 0), (0, 1), (0, 2), (5, 0), (5, 1), (5, 2)]


def converged_state(name, disp=None):
    calc = cp.make_calc(name, 1e-9) if disp is None else None
    if disp is not None:
        atoms, kw = cp.system(name)
        atoms.positions[disp[0], disp[1]] += disp[2]
        calc = cp.GPAW(xc='PBE', txt=None, convergence={'density': 1e-9, 'eigenstates': 1e-12,
                                                        'energy': np.inf}, **kw)
        calc.create_new_calculation(atoms)
    for _ in calc.dft.iconverge():
        pass
    d = calc.dft.density
    return calc, d.nt_sR.data.copy(), {a: D.copy() for a, D in d.D_asii.items()}


ref_calc, _, _ = converged_state(name)
F_ref = cp.forces_all(ref_calc.dft, extras=False)['std']

drho = {}
for a, v in comps:
    _, ntp, Dp = converged_state(name, (a, v, +h))
    _, ntm, Dm = converged_state(name, (a, v, -h))
    hb = 2 * h / Bohr
    drho[(a, v)] = ((ntp - ntm) / hb, {b: (Dp[b] - Dm[b]) / hb for b in Dp})
    print(f'# d rho/dR for atom {a} dir {v} done', flush=True)


def exact_corr(dft, pot_in, pot_out, Q_in):
    dv = dft.density.nt_sR.desc.dv
    dvt = spinsum(pot_out.vt_sR, mean=True).data - spinsum(pot_in.vt_sR, mean=True).data
    dH = {b: pot_out.dH_asii[b] - pot_in.dH_asii[b] for b in pot_in.dH_asii.keys()}
    dvHt = pot_out.vHt_x.copy()
    dvHt.data -= pot_in.vHt_x.data
    Fg = cp.ghat_force(dft.pot_calc, Q_in, dvHt)
    res = {}
    for (a, v), (dnt, dD) in drho.items():
        grid = -(dvt * dnt.sum(0)).sum() * dv
        onec = -sum(np.vdot(dH[b], dD[b]).real for b in dD)
        res[(a, v)] = (grid, onec, Fg[a, v])
    return res


eV = Ha / Bohr
for psi_conv in (False, True):
    print(f'## psi {"converged in V_in" if psi_conv else "as SCF left them"}  (eV/A; comps {comps})')
    for tol in [1e-2, 3e-3, 1e-3]:
        calc, hist = cp.run_history(name, tol)
        dft = calc.dft
        if psi_conv:
            cp.converge_psi(dft)
        out = cp.forces_all(dft, extras=False)
        pot_in = dft.potential
        Q_in = out['_ctx'][1]
        pot_out = cp.potential_at(dft, out['x'] + out['R'])
        ex = exact_corr(dft, pot_in, pot_out, Q_in)
        err = np.array([out['std'][a, v] - F_ref[a, v] for a, v in comps]) * eV
        rig = np.array([out['corr'][a, v] for a, v in comps]) * eV
        g, o, gh = (np.array([ex[c][i] for c in comps]) * eV for i in range(3))
        tot = g + o + gh
        fit = lambda c: -(err @ c) / (c @ c)
        print(f'tol={tol:.0e}  |R|={np.linalg.norm(out["R"]):.2e}')
        print('   err_std   ' + ' '.join(f'{x:+.4f}' for x in err))
        print('  -corr_rig  ' + ' '.join(f'{x:+.4f}' for x in -rig) + f'   alpha={fit(rig):+.2f}  resid={abs(err+rig).max():.4f}')
        print('  -corr_ex   ' + ' '.join(f'{x:+.4f}' for x in -tot) + f'   alpha={fit(tot):+.2f}  resid={abs(err+tot).max():.4f}')
        print('    grid     ' + ' '.join(f'{x:+.4f}' for x in -g))
        print('    1c       ' + ' '.join(f'{x:+.4f}' for x in -o))
        print('    ghat     ' + ' '.join(f'{x:+.4f}' for x in -gh), flush=True)
