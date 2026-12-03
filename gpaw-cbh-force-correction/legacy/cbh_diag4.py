# LEGACY: written against an earlier FD-only revision of cbh_proto.py (run(), forces_all with
# B/C variants, standard-force base) that was not preserved. Does not run against ../cbh_proto.py.
# Kept for the record; results are quoted in ../README.md section 4.1.
"""Is the loose-SCF force error from non-SC density, or from psi not being eigenstates of H[rho_in]?"""
import sys, numpy as np
from ase.units import Ha, Bohr
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..'))
from cbh_proto import GPAW, system, forces_all, run


def converge_psi(dft, nmax=60, tol=1e-12):
    """Iterate the eigensolver in the frozen V_in (non-SCF) until psi are eigenstates."""
    scf = dft.scf_loop
    nel = dft.density.nvalence - dft.density.charge + dft.pot_calc.charge
    for i in range(nmax):
        _, wfs_err, dft.energies = scf.eigensolver.iterate(
            dft.ibzwfs, dft.density, dft.potential, scf.hamiltonian,
            dft.pot_calc, dft.energies)
        dft.ibzwfs.calculate_occs(scf.occ_calc, nel)
        if wfs_err < tol:
            break
    return i + 1, wfs_err


name = sys.argv[1]
ref = run(name, 1e-9)['std']
E = lambda F: abs(F - ref).max() * Ha / Bohr
print(f'# {name}  max|F-F_ref| eV/A ; "loose" = as SCF stopped, "psi-conv" = same rho_in, psi converged in V_in')
for tol in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
    atoms, kw = system(name)
    conv = {'density': tol, 'energy': np.inf, 'eigenstates': np.inf}
    calc = GPAW(mode='fd', h=0.2, xc='PBE', convergence=conv, txt=None, **kw)
    calc.create_new_calculation(atoms)
    dft = calc.dft
    for ctx in dft.iconverge():
        wfs_err = ctx.eig_error
    a = forces_all(dft)
    n, err = converge_psi(dft)
    b = forces_all(dft)
    print(f'{tol:6.0e} wfs_err {wfs_err:.1e}->{err:.1e} ({n} it) | loose: std={E(a["std"]):.4f} +cbh={E(a["std"]+a["corr"]):.4f}'
          f' | psi-conv: std={E(b["std"]):.4f} +cbh={E(b["std"]+b["corr"]):.4f}', flush=True)
