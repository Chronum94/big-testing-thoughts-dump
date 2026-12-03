"""Prototype: Chan-Bohnen-Ho (PRB 47, 4771) force correction for new-GPAW, FD and PW.

F_corr_a = -int (V_out - V_in) d rho_in / dR_a, with d rho_in/dR_a approximated by
rigidly moving (atomic valence pseudo-density + pseudo-core) and compensation charges
(with Q_in frozen).  Hartree+xc acts on the smooth density, Hartree only on ghat.

Variants: TF-model screening of Delta V, frozen-psi one-centre term, DIIS force
extrapolation, and Broyden (multi-secant) dielectric from the SCF history.
"""
import os
from math import pi, sqrt

import numpy as np
from ase import Atoms
from ase.build import molecule, bulk
from ase.units import Ha, Bohr
from gpaw.new.ase_interface import GPAW
from gpaw.spline import Spline
from gpaw.new import spinsum

MODE = os.environ.get('CBH_MODE', 'pw')


# ---------------------------------------------------------------- systems
def system(name):
    mols = {'h2o': 'H2O', 'no2': 'NO2', 'of2': 'F2O', 'so2': 'SO2'}
    if name in mols:
        a = molecule(mols[name], vacuum=3.5)  # keeps ASE's magmoms (NO2 -> spin-polarised)
        a.positions[1] += [0.08, 0.05, -0.04]
        kw = dict(kpts=(1, 1, 1))
    elif name == 'si8':
        a = bulk('Si', cubic=True)
        a.rattle(0.08, seed=1)
        kw = dict(kpts=(2, 2, 2))
    elif name == 'al_slab':
        from ase.build import fcc111
        a = fcc111('Al', size=(2, 2, 4), vacuum=6.0)
        a.rattle(0.08, seed=1)
        kw = dict(kpts=(4, 4, 1), occupations={'name': 'fermi-dirac', 'width': 0.1})
    elif name == 'na':
        a = bulk('Na', 'bcc', a=4.23, cubic=True).repeat(2)
        a.rattle(0.08, seed=1)
        kw = dict(kpts=(3, 3, 3), occupations={'name': 'fermi-dirac', 'width': 0.1})
    elif name == 'nacl':
        a = Atoms('NaCl', positions=[[0, 0, 0], [0, 0, 2.6]])
        a.center(vacuum=3.5)
        kw = dict(kpts=(1, 1, 1))
    if MODE == 'pw':
        a.pbc = True
        kw['mode'] = {'name': 'pw', 'ecut': 400}
    else:
        kw.update(mode='fd', h=0.2)
    return a, kw


def make_calc(name, tol):
    atoms, kw = system(name)
    conv = {'density': tol, 'energy': np.inf,
            'eigenstates': 1e-12 if tol < 1e-6 else np.inf}
    calc = GPAW(xc='PBE', convergence=conv, txt=None, **kw)
    calc.create_new_calculation(atoms)
    return calc


# ---------------------------------------------------------------- pieces
def atomic_valence_lfc(dft):
    """Superposition of spherical atomic valence pseudo-densities, same domain as nct."""
    splines = []
    for setup in dft.setups:
        pairs = list(zip(setup.f_j,
                         setup.get_partial_waves_for_atomic_orbitals()))
        rc = max(p.get_cutoff() for _, p in pairs)
        r = np.linspace(0, rc, 2000)
        n = sum(f * (p.map(r) * r**p.get_angular_momentum_number())**2
                for f, p in pairs) / (4 * pi)
        n[-1] = 0.0
        splines.append([Spline.from_data(0, rc, n * sqrt(4 * pi))])
    dens = dft.density
    desc = dens.nct_aX.pw if MODE == "pw" else dens.nct_aX.grid
    kw = {} if MODE == 'pw' else {'cut': True}
    lfc = desc.atom_centered_functions(splines, dft.relpos_ac,
                                       atomdist=dens.atomdist, **kw)
    # self-check: pseudo partial waves aren't normalised (augmentation lives in D),
    # so N is below sum(f_j): ~0.9 for hard F/O, ~0.25 with Na 2p semicore
    tmp = desc.zeros()
    lfc.add_to(tmp)
    N = tmp.integrate()
    Nref = sum(sum(s.f_j) for s in dft.setups)
    assert 0 < N < 1.05 * Nref, (N, Nref)  # semicore (e.g. Na 2p) can sit almost entirely in D
    return lfc


def reset(pc):
    getattr(pc, '_reset', lambda: None)()  # PW caches vt_g/nt_g for forces


def std_forces(dft):
    reset(dft.pot_calc)
    dft.results.pop('forces', None)
    return dft._calculate_forces().copy()


def vt_for_forces(dft, pot):
    """Smooth effective potential in the representation nct_aX.derivative() wants."""
    pc = dft.pot_calc
    if MODE == 'pw':
        reset(pc)
        vt = pc._force_stress_helper(dft.density, pot)[0].copy()
        reset(pc)
        return vt
    return spinsum(pot.vt_sR, mean=True)


def ghat_force(pc, Q_aL, vHt):
    if MODE == 'pw':
        return np.asarray(pc.poisson_solver.force_contribution(Q_aL, vHt, None))
    F = np.zeros((len(Q_aL), 3))
    for a, d in pc.ghat_aLr.derivative(vHt).items():
        F[a] += d @ Q_aL[a]
    return F


def cbh(dft, lfc, dvt, dvHt, Q_aL):
    """-int dV d(rho_atom + nct + ghat Q)/dR, in GPAW's force sign convention."""
    corr = ghat_force(dft.pot_calc, Q_aL, dvHt)
    for X in (lfc, dft.density.nct_aX):
        for a, d in X.derivative(dvt).items():
            corr[a] += d[:, 0]
    dft.density.comm.sum(corr)
    return corr


def screen(f, kind, k_tf):
    """Apply TF model dielectric eps(q) = 1 + k_tf^2/q^2 (or its inverse)."""
    if kind is None:
        return f
    if MODE == 'pw':
        q2 = 2 * f.desc.ekin_G.copy()
    else:
        # shortcut: serial, orthorhombic cell, FFT treats non-periodic boxes as periodic
        h_c = np.linalg.norm(f.desc.cell_cv, axis=1) / f.desc.size_c
        q2 = sum(np.meshgrid(*[(2 * pi * np.fft.fftfreq(n, d=h))**2
                               for n, h in zip(f.data.shape, h_c)],
                             indexing='ij'))
    zero = q2 == 0
    q2[zero] = 1.0
    m = 1 + k_tf**2 / q2 if kind == 'eps' else q2 / (q2 + k_tf**2)
    m[zero] = 0.0  # neutral atom: no monopole in d rho/dR
    g = f.copy()
    if MODE == 'pw':
        g.data *= m
    else:
        g.data[:] = np.fft.ifftn(np.fft.fftn(f.data) * m).real
    return g


def thomas_fermi_k(calc):
    """k_TF (1/Bohr) from E_F measured from the band bottom, free-electron TF."""
    nk = len(calc.get_ibz_k_points())
    emin = min(calc.get_eigenvalues(k)[0] for k in range(nk))
    kF = sqrt(2 * (calc.get_fermi_level() - emin) / Ha)
    return sqrt(4 * kF / pi)


def onecenter_term(dft, dH_asii):
    """sum_ij dH_ij dD_ij/dR_a with psi frozen (= projector force with dH -> Delta H)."""
    F = np.zeros((len(dft.setups), 3))
    for wfs in dft.ibzwfs:
        occ = wfs.weight * wfs.spin_degeneracy * np.asarray(wfs.myocc_n)
        for a, F_nvi in wfs.pt_aiX.derivative(wfs.psit_nX).items():
            F[a] += 2 * np.einsum('nvi,n,nj,ji->v', F_nvi.conj(), occ,
                                  wfs.P_ani[a], dH_asii[a][wfs.spin]).real
    dft.ibzwfs.kpt_comm.sum(F)
    return F


# ---------------------------------------------------------------- state vector
def get_x(dens):
    return np.concatenate([dens.nt_sR.data.ravel(), dens.D_asii.data.ravel()])


def set_x(dens, x):
    n = dens.nt_sR.data.size
    dens.nt_sR.data[:] = x[:n].reshape(dens.nt_sR.data.shape)
    dens.D_asii.data[:] = x[n:].reshape(dens.D_asii.data.shape)


def potential_at(dft, x):
    """Potential for density state x; leaves dft.density unchanged."""
    dens = dft.density
    x0 = get_x(dens)
    set_x(dens, x)
    pot, _, _ = dft.pot_calc.calculate(dens, dft.ibzwfs,
                                       dft.potential.vHt_x.copy())
    set_x(dens, x0)
    reset(dft.pot_calc)
    return pot


def corr_for_density(dft, lfc, x, Q_in, vt_in, vHt_in):
    """CBH correction using Delta V = V[x] - V[x_in]."""
    pot = potential_at(dft, x)
    dvt = vt_for_forces(dft, pot)
    dvt.data -= vt_in.data
    dvHt = pot.vHt_x.copy()
    dvHt.data -= vHt_in.data
    return cbh(dft, lfc, dvt, dvHt, Q_in), pot


# ---------------------------------------------------------------- main eval
def forces_all(dft, k_tf=1.0, extras=True):
    """Return dict of force variants (Ha/Bohr) plus the state vectors x_in, R."""
    dens, pot = dft.density, dft.potential
    out = {'std': std_forces(dft)}
    Q_in = {a: q.copy() for a, q in
            dens.calculate_compensation_charge_coefficients().items()}
    vt_in = vt_for_forces(dft, pot).copy()
    vHt_in = pot.vHt_x.copy()

    x_in = get_x(dens)
    dens.update(dft.ibzwfs)  # rho_out from current (non-SC) wfs, no mixing
    x_out = get_x(dens)
    # Harris base: GPAW force with density -> rho_out, potential kept at V_in
    out['B'] = std_forces(dft)
    set_x(dens, x_in)
    out['x'], out['R'] = x_in, x_out - x_in

    lfc = atomic_valence_lfc(dft)
    out['corr'], pot_out = corr_for_density(dft, lfc, x_out, Q_in, vt_in, vHt_in)
    out['_ctx'] = (lfc, Q_in, vt_in, vHt_in)
    if not extras:
        return out

    dvt = vt_for_forces(dft, pot_out)
    dvt.data -= vt_in.data
    dvHt = pot_out.vHt_x.copy()
    dvHt.data -= vHt_in.data
    for key, kind in [('corr_eps', 'eps'), ('corr_epsinv', 'epsinv')]:
        out[key] = cbh(dft, lfc, screen(dvt, kind, k_tf),
                       screen(dvHt, kind, k_tf), Q_in)
    dH = {a: pot_out.dH_asii[a] - pot.dH_asii[a] for a in pot.dH_asii.keys()}
    out['onec'] = onecenter_term(dft, dH)
    return out


# ---------------------------------------------------------------- history
def run_history(name, tol):
    """SCF to tol, keeping (x_in, R, F_std, F_cbh) at every iteration."""
    calc = make_calc(name, tol)
    hist = [forces_all(calc.dft, extras=False) for _ in calc.dft.iconverge()]
    return calc, hist


def diis(hist, key, k):
    """F* = sum c_i F_i, c minimises |sum c_i R_i| subject to sum c_i = 1."""
    R = np.array([h['R'] for h in hist[-k:]])
    A = np.ones((k + 1, k + 1))
    A[:k, :k] = R @ R.T
    A[k, k] = 0.0
    b = np.zeros(k + 1)
    b[k] = 1.0
    c = np.linalg.solve(A, b)[:k]
    return sum(ci * h[key] for ci, h in zip(c, hist[-k:]))


def broyden_apply(hist, v, m, inverse):
    """Multi-secant estimate of eps (R = eps (x_SC - x)), i.e. J = dR/dx = -eps.

    From the last m+1 iterates: Y = [dR], X = [dx], J X = Y.
    eps v    = -J v ~ v - (X + Y)(X^T X)^-1 X^T v     (J0 = -1)
    eps^-1 v = -G v ~ v - (X + Y)(Y^T Y)^-1 Y^T v     (G = J^-1, G0 = -1)
    x + eps^-1 R is then the Anderson (beta=1) prediction of x_SC.
    """
    xs = np.array([h['x'] for h in hist[-m - 1:]])
    Rs = np.array([h['R'] for h in hist[-m - 1:]])
    X, Y = np.diff(xs, axis=0).T, np.diff(Rs, axis=0).T
    B = Y if inverse else X
    return v - (X + Y) @ np.linalg.lstsq(B, v, rcond=None)[0]


def broyden_corrections(dft, hist, m):
    """CBH with Delta V from x_in + eps^{-1} R (Anderson-predicted rho_SC) and x_in + eps R."""
    lfc, Q_in, vt_in, vHt_in = hist[-1]['_ctx']
    x, R = hist[-1]['x'], hist[-1]['R']
    res = {}
    for key, inv in [('epsinv', True), ('eps', False)]:
        res[key] = corr_for_density(dft, lfc, x + broyden_apply(hist, R, m, inv),
                                    Q_in, vt_in, vHt_in)[0]
    return res


def converge_psi(dft, nmax=60, tol=1e-11):
    """Iterate the eigensolver in the frozen V_in (non-SCF) until psi are eigenstates."""
    scf = dft.scf_loop
    nel = dft.density.nvalence - dft.density.charge + dft.pot_calc.charge
    for i in range(nmax):
        _, err, dft.energies = scf.eigensolver.iterate(
            dft.ibzwfs, dft.density, dft.potential, scf.hamiltonian,
            dft.pot_calc, dft.energies)
        dft.ibzwfs.calculate_occs(scf.occ_calc, nel)
        if err < tol:
            break
    return err


def reference(name):
    calc = make_calc(name, 1e-9)
    for _ in calc.dft.iconverge():
        pass
    out = forces_all(calc.dft)
    return out['std'], out['corr']
