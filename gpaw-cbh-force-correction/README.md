# GPAW: non-self-consistent force correction (Chan–Bohnen–Ho)

Prototype and measurements for the force correction of C. T. Chan, K. P. Bohnen, K. M. Ho,
*Phys. Rev. B* **47**, 4771 (1993), applied to GPAW's new code path (PW and FD). Goal: understand
whether the correction allows looser SCF convergence for forces, and what limits it. GPAW was not
modified; everything runs from outside the library.

## Summary

1. **The correct base force is the PAW Harris force, not GPAW's standard force.** The Harris
   force is GPAW's force expression evaluated with the density set to ρ_out (ñ_out, D_out) and
   the potential kept at V_in. If the correction is added to the standard force (which uses ρ_in),
   the best-fit scale of the correction is α ≈ 0.55–0.65 in PW and the gain is small.
2. **With the Harris base, ψ eigenstates of H[ρ_in], and the exact ∂ρ_SC/∂R, the corrected
   force is exact to second order.** α = 1.00 ± 0.02 and max error ≤ 1.7 meV/Å at a density
   tolerance of 1e-2, on Si₈ (bulk), H₂O, OF₂, SO₂ and NO₂ (spin-polarised).
3. **Rigid atomic densities are an adequate ∂ρ/∂R model in bulk Si, not in molecules.** For Si₈ the
   rigid-atom and exact corrections agree to about 1 meV/Å. For molecules rigid atoms give 4–40×
   lower error but leave 1–80 meV/Å.
4. **Unconverged ψ is a separate first-order error that the correction does not address.** With ψ
   as the SCF leaves them under a density-only criterion, gains drop to 2–6× and are sometimes
   negative.
5. **Under GPAW's normal criteria (PPCG, `eigenstates` criterion) the practical gain is small.**
   - The eigenstates criterion is binding: density tolerances of 1e-2 to 1e-3 give identical runs.
   - Loosening eigenstates from 1e-8 to 1e-6 alone cuts SCF iterations from 13–15 to 8–10 with
     max force error ≤ 3.4 meV/Å.
   - Adding the correction saves about one further iteration on molecules and two on Si₈ at
     ≤ 5 meV/Å.
6. **Dead ends**, all on the standard base:
   - Thomas–Fermi model screening of ΔV, in either the ε or ε⁻¹ direction;
   - a Broyden/secant ε built from the SCF history;
   - DIIS extrapolation of forces over the last 2–3 iterates;
   - the frozen-ψ one-centre ΔH·∂D/∂R term;
   - using the initial guess ρ₀ in place of rigid atoms (identical in practice).

## Environment

conda-forge `gpaw` 26.11.0 (new code path), `gpaw-data` 1.0.1, libxc 7.1.2, ASE 3.30.0,
numpy 2.5.5, scipy 1.18.1, Python 3.15.2. Source reading used GPAW master 0a620a1 (same version).
Serial, `OMP_NUM_THREADS=1`. All runs use PBE, except where noted.

## 1. Background

### 1.1 GPAW state at force time

`gpaw/new/scf.py:95-150` checks convergence after the eigensolver step and before `density.update`
→ `mix`. When the loop exits:

- ψ are (approximate) eigenstates of H[ρ_in];
- `density` and `potential` hold ρ_in and V_in, the mixed input;
- ρ_out is not stored. It is one `density.update(ibzwfs)` away, and V_out is one
  `pot_calc.calculate` (Poisson + xc) away.

Forces are assembled in `gpaw/new/calculation.py:_calculate_forces`:

- projector terms: `ibzwfs.forces`, using ψ, dH_in and dO;
- compensation charges ĝ: Q_in·∫ṽ_H,in ∂ĝ/∂R;
- pseudo-core ñ_c: ∫ṽ_in ∂ñ_c/∂R;
- v̄: ∫ñ_in ∂v̄/∂R.

### 1.2 Harris force in GPAW's PAW form

E_H[ψ; ρ_in] with ψ eigenstates of H[ρ_in]. Differentiate with respect to R:

- **Implicit dependence through ρ_in(R):** gives ∫(ρ_out − ρ_in) K ∂ρ_in/∂R ≈ ∫ΔV ∂ρ_in/∂R, with
  ΔV = V_Hxc[ρ_out] − V_Hxc[ρ_in]. This is the CBH term.
- **Explicit dependence:**
  - v̄ enters H through ṽ and cancels in the double counting, so it leaves ∫ñ_**out** ∂v̄/∂R.
  - The D-dependent ĝ part of dH_ij gives Q_out, and the double counting cancels Q_in. This leaves
    Q_**out**·∫ṽ_H,**in** ∂ĝ/∂R.
  - ñ_c and the projector terms are as in the standard force, with V_in.

Hence F_Harris = GPAW force with (ñ, D) := (ñ_out, D_out) and the potential held at V_in. In the
code this is `forces_all()['B']`.

The standard force differs from F_Harris by first-order terms ∫(ñ_in − ñ_out)∂v̄/∂R and
(Q_in − Q_out)·∫ṽ_H ∂ĝ/∂R. These partly cancel the CBH term, which is the origin of α ≈ 0.6.

F_SC ≈ F_Harris + F_CBH + O(δρ²), with F_CBH = −∫ΔV ∂ρ_in/∂R.

### 1.3 Implemented ∂ρ/∂R models

**Rigid atoms** (`cbh_proto.cbh`):

- ñ_atom = Σ_j f_j φ̃_j²/4π, built from `setup.get_partial_waves_for_atomic_orbitals()` and
  `setup.f_j`, as an l = 0 atom-centred function set on the same descriptor as `nct_aX`;
- plus ñ_c;
- plus ĝ moved at fixed Q_in;
- ∂D/∂R = 0.

The correction is written with the existing `.derivative()` methods:

```
F_CBH,a = ñ_atom.derivative(Δṽ)[a] + ñ_c.derivative(Δṽ)[a] + Σ_L ĝ.derivative(Δṽ_H)[a,L]·Q_in,aL
```

Δṽ is the spin-averaged smooth effective potential difference (v̄ cancels). Δṽ_H is the
fine-grid or PW electrostatic potential difference.

ñ_atom integrates to less than Σf_j because pseudo partial waves are not normalised; the deficit
sits in D:

- O and F: about 0.9 Σf_j;
- Na with the 2p semicore: 0.23 Σf_j.

**Exact** (`exact_drho.py`, `exact2.py`): ∂ñ_s/∂R and ∂D_s/∂R are central finite differences of
tightly converged densities (±0.01 Å, density 1e-9, eigenstates 1e-12). The full PAW form, per spin:

```
F_CBH,a = −[ Σ_s ∫Δṽ_s ∂ñ_s/∂R_a + Σ_b,s,ij ΔH^b_sij ∂D^b_sij/∂R_a ] + ĝ_a explicit motion at Q_in
```

The ĝ·∂Q contribution is contained in ΔH·∂D, because dH includes Σ_L Δ_ijL ∫ṽ_H ĝ_L. This
model is a diagnostic only: it costs 6 tight SCF runs per atom.

### 1.4 Implementation notes

- PW: `pot_calc._force_stress_helper` caches `vt_g` and `nt_g`. `pot_calc._reset()` must be
  called between force evaluations at different densities, or stale V_in is reused silently.
- PW: the ĝ force is `poisson_solver.force_contribution(Q, vHt, None)`, linear in vHt, so ΔvHt
  can be passed directly.
- FD: the atomic-density function set needs `cut=True` (non-periodic box edges).
- ρ_out and V_out are computed on the live `Density` object, then the state is restored
  (`get_x`/`set_x`). Spin-polarised D_asii is 2-D and must be reshaped on restore.
- Validation: at self-consistency |F_CBH| ≈ 1e-8 eV/Å, and F_Harris = F_std to 1e-8 eV/Å.

## 2. Error metric and references

- **Reference ("truth"):** same atoms, mode, cutoff, k-points and xc; density 1e-9, eigenstates
  1e-12. Errors are pure SCF non-convergence, with no basis error.
- **Error:** max over atoms and Cartesian components of |F − F_ref|, in eV/Å or meV/Å. RMS is given
  where stated.
- **Tolerances:** `density` is GPAW's ∫|ñ_out − ñ_in| per valence electron, from the mixer. Loose
  runs set `energy: inf` and, unless stated, `eigenstates: inf`.
- **α:** −(d·c)/(c·c), with d = F_base − F_ref and c = F_CBH. α = 1 means the correction has the
  right magnitude along its own direction.
- **"ψ converged in V_in":** after the loose SCF stops, the eigensolver is iterated with ρ_in and
  V_in frozen until the wave-function residual is < 1e-11 (`converge_psi`, up to 60 iterations).
  Diagnostic only; not a practical cost.
- **Caveats:** one deterministic SCF trajectory and one distorted geometry per system. Max error is
  dominated by single components.

### Systems

| key | structure | settings |
|---|---|---|
| `si8` | Si cubic 8-atom, rattled 0.08 Å (seed 1) | k 2×2×2 |
| `h2o`, `of2`, `so2`, `no2` | ASE g2 molecule, 3.5 Å vacuum, atom 1 displaced (0.08, 0.05, −0.04) Å | Γ; NO₂ spin-polarised (ASE magmoms) |
| `al_slab` | Al(111) 2×2×4, 6 Å vacuum, rattled | k 4×4×1, FD smearing 0.1 eV (not run to completion) |
| `na` | Na bcc 2×2×2 conventional (16 atoms), rattled | k 3×3×3, FD smearing 0.1 eV (not run to completion) |

- PW: E_cut 400 eV, `pbc=True` for molecules.
- FD: h = 0.2 Å.
- PW eigensolver: GPAW default, PPCG.

## 3. Results

### 3.1 Harris base vs standard base (PW, rigid-atom correction)

Columns: max/rms error (eV/Å) for std (standard force), std + c (with the rigid-atom correction),
H (the Harris force alone) and H + c, with α for std + c and H + c.

Si₈, ψ converged in V_in:

| tol | std | std + c (α) | H | H + c (α) |
|---|---|---|---|---|
| 1e-2 | 0.0250 / 0.0139 | 0.0220 / 0.0111 (0.56) | 0.0466 / 0.0245 | 0.0006 / 0.0003 (1.00) |
| 3e-3 | 0.0086 / 0.0040 | 0.0055 / 0.0029 (0.59) | 0.0128 / 0.0066 | 0.0009 / 0.0004 (0.99) |
| 1e-3 | 0.0024 / 0.0014 | 0.0021 / 0.0012 (0.54) | 0.0040 / 0.0023 | 0.0004 / 0.0002 (1.00) |
| 1e-4 | 0.0007 / 0.0003 | 0.0002 / 0.0001 (0.82) | 0.0009 / 0.0004 | 0.0001 / 0.0000 (1.02) |

Si₈, ψ as the SCF left them:

| tol | std | H + c (α) |
|---|---|---|
| 1e-2 | 0.0241 / 0.0132 | 0.0067 / 0.0025 (1.09) |
| 3e-3 | 0.0083 / 0.0040 | 0.0021 / 0.0011 (0.92) |
| 1e-3 | 0.0023 / 0.0013 | 0.0014 / 0.0006 (0.96) |

- The Harris force alone is worse than the standard force. Only H + c improves on std.
- At 1e-3 and 3e-4 the SCF stopped on the same iteration, so those rows are identical.

### 3.2 Rigid vs exact ∂ρ/∂R (PW, Harris base)

Raw output: `output/exact2*.log`. Max error, meV/Å.

ψ converged in V_in:

| system | tol | std | H + rigid | H + exact | α (exact) |
|---|---|---|---|---|---|
| H₂O | 1e-2 | 168 | 33 | 0.1 | 1.00 |
| H₂O | 1e-3 | 101 | 27 | < 0.05 | 1.00 |
| OF₂ | 1e-2 | 222 | 80 | 0.7 | 1.00 |
| OF₂ | 1e-3 | 15 | 5.6 | < 0.05 | 1.00 |
| SO₂ | 1e-2 | 404 | 40 | 1.7 | 1.00 |
| SO₂ | 1e-3 | 104 | 11 | 0.1 | 1.00 |
| NO₂ | 1e-2 | 173 | 39 | 0.8 | 1.00 |
| NO₂ | 1e-3 | 35 | 1.4 | < 0.05 | 1.00 |

- **Si₈:** measured with `exact_drho.py` on 6 components, standard base. Exact and rigid
  corrections agree to ≲ 1 meV/Å, and both give α ≈ 0.55–0.69. The deficit is therefore in the
  base, not in ∂ρ/∂R.
- **ψ as the SCF left them:** exact and rigid perform alike, 2–6× better than std at 1e-2 to 3e-3.
  The OF₂ rigid correction is worse than std at 1e-3 (22 vs 12.5 meV/Å). The ψ error dominates.
- **Channel magnitudes** (rms of the exact correction): ĝ explicit > smooth grid ≫ one-centre.
  The one-centre term has rms ≤ 21 meV/Å even at 1e-2.

### 3.3 Practical runs with GPAW criteria (PW, PPCG)

Raw output: `output/prac_*.log`, density/eigenstates as given, rigid correction on the Harris base.
The baseline 1e-6/1e-8 run is within 0.02 meV/Å of truth on all systems.

| system | baseline 1e-6/1e-8 | 1e-4/1e-8 | std vs truth (meV/Å) | H + c vs truth (meV/Å) |
|---|---|---|---|---|
| Si₈ | 13 it | 10 it | 0.21 | 0.01 |
| H₂O | 14 it | 11 it | 0.08 | 0.02 |
| OF₂ | 13 it | 10 it | 0.83 | 0.24 |
| SO₂ | 13 it | 11 it | 0.36 | 0.07 |
| NO₂ | 15 it | 12 it | 0.12 | 0.20 |

Density 1e-3, 1e-4 and 1e-5 give identical runs where the eigenstates criterion is 1e-8.

### 3.4 Eigenstates × density sweep (PW, PPCG)

Raw output: `output/sweep_*.log`. Cells are iterations, std error and H + c error (meV/Å) vs truth.
Fewest iterations with max error ≤ 5 meV/Å:

| system | baseline | std: setting → error | H + c: setting → error | eig ∞, density 1e-2: std / H + c |
|---|---|---|---|---|
| Si₈ | 13 it | 8 it (eig 1e-6) → 3.4 | 6 it (eig 1e-4, density 1e-2) → 1.0 | 24 / 6.7 |
| H₂O | 14 it | 7 it (eig 1e-4) → 2.0 | 7 it → 3.3 | 25 / 24 |
| OF₂ | 13 it | 9 it (eig 1e-6) → 1.2 | 8 it (eig 1e-5) → 2.0 | 223 / 101 |
| SO₂ | 13 it | 9 it (eig 1e-6) → 1.9 | 8 it (eig 1e-5) → 3.9 | 406 / 66 |
| NO₂ | 15 it | 10 it (eig 1e-6) → 2.1 | 9 it (eig 1e-5) → 2.8 | 186 / 67 |

- The correction reduces large errors 2–20×. Below a few meV/Å it is noise and sometimes worse,
  e.g. H₂O at eig 1e-5 / density 1e-2: 3.4 → 8.4 meV/Å.
- With no eigenstates criterion the corrected error stays 7–100 meV/Å at density 1e-2.

## 4. Superseded and negative results

### 4.1 FD, standard base

`legacy/`, h = 0.2 Å, PBE.

| system | tol | std error (eV/Å) | std + c (eV/Å) | α |
|---|---|---|---|---|
| H₂O | 1e-3 | 0.436 | 0.302 | 2.7–3.3 |
| Si₈ | 1e-2 | 0.169 | 0.055 | 1.4–2.1 |

- FD baseline errors were about 7× larger than PW at the same density tolerance (Si₈ 1e-2:
  0.169 vs 0.024 eV/Å). Cause not investigated.
- The H₂O error plateau (0.17–0.16 eV/Å from 3e-4 to 1e-4) came mostly from unconverged ψ. With
  ψ converged in V_in, the H₂O error at 1e-2 fell from 1.078 to 0.548 eV/Å.
- FD was not revisited with the Harris base.

### 4.2 Variants on the standard base

PW Si₈, max error in eV/Å, ψ as the SCF left them.

| tol | std | +c | +c, TF ε | +c, TF ε⁻¹ | +c +1c | DIIS-3 | DIIS-3 +c | Broyden ε⁻¹ (m=2) | Broyden ε⁻¹ (m=3) | Broyden ε (m=3) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1e-2 | 0.0241 | 0.0166 | 0.0573 | 0.0128 | 0.0177 | 0.0636 | 0.0119 | 0.0369 | 0.0251 | 0.0419 |
| 3e-3 | 0.0083 | 0.0074 | 0.0378 | 0.0057 | 0.0076 | 0.0205 | 0.0095 | 0.0129 | 0.0115 | 0.0059 |
| 1e-3 | 0.0023 | 0.0021 | 0.0079 | 0.0023 | 0.0021 | 0.0056 | 0.0042 | 0.0028 | 0.0029 | 0.0097 |

- **TF:** ε(q) = 1 + k_TF²/q², with k_TF from E_F − E_bottom (free-electron TF).
- **Broyden:** multi-secant J = ∂R/∂x from the last m+1 iterates, with x = (ñ, D) and J₀ = −1.
  ε⁻¹R is the Anderson (β = 1) prediction of x_SC − x_in; ΔV = V[x_in + ε^{±1}R] − V[x_in].
- **DIIS:** c minimises |Σc_i R_i| subject to Σc_i = 1, applied to F_i.
- **1c:** Σ ΔH·∂D/∂R with ψ frozen (the projector-force expression with dH → ΔH). It changes forces
  by 1–5 %.
- **ρ₀:** GPAW's initial guess is the same rigid superposition. In FD mode without `basis=`, the
  basis functions are the pseudo partial waves (`gpaw/setup.py:861`), so results are identical to
  rigid atoms to 3–4 digits.
- H₂O showed no consistent winner. These variants were not re-tested on the Harris base.

## 5. Limitations and open items

- One geometry per system, one SCF path per tolerance, max-error metric, ≤ 16-atom cells.
- The rigid correction uses the spin-averaged Δṽ. The exact correction is per spin.
- **Metals:** the `al_slab` and `na` sweeps were stopped before output (Al slab baseline: 19 it,
  about 85 s/SCF). Charge-sloshing systems are where looser density convergence should pay most;
  untested.
- **Meta-GGA:** not implemented. CBH needs an additional τ channel, Δ(∂e/∂τ)·∂τ_in/∂R, and τ̃ must
  be added to the saved/restored state. A planned H₂O r2SCAN test (FD, h = 0.14 Å,
  `symmetry='off'`, xc `MGGA_X_R2SCAN+MGGA_C_R2SCAN`) was not run.
- Improving ∂ρ/∂R beyond rigid atoms for molecules (1–80 meV/Å headroom) is not attempted.
- LCAO, hybrids, non-collinear spin, stress: not considered.
- Energies, stress and eigenvalue-derived quantities under loosened eigenstates criteria: not checked.

## 6. Reproduce

```
conda create -n gpawcbh -c conda-forge gpaw gpaw-data ase
conda activate gpawcbh
export OMP_NUM_THREADS=1 CBH_MODE=pw            # or fd
python -I harris_base.py si8                    # 3.1
python -I exact_drho.py si8                     # Si8 rigid vs exact, standard base
python -I exact2.py h2o                         # 3.2 (h2o, of2, so2, no2); 18 tight SCFs each
python -I practical.py so2                      # 3.3
python -I sweep.py so2                          # 3.4
python -I cbh_all.py si8                        # 4.2
```

Runtimes are serial on a laptop, minutes per system. The exception is the `al_slab` and `na`
sweeps, estimated at 30–40 min each.

## Files

| file | content |
|---|---|
| `cbh_proto.py` | systems, Harris/standard forces, rigid CBH, TF screening, one-centre term, state vector, DIIS, Broyden, ψ convergence in frozen V |
| `harris_base.py` | standard vs Harris base, ± rigid CBH, α |
| `exact_drho.py` | Si₈: exact FD ∂ρ/∂R vs rigid, channel split, standard base |
| `exact2.py` | all atoms: Harris base + rigid / exact CBH, per spin |
| `practical.py` | GPAW criteria: 1e-6/1e-8 vs looser density + CBH; also SCF helper for `sweep.py` |
| `sweep.py` | eigenstates × density grid |
| `cbh_all.py` | standard-base variant table (4.2) |
| `legacy/cbh_diag*.py` | FD-era diagnostics against an unpreserved revision of `cbh_proto.py`; do not run |
| `output/exact2*.log` | 3.2. `exact2.log` holds H₂O and SO₂ plus the initial OF₂/NO₂ failures (normalisation assert, spin D reshape), fixed and rerun in `exact2_of2.log` and `exact2_no2.log` |
| `output/prac_*.log` | 3.3 |
| `output/sweep_*.log` | 3.4 |

Tables in 3.1, 4.1 and 4.2 and the Si₈ result in 3.2 come from terminal output of the listed
scripts, which was not saved to files.
