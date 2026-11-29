# GPAW: LAK SCF does not converge with point-group symmetry

## Problem

CH4 (24 symmetry operations), 2 Å vacuum, PW 800 eV, 35³ grid, all other `gpaw.dft` settings default
(PPCG, MSR1 mixer). LAK falls into a period-2 cycle and never converges:

- the energy alternates between −24.556784 and −24.557787 eV every iteration;
- the eigenstate residual alternates between 10^−2.67 and 10^−2.16.

The energy column shows "c" because the criterion is 0.5 meV per electron (4 meV here). With
`symmetry='off'` the same run converges in 12 iterations to −24.556789 eV. r2SCAN converges either way.

## Reproduce

```
OMP_NUM_THREADS=1 python mwe.py    # serial, ~3 min
```

| case | result |
|---|---|
| LAK, symmetry on | not converged in 40 iterations (2-cycle) |
| LAK, `symmetry='off'` | converged |
| r2SCAN, symmetry on | converged |
| TPSS, symmetry on / off | diverges (separate problem, see below) |

GPAW master d1337a4ced (26.7.1b1, new code path), libxc master a44ece69, ASE 3.30.0, numpy 2.4.6,
Python 3.11. Also reproduces on 8 MPI ranks and with Davidson.

## Cause

LAK's ∂e/∂τ is exactly zero for α ≤ 0 and finite for α > 0. GPAW does not mix τ̃, so vacuum points
where α is near zero switch between the two values every iteration. Symmetrizing ñ changes α at
those points enough to start the cycle on some grids.

Scripts and outputs are in `probe/`. Each case takes about 40 s serially.

**1. Symmetrizing ñ alone causes it** (`probe_sym.py`, `probe_summary.txt`). For a Γ-only molecule
the symmetry operations are used only in `Density.symmetrize`, which projects ñ, τ̃ and D_asii.

| symmetrized | result |
|---|---|
| ñ, τ̃, D (stock) | 2-cycle |
| ñ, D | 2-cycle |
| ñ | 2-cycle |
| τ̃ | converged, 12 iterations |
| D | converged, 12 iterations |
| none | converged, 12 iterations |

Before projection, ñ is asymmetric by 1.6×10⁻⁶ (relative norm) and τ̃ by 1.7×10⁻⁵.

**2. The cycle is in τ̃ and ∂e/∂τ in the vacuum** (`probe_trace.py`, `trace_summary.txt`).

- The largest flip in ∂e/∂τ is at a cell-face point between periodic images, grid index (17, 0, 0).
  There ñ = −1.6×10⁻⁶ and τ̃ swings between +1.7×10⁻⁴ and −2.7×10⁻⁵.
- Points with ñ < 10⁻⁵ carry 18.5 % of the ∂e/∂τ flip.
- The Pulay mixer at β = 0.08 and 0.02 gives the same cycle. The mixer handles only ñ and D_asii
  (`gpaw/mixer/multi.py`); τ̃ is recomputed from the wave functions each iteration.

**3. libxc LAK: ∂e/∂τ has a step at α = 0** (`xc_alpha_sign.py`). μ = ∂e/∂τ in Ha·bohr² at
n = 10⁻⁶, s = 1:

| functional | α = −10⁻⁶ | α = 0 | α = 10⁻¹⁰ | α = 10⁻² |
|---|---|---|---|---|
| LAK x | 0 | 0 | 1.473 | 1.530 |
| LAK c | 0 | 0 | −3.690 | −3.764 |
| r2SCAN x | 2.235 | 2.235 | 2.235 | 2.265 |
| r2SCAN c | −3.120 | −3.120 | −3.120 | −3.165 |

- The energy density is continuous, so e(τ) has a kink at τ = τ_W, consistent with α being floored at
  zero.
- At fixed s and α, exchange μ scales exactly as n^(−1/3) (`xc_tail_scaling.py`). The step is
  therefore largest at low density.
- In real exponential tails s grows as n^(−1/3), and μ is small there for both functionals. The
  dangerous points have low n and low s, such as density saddles between periodic images. A small
  box has many of them.
- GPAW's τ = ½ Σ f |∇ψ|², so the kinetic operator is −½∇·((1 + μ)∇). At n = 10⁻⁶, s = 1, LAK gives
  1 + μ = 1 for α ≤ 0 and −1.2 for α > 0. The local kinetic coefficient changes sign across the step.
- GPAW clips n to 10⁻¹⁰ before libxc but passes σ and τ unchanged (`c/xc/libxc.cpp:295`), and
  disables libxc's Fermi-hole-curvature check. In the vacuum, α is effectively noise around zero.

**4. Grid dependence.** τ_W = |∇ñ|²/8ñ is very sensitive to ñ where ñ is small, so the
ñ projection decides which vacuum points land near α = 0. The stall is non-monotonic in the grid:
at 800 eV, 35³ and 36³ stall while 30³ and 40³–70³ converge; at 500 eV, 28³ stalls.

## Workaround tested

Zero ∂e/∂τ where ñ < 10⁻⁶ (`probe_fix.py`, `fix_summary.txt`, `valid_summary.txt`):

| case | stock | ∂e/∂τ = 0 where ñ < 10⁻⁶ |
|---|---|---|
| LAK, 800 eV, 35³ | 2-cycle | converged, 12 iterations, 2 µeV from `symmetry='off'` |
| LAK, 800 eV, 36³ | 2-cycle | converged, 12 iterations |
| LAK, 500 eV, 28³ | 2-cycle | converged, 12 iterations |
| r2SCAN, 800 eV | converged | converged, E shifted by 0.3 meV |
| TPSS, 800 eV | diverges | diverges |

The 0.3 meV shift comes from changing μ in H but not in E. A consistent version would blend e itself
(see below). Clipping τ̃ ≥ 10⁻⁷ every iteration does not help.

TPSS has a separate problem: ∂e/∂τ ≈ 3×10⁵ as τ → 0, a 1/τ singularity.

## Possible fixes

- libxc: continue LAK to α < 0 with its own α → 0⁺ expansion, so that ∂e/∂τ is continuous. The
  exchange switching function is f_x(α) = 1 − 0.336 α + O(α²) near 0⁺. A softplus clamp of α also works.
- GPAW: in low density, blend the functional smoothly toward its α = 0 form, e.g.
  e = S(ñ) e(ñ, σ, τ̃) + (1 − S(ñ)) e(ñ, σ, α = 0). Include S′(ñ) in v_xc so that E, v and μ stay
  consistent. μ then goes to zero in the vacuum and 1 + μ stays positive.
- GPAW: mix τ̃ together with ñ and D_asii.
- Users: `symmetry='off'`.

## Ruled out

- Eigensolver: PPCG and Davidson behave the same.
- Gradient: finite-difference stencils of range 1–4 and an exact FFT gradient behave the same.
- libxc MR !880, an earlier α ≈ 0 fix: no change.
- α < 0 fraction: about 7 % of fine-grid points have τ < τ_W on both stalling and converging grids.
