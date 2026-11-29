# GPAW: LAK meta-GGA SCF fails to converge under point-group symmetrization (MWE + root cause)

## The issue

Symmetric CH4 has 24 point-group operations. In a 2 Å-vacuum box at PW 800 eV, with every other
setting at the `gpaw.dft` defaults (PPCG, MSR1 mixer, default convergence, default 35³ grid), LAK
never converges:

- the SCF falls into a **period-2 limit cycle**. The energy alternates between −24.556784 and
  −24.557787 eV every iteration, and the eigenstate residual between 10^−2.67 and 10^−2.16;
- the energy column shows "c" only because the energy criterion is 0.5 meV per electron, i.e. 4 meV
  for CH4, which is wider than the 1 meV swing (an earlier version of this README misread that as a
  converged energy);
- with `symmetry='off'` the same calculation converges in 12 iterations, to −24.556789 eV;
- r2SCAN converges with symmetry on.

## Reproduce

```
OMP_NUM_THREADS=1 python mwe.py        # serial, ~3 min; writes one GPAW log per case
```

Expected output (`mwe_output.txt`):

| case | result | last iteration |
|---|---|---|
| LAK, symmetry on | not converged in 40 iterations | 2-cycle, eigst −2.67 / −2.16 |
| LAK, `symmetry='off'` | converged | eigst −8.28, dens −6.50 |
| r2SCAN, symmetry on | converged | eigst −7.66, dens −6.12 |
| TPSS, symmetry on | diverges | E −6×10³⁰ eV |
| TPSS, `symmetry='off'` | diverges | E −2×10⁷ eV |

Environment: GPAW master d1337a4ced (26.7.1b1, new code path), libxc master a44ece69, ASE 3.30.0,
numpy 2.4.6, Python 3.11. The cycle also reproduces on 8 MPI ranks and with Davidson.

## Root cause

In short: libxc's LAK has a jump in ∂e/∂τ at α ≈ 0, which is where vacuum tails sit. GPAW never mixes τ̃,
so vacuum grid points hop across the jump every iteration. Symmetrizing ñ decides, grid by grid,
whether any points land right on it.

All probes are in `probe/`. Each script runs serially in about 40 s per case, and its output is
saved next to it.

### 1. Symmetrizing ñ alone causes it (`probe_sym.py` → `probe_summary.txt`)

For a Γ-only molecule, `gpaw.new` uses the symmetry operations only in `Density.symmetrize`, which
projects ñ, τ̃ and D_asii. Turning each projection on separately:

| symmetrized | result |
|---|---|
| ñ, τ̃, D (stock) | 2-cycle |
| ñ, D | 2-cycle |
| ñ only | 2-cycle |
| τ̃ only | converged, 12 iterations |
| D only | converged, 12 iterations |
| nothing | converged, 12 iterations |

The projection is tiny: before symmetrization, the wavefunction-derived ñ is 1.6×10⁻⁶ asymmetric
(relative norm) and τ̃ 1.7×10⁻⁵.

### 2. The flip is in τ̃ and ∂e/∂τ in the vacuum (`probe_trace.py` → `trace_summary.txt`)

Snapshots of the fields at every iteration show:

- τ̃ and ∂e/∂τ in a clean 2-cycle: |X_k − X_{k−1}| is much larger than |X_k − X_{k−2}|.
- The largest ∂e/∂τ flip at a cell-face vacuum point, grid index (17, 0, 0), where ñ = −1.6×10⁻⁶ and
  τ̃ swings between +1.7×10⁻⁴ and −2.7×10⁻⁵. Points with ñ < 10⁻⁵ carry 18.5 % of the ∂e/∂τ flip.
- The same cycle with the Pulay mixer at β = 0.08 or β = 0.02. The density mixer only handles ñ and
  D_asii (`gpaw/mixer/multi.py`); τ̃ is recomputed from the wavefunctions every iteration and never
  mixed. The loop τ̃ → ∂e/∂τ → H → ψ → τ̃ is therefore undamped.

### 3. libxc LAK's ∂e/∂τ jumps at α ≈ 0 (`xc_alpha_*.py`)

The steepest change in α of LAK's ∂e/∂τ is always at α = 0, and on a log scale it is a jump, not a
smooth steep rise. ∂e/∂τ in Ha·bohr² at n = 10⁻⁶, s = 1 (`xc_alpha_jump_output.txt`):

| functional | α = 0 | α = 10⁻¹⁰ | α = 10⁻⁴ | α = 0.1 |
|---|---|---|---|---|
| LAK x + LAK c | 0.000 | −2.217 | −2.217 | −2.418 |
| LAK x + r2SCAN c | −3.120 | −1.647 | −1.647 | −1.596 |
| r2SCAN x + LAK c | +2.235 | −1.455 | −1.455 | −1.954 |
| r2SCAN x + r2SCAN c | −0.885 | −0.885 | −0.885 | −1.132 |

- **Both LAK components jump.** Exchange and correlation each jump; at n = 10⁻³, s = 3 the jump is
  between α = 10⁻¹⁰ and 10⁻⁸. That location looks like an internal clamp on 1 − τ_W/τ near 10⁻¹⁰.
- **The jump grows in the vacuum.** It scales like n^(−1/3), so it is largest at low density.
- **Vacuum tails sit on the jump.** They are dominated by a single orbital, so τ ≈ τ_W and α ≈ 0.
- **LAK is far steeper than r2SCAN.** At finite s, the largest |∂(∂e/∂τ)/∂α| of LAK is 100–400× that
  of r2SCAN (`xc_alpha_fine_output.txt`).
- **GPAW clips inconsistently.** It clips n to `NMIN = 1e-10` before calling libxc but passes σ and τ̃
  through unchanged (`c/xc/libxc.cpp:295`), and it disables libxc's Fermi-hole-curvature enforcement.

### 4. Why symmetrizing ñ triggers it, and why only on some grids

τ_W = |∇ñ|²/8ñ is very sensitive to ñ wherever ñ is tiny. Projecting ñ changes τ_W there by order one
in relative terms, while the τ̃ projection is a 10⁻⁵ change. That decides whether a few
high-symmetry vacuum points sit on the α ≈ 0 switch, where they hop between the two branches every
iteration because τ̃ is never damped.

This explains the non-monotonic grid dependence:

- at 800 eV, the 35³ and 36³ grids stall, while 30³ and 40³–70³ converge;
- at 500 eV, the 28³ grid stalls.

### 5. A fix that works (`probe_fix.py` → `fix_summary.txt`, `valid_summary.txt`)

| case | stock symmetry | ∂e/∂τ zeroed where ñ < 10⁻⁶ |
|---|---|---|
| LAK, 800 eV, 35³ | 2-cycle | converged in 12 iterations; E −24.556787, 2 µeV from `symmetry='off'` |
| LAK, 800 eV, 36³ | 2-cycle | converged in 12 iterations |
| LAK, 500 eV, 28³ | 2-cycle | converged in 12 iterations |
| r2SCAN, 800 eV | converged | converged; E moves by 0.3 meV |
| TPSS, 800 eV | diverges | diverges |

A cutoff at ñ < 10⁻⁵ gives the same result as 10⁻⁶. Clipping τ̃ ≥ 10⁻⁷ every iteration (`scf.py`
does it only once, before the loop) does not help.

TPSS is a different problem. Its ∂e/∂τ is about 3×10⁵ as τ → 0, a real 1/τ singularity, and the
density cutoff does not reach it.

## Candidate fixes

- **libxc:** make LAK's ∂e/∂τ, in both exchange and correlation, continuous as α → 0.
- **GPAW:** mix τ̃ together with ñ and D_asii, or apply a density cutoff to ∂e/∂τ as tested above.
- **Workaround for users:** `symmetry='off'`.

## Ruled out along the way

- **Eigensolver:** PPCG and Davidson cycle identically.
- **Gradient discretization:** finite-difference stencils of range 1–4 and an exact FFT gradient give
  the same result.
- **libxc MR !880** (an earlier α ≈ 0 fix): testing with it changed nothing.
- **α < 0 clipping:** the fraction of points with τ < τ_W is the same on grids that converge and grids
  that stall.
