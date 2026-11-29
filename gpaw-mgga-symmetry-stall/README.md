# GPAW: LAK SCF does not converge with point-group symmetry

## Problem

CH4 (24 symmetry operations), 2 Å vacuum, PW 800 eV, 35³ grid, other `gpaw.dft` settings default
(PPCG, MSR1). LAK enters a period-2 cycle:

- the energy alternates between −24.556784 and −24.557787 eV;
- the eigenstate residual alternates between 10^−2.67 and 10^−2.16.

The "c" flag on the energy is set because the criterion is 4 meV here. `symmetry='off'` converges in
12 iterations to −24.556789 eV. r2SCAN converges with symmetry on.

## Reproduce

```
OMP_NUM_THREADS=1 python mwe.py    # serial, ~3 min
```

| case | result |
|---|---|
| LAK, symmetry on | not converged in 40 iterations |
| LAK, `symmetry='off'` | converged |
| r2SCAN, symmetry on | converged |
| TPSS, symmetry on / off | diverges (unrelated, see end) |

GPAW master d1337a4ced (26.7.1b1, new code path), libxc master a44ece69, ASE 3.30.0, numpy 2.4.6,
Python 3.11. Also reproduces on 8 MPI ranks and with Davidson.

## Cause

1. The pseudo-core densities ñ_c and τ̃_c are negative over about half the cell. This is ringing in
   their plane-wave representation. The valence parts Σf|ψ̃|² and ½Σf|∇ψ̃|² are positive everywhere.
2. Far from the atoms the ringing is larger than the valence tail, so ñ < 0 at 565 of 343,000
   fine-grid points (the cell-edge midpoints between periodic images), and τ̃ < 0 at about 14,000.
3. GPAW clips n to 10⁻¹⁰ before calling libxc, but passes σ and τ unchanged (`c/xc/libxc.cpp:295`).
4. With symmetry, the cell-edge points map onto themselves, so ∇ñ = 0 there and σ ≈ 10⁻³².
   libxc then sees n = 10⁻¹⁰, s ≈ 0, τ < 0 and returns μ = ∂e/∂τ = −115 (LAK) or −71 (r2SCAN).
5. GPAW's τ is ½Σf|∇ψ|², so the kinetic operator is −½∇·((1 + μ)∇). At those points 1 + μ ≪ 0.
6. τ̃ is not mixed. Under LAK, the cell-edge points alternate between τ̃ = −4.4×10⁻⁵ (μ = −115) and
   +1.8×10⁻⁴ (μ = 0). Under r2SCAN they stay at μ = −71 and the SCF converges.
7. Without symmetry, round-off leaves σ ≈ 10⁻²⁰. Divided by the clipped n, that gives s ≈ 400,
   where μ ≈ 0. The bad input is still there, but its effect is hidden.

## Evidence

All scripts are in `probe/`, with their output next to them. Each case takes about 40 s serially.

**Sign of ñ and τ̃ at each stage** (`probe_negative_n.py`, `negative_n_output.txt`). The rows are
identical in the r2SCAN, LAK-with-symmetry and LAK-without-symmetry runs, except where a range is
given:

| stage | min | negative points |
|---|---|---|
| valence ñ (coarse grid) | +1.2×10⁻⁷ | 0 / 42,875 |
| pseudo-core ñ_c (coarse) | −5.7×10⁻⁶ | 20,858 |
| ñ, valence + core (coarse) | −1.7×10⁻⁶ | 78–106 |
| ñ passed to libxc (fine) | −3.0×10⁻⁶ | 565–629 / 343,000 |
| valence τ̃ (coarse) | +4.4×10⁻⁷ | 0 |
| pseudo-core τ̃_c (coarse) | −7.6×10⁻⁵ | 20,874 |
| τ̃ passed to libxc (fine) | −3.5×10⁻⁵ | ~14,000–15,000 |

**Where the μ flip happens** (`probe_alpha_flip.py`; outputs `alpha_flip_LAK_sym.txt`,
`alpha_flip_LAK_off.txt`, `alpha_flip_R2SCAN_sym.txt`). Fine-grid point (35, 0, 0):

| run | σ | s | τ̃ | μ | share of the flip at ñ < 0 |
|---|---|---|---|---|---|
| LAK, symmetry on | 1.5×10⁻³² | 4×10⁻⁴ | −4.4×10⁻⁵ ↔ +1.8×10⁻⁴ | −115 ↔ 0 | 99.5 % |
| LAK, symmetry off | 1.5×10⁻²⁰ | 420 | −4.4×10⁻⁵ | 0 | none (no cycle) |
| r2SCAN, symmetry on | 1.5×10⁻³² | 4×10⁻⁴ | −1.7×10⁻⁵ | −71 | none (no cycle) |

**libxc at the cell-edge input** (`xc_edge_input.py`): n = 10⁻¹⁰ and σ = 10⁻³¹ in all four rows.

| functional | μ at τ = −4.3×10⁻⁵ | μ at τ = +1.8×10⁻⁴ |
|---|---|---|
| LAK x | 32.4 | 0 |
| LAK c | −147.3 | 0 |
| r2SCAN x | 64.3 | 0 |
| r2SCAN c | −135.3 | 0 |

**Which projection matters** (`probe_sym.py`, `probe_summary.txt`): symmetrizing only ñ reproduces
the cycle, while symmetrizing only τ̃ or only D_asii converges. Only ∇ñ enters σ.

**The mixer is not involved** (`probe_trace.py`, `trace_summary.txt`): the Pulay mixer at β = 0.08
and 0.02 cycles the same way. The mixer acts on ñ and D_asii, never on τ̃.

**Secondary: LAK has a kink in e(τ)** (`xc_alpha_sign.py`). LAK's μ is exactly 0 for α ≤ 0 and finite
for α > 0. At n = 10⁻⁶, s = 1 it is 1.47 (exchange) and −3.69 (correlation) just above zero; r2SCAN is
smooth there. The points where this kink switches carry less than 0.5 % of the flip, and the
workaround below does not touch them.

## Fix tested

Vacuum mask (`probe_vacuum_mask.py`, `vacuum_mask_output.txt`): where ñ < n_min on the fine grid,
set e = v = ∂e/∂σ = ∂e/∂τ = 0 instead of clipping n. The mask is keyed on ñ, which is mixed, so it
does not switch from one iteration to the next.

| case, symmetry on | stock | mask, n_min = 10⁻¹⁰ | mask, n_min = 10⁻⁶ |
|---|---|---|---|
| LAK, 800 eV, 35³ | cycle | −24.556787, 12 it | −24.556786, 12 it |
| LAK, 800 eV, 36³ | cycle | −24.556633, 12 it | −24.556632, 12 it |
| LAK, 500 eV, 28³ | cycle | −24.518995, 12 it | −24.518995, 12 it |
| r2SCAN, 800 eV | −24.858047 | −24.858343, 11 it | −24.858343, 11 it |

Reference: with `symmetry='off'` and no mask, LAK gives −24.556789 and r2SCAN −24.858346
(`r2scan_symoff_output.txt`).

The 1 + μ < 0 points therefore also bias a converged calculation. Stock r2SCAN with symmetry is
0.30 meV too high; the mask removes the error.

Patching inputs does not work (`xc_edge_input.py` and an inline check at n = 10⁻¹⁰, σ = 10⁻³²):

- Clipping τ to τ_W gives the same μ = −115 as τ < 0, because libxc already floors α.
- Flooring τ at 10⁻⁷ sets μ to 0, but ∂e/∂σ stays at about 10¹¹. Doing this on the coarse grid every
  iteration did not converge.
- Clipping σ is libxc's Fermi-hole-curvature mode, which GPAW disables because it makes the
  derivatives discontinuous.

## Possible fixes

- **Mask instead of clip** (tested above). In `c/xc/libxc.cpp`, zero all outputs where n < NMIN
  instead of raising n to NMIN. This matches the convention of returning zero for a non-positive
  density argument.
- **Keep the pseudo-cores non-negative.** Evaluate ñ_c and τ̃_c in real space from the radial splines,
  or clip them to ≥ 0 and renormalize.
- **Mix τ̃** together with ñ and D_asii.
- **libxc:** make LAK's μ continuous across α = 0. Near 0⁺, f_x(α) = 1 − 0.336 α + O(α²).
- **Users:** `symmetry='off'` avoids the trigger, but the bad input remains.

## Ruled out

- Eigensolver: PPCG and Davidson behave the same.
- Gradient: finite-difference stencils of range 1–4 and an exact FFT gradient behave the same.
- libxc MR !880: no change.

TPSS diverges with or without symmetry. Its μ ≈ 3×10⁵ as τ → 0, a separate 1/τ singularity.
