# GPAW meta-GGA: negative pseudo-density reaches libxc

## Summary

- **Symptom.** LAK with point-group symmetry falls into a period-2 SCF cycle on some grids. r2SCAN
  converges, but its energy comes out 0.30 meV too high.
- **Cause.** Plane-wave ringing in the pseudo-core densities makes ñ and τ̃ negative at the
  cell-edge points between periodic images.
  - GPAW raises n to 10⁻¹⁰ before calling libxc but passes σ and τ unchanged, so libxc evaluates the
    functional on an unphysical input.
  - The result is μ = ∂e/∂τ ≈ −115 (LAK) or −71 (r2SCAN) and ∂e/∂σ ≈ 10¹¹.
  - Symmetry forces ∇ñ = 0 at those points, which exposes the bad input. Without symmetry,
    round-off in ∇ñ hides it.
- **Fix, tested.** Where ñ < 10⁻¹⁰, set e = v = ∂e/∂σ = ∂e/∂τ = 0 instead of clipping n. Every
  failing case then converges with symmetry on, and every energy is within 3 µeV of `symmetry='off'`.

## Reproduce

CH4 (24 symmetry operations), 2 Å vacuum, PW 800 eV, 35³ grid, other `gpaw.dft` settings default
(PPCG, MSR1).

```
OMP_NUM_THREADS=1 python mwe.py    # serial, ~3 min
```

| case | result |
|---|---|
| LAK, symmetry on | 2-cycle, not converged in 40 iterations |
| LAK, `symmetry='off'` | converged, 12 iterations, E = −24.556789 eV |
| r2SCAN, symmetry on | converged, E = −24.858047 eV (0.30 meV too high) |
| TPSS, symmetry on / off | diverges (unrelated, see below) |

In the LAK cycle, E alternates between −24.556784 and −24.557787 eV and the eigenstate residual
between 10^−2.67 and 10^−2.16. The "c" on the energy appears because the criterion is 4 meV.

GPAW master d1337a4ced (26.7.1b1, new code path), libxc master a44ece69, ASE 3.30.0, numpy 2.4.6,
Python 3.11. Also reproduces on 8 MPI ranks and with Davidson.

## Mechanism

1. The valence parts Σf|ψ̃|² and ½Σf|∇ψ̃|² are positive everywhere. The pseudo-core ñ_c and τ̃_c,
   evaluated through their plane-wave representation, ring negative over about half the cell.
2. Far from the atoms the ringing is larger than the exponentially decaying valence tail. ñ < 0 at
   565 of 343,000 fine-grid points (the cell-edge midpoints), and τ̃ < 0 at about 14,000.
3. GPAW evaluates xc on ñ + ñ_c (Blöchl form). The C bridge raises n to NMIN = 10⁻¹⁰ but passes σ and
   τ unchanged (`c/xc/libxc.cpp:295`).
4. The cell-edge points are fixed points of the symmetry operations, so the symmetrized ñ has
   ∇ñ = 0 there: σ ≈ 10⁻³², s ≈ 4×10⁻⁴. libxc sees n = 10⁻¹⁰, s ≈ 0, τ < 0 and returns
   μ = −115 (LAK) or −71 (r2SCAN), with ∂e/∂σ ≈ 10¹¹.
5. GPAW's τ is ½Σf|∇ψ|², so the kinetic operator is −½∇·((1 + μ)∇). At those points 1 + μ ≪ 0.
6. τ̃ is not mixed. Under LAK, the cell-edge points alternate between τ̃ = −4.4×10⁻⁵ (μ = −115) and
   +1.8×10⁻⁴ (μ = 0); this is the 2-cycle. Under r2SCAN they stay at μ = −71. That converges, but it
   biases E by 0.30 meV.
7. Without symmetry, round-off leaves σ ≈ 10⁻²⁰ at the same points. Divided by the clipped n, that
   gives s ≈ 420, where μ ≈ 0. The bad input is still present but has no effect.

Not established: why only some grids stall. At 800 eV, 35³ and 36³ stall while 30³ and 40³–70³
converge; at 500 eV, 28³ stalls.

## Evidence

Scripts and outputs are in `probe/`. Each case takes about 40 s serially.

**Sign at each stage of the density build** (`probe_negative_n.py`). The numbers are the same for
r2SCAN, LAK with symmetry and LAK without symmetry, except where a range is given.

| stage | min | negative points |
|---|---|---|
| valence ñ (coarse grid) | +1.2×10⁻⁷ | 0 / 42,875 |
| pseudo-core ñ_c (coarse) | −5.7×10⁻⁶ | 20,858 |
| ñ = valence + core (coarse) | −1.7×10⁻⁶ | 78–106 |
| ñ passed to libxc (fine) | −3.0×10⁻⁶ | 565–629 / 343,000 |
| valence τ̃ (coarse) | +4.4×10⁻⁷ | 0 |
| pseudo-core τ̃_c (coarse) | −7.6×10⁻⁵ | 20,874 |
| τ̃ passed to libxc (fine) | −3.5×10⁻⁵ | about 14,000–15,000 |

**The cell-edge point, fine grid (35, 0, 0)** (`probe_alpha_flip.py`).

| run | σ | s | τ̃ | μ | share of the μ flip at ñ < 0 |
|---|---|---|---|---|---|
| LAK, symmetry on | 1.5×10⁻³² | 4×10⁻⁴ | −4.4×10⁻⁵ ↔ +1.8×10⁻⁴ | −115 ↔ 0 | 99.5 % |
| LAK, symmetry off | 1.5×10⁻²⁰ | 420 | −4.4×10⁻⁵ | 0 | no cycle |
| r2SCAN, symmetry on | 1.5×10⁻³² | 4×10⁻⁴ | −1.7×10⁻⁵ | −71 | no cycle |

**libxc at that input** (`xc_edge_input.py`, `xc_clip_options.py`). n = 10⁻¹⁰, σ ≈ 10⁻³².

| τ passed | LAK μ | LAK ∂e/∂σ | r2SCAN μ | r2SCAN ∂e/∂σ |
|---|---|---|---|---|
| −4.3×10⁻⁵ (as now) | −115 | 4.6×10¹¹ | −71 | 1.1×10¹¹ |
| clipped to τ_W (α = 0) | −115 | 4.6×10¹¹ | −71 | 1.1×10¹¹ |
| floored at 10⁻⁷ | 0 | −1.4×10¹¹ | 0 | −6.4×10¹⁰ |
| +1.8×10⁻⁴ | 0 | | 0 | |

The LAK μ values split into exchange and correlation as 32.4 and −147.3 at τ < 0. For r2SCAN they
are 64.3 and −135.3.

**Which symmetrization matters** (`probe_sym.py`). Symmetrizing only ñ reproduces the cycle, while
symmetrizing only τ̃ or only D_asii converges. Only ñ determines σ.

**The density mixer is not involved** (`probe_trace.py`). The Pulay mixer at β = 0.08 and β = 0.02
cycles the same way. The mixer acts on ñ and D_asii, never on τ̃.

## Fix

**Mask instead of clip** (`probe_vacuum_mask.py`). Where ñ < n_min on the fine grid, set
e = v = ∂e/∂σ = ∂e/∂τ = 0. The mask is keyed on ñ, which is mixed, so it is stable across iterations.

| case, symmetry on | stock | mask, n_min = 10⁻¹⁰ | mask, n_min = 10⁻⁶ | `symmetry='off'`, no mask |
|---|---|---|---|---|
| LAK, 800 eV, 35³ | 2-cycle | −24.556787 (12 it) | −24.556786 (12 it) | −24.556789 |
| LAK, 800 eV, 36³ | 2-cycle | −24.556633 (12 it) | −24.556632 (12 it) | |
| LAK, 500 eV, 28³ | 2-cycle | −24.518995 (12 it) | −24.518995 (12 it) | |
| r2SCAN, 800 eV | −24.858047 | −24.858343 (11 it) | −24.858343 (11 it) | −24.858346 |

Upstream, the change belongs in `c/xc/libxc.cpp`: remember which points have n < NMIN, call libxc,
then zero all of their outputs.

**What does not work:**

- Clipping τ, either to τ_W or by flooring it at 10⁻⁷, every iteration on the coarse grid (table above).
- Clipping σ to 8nτ. That is libxc's Fermi-hole-curvature mode, which GPAW disables because it makes
  the derivatives discontinuous.
- A different mixer or a smaller β.

**Further hardening:**

- Keep ñ_c and τ̃_c non-negative on the grid, e.g. by evaluating them in real space from the radial
  splines, or by clipping and renormalizing. That removes the source.
- Mix τ̃ together with ñ and D_asii.
- Make LAK's ∂e/∂τ continuous across α = 0 (below).

## Secondary findings

**LAK has a kink in e(τ) at α = 0** (`xc_alpha_sign.py`, `xc_alpha_jump.py`). μ is exactly 0 for
α ≤ 0 and finite for α > 0: at n = 10⁻⁶, s = 1 it is 1.47 (exchange) and −3.69 (correlation) just
above zero. r2SCAN is smooth there. The points where this kink switches carry under 0.5 % of the flip
and are not touched by the mask. A C¹ continuation could use f_x(α) = 1 − 0.336 α + O(α²) near 0⁺.

**Scaling** (`xc_tail_scaling.py`). At fixed s and α, exchange μ scales exactly as n^(−1/3). In
exponential tails s grows as n^(−1/3) and μ decays for both functionals, so real tails are harmless.
The danger is low n combined with low s.

**TPSS** diverges with or without symmetry. Its μ ≈ 3×10⁵ as τ → 0, a separate 1/τ singularity.

## Ruled out earlier

- Eigensolver: PPCG and Davidson behave the same.
- Gradient: finite-difference stencils of range 1–4 and an exact FFT gradient behave the same.
- libxc MR !880: no change.

## Related work

N.A.W. Holzwarth, Comput. Phys. Commun. 243, 25 (2019). The same principle applies there: an xc
functional evaluated on a negative density argument gives a broken potential. Their case differs:

- the Kresse form, with ñ_c + n̂ inside the augmentation spheres;
- a negative compensation charge as the source;
- LDA/GGA only, with the meta-GGA case explicitly left open.

Their fix is a dataset condition, ñ_c + n̂ ≥ 0 for r ≤ r_c. Here the source is plane-wave ringing of
a positive pseudo-core in the vacuum, and τ makes the consequence much worse.

## Open

- Why only some grids stall.
- Whether more vacuum shrinks or grows the negative regions. Ringing decays algebraically and the
  valence tail exponentially; untested.
- Whether crystals and slabs have the same kind of points (high-symmetry sites far from atoms).

## Files

| script | output | content |
|---|---|---|
| `mwe.py` | `mwe_output.txt`, `*_sym-*.txt` | minimal reproduction |
| `probe/probe_sym.py` | `probe_summary.txt` | which symmetrization triggers the cycle |
| `probe/probe_trace.py` | `trace_summary.txt` | per-iteration fields, Pulay test |
| `probe/probe_negative_n.py` | `negative_n_output.txt` | sign of ñ and τ̃ at each stage |
| `probe/probe_alpha_flip.py` | `alpha_flip_*.txt` | fine-grid flip location, σ and s at the edge |
| `probe/xc_edge_input.py`, `xc_clip_options.py` | `*_output.txt` | libxc at the edge input |
| `probe/probe_vacuum_mask.py` | `vacuum_mask_output.txt`, `r2scan_symoff_output.txt` | the fix |
| `probe/probe_fix.py` | `fix_summary.txt`, `valid_summary.txt` | earlier cut: μ = 0 where ñ < 10⁻⁶ |
| `probe/xc_alpha_*.py`, `xc_tail_scaling.py` | `*_output.txt` | LAK α = 0 kink, scaling |
