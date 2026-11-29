# GPAW meta-GGA: negative pseudo-density, SCF failures and grid effects

## Summary

1. **Negative pseudo-cores break meta-GGAs in vacuum.**
   - GPAW builds the pseudo-core densities ñ_c and τ̃_c on the coarse plane-wave sphere (2·E_cut). There
     they ring negative over about half the cell.
   - In vacuum the total ñ and τ̃ go negative. GPAW raises n to 10⁻¹⁰ but passes σ and τ unchanged, so
     libxc returns ∂e/∂τ ≈ −100. The kinetic operator −½∇·((1+∂e/∂τ)∇) then changes sign locally.
   - Symmetry forces ∇ñ = 0 at the cell-edge points, which exposes this. Without symmetry, round-off
     hides it.
   - Results: LAK enters a 2-cycle, both TPSS implementations diverge, and r2SCAN converges 0.30 meV too
     high.
2. **The fix: build ñ_c and τ̃_c on the fine grid for the xc input, and keep a vacuum mask.** The
   fine-grid cores are sampled from the radial splines in real space: O(N) and ≥ 0. The mask sets every
   xc output to 0 where ñ < 10⁻¹⁰.
   - LAK, r2SCAN, libxc TPSS and GPAW's native TPSS all converge with symmetry on.
   - Energies match symmetry off to within 15–50 µeV.
   - Accuracy improves: stock carries a core-truncation error of 0.35 meV per C at 800 eV, which falls to
     0.002 meV at 1600 eV.
   - No measurable run-time cost.
   - Forces and stress still need the matching core terms (not done).
3. **Do not clip the cores.** Clipping shifts E by about 5 meV per C at 800 eV, and the shift is not
   additive (1.1 meV error in the methane-dimer E_int). It also depends on the environment: 5.4 meV per
   C in a molecule, 1.0 meV per C in diamond.
4. **The orientation eggbox comes from meta-GGA xc quadrature, not the cores.** Benzene at 500 eV moves
   by 5.8 meV with LAK (PBE 1.3, r2SCAN 2.2), and by 1.5 meV at h = 0.14 Å. Use h ≤ 0.14 Å for LAK.

## Reproduce

CH4 (24 symmetry operations), 2 Å vacuum, PW 800 eV, 35³ grid, other `gpaw.dft` settings default.

```
OMP_NUM_THREADS=1 python mwe.py    # serial, ~3 min
```

| case | result |
|---|---|
| LAK, symmetry on | 2-cycle: E alternates −24.556784 / −24.557787 eV |
| LAK, `symmetry='off'` | converged, 12 iterations, −24.556789 eV |
| r2SCAN, symmetry on | converged, −24.858047 eV (symmetry off: −24.858346) |
| TPSS, symmetry on / off | diverges |

GPAW master d1337a4ced (26.7.1b1, new code path), libxc master a44ece69, ASE 3.30.0, numpy 2.4.6,
Python 3.11.

## Mechanism

1. **The pseudo-cores ring.** Valence ñ = Σf|ψ̃|² and τ̃ = ½Σf|∇ψ̃|² are non-negative. ñ_c and τ̃_c are
   positive radial splines, but GPAW builds them from their Fourier transforms cut off sharply at
   G²/2 ≤ 2·E_cut (`interpolation_desc`, `gpaw/new/pw/builder.py:76`). That truncation rings: Gibbs
   ringing, deterministic rather than noise.
2. **Ringing beats the valence tail far from atoms.** It decays algebraically and the valence tail
   decays exponentially, so at the cell edges the total ñ and τ̃ go negative.
3. **GPAW clips n only.** The C bridge raises n to NMIN = 10⁻¹⁰ but passes σ and τ unchanged
   (`c/xc/libxc.cpp:295`).
4. **Symmetry sets σ to 0 there.** The cell-edge points are fixed points of the symmetry operations, so
   ∇ñ = 0 (σ ≈ 10⁻³², s ≈ 4×10⁻⁴). libxc sees n = 10⁻¹⁰, s ≈ 0, τ < 0 and returns ∂e/∂τ = −115 (LAK) or
   −71 (r2SCAN), with ∂e/∂σ ≈ 10¹¹.
5. **τ̃ is not mixed.** Under LAK those points alternate between τ̃ = −4.4×10⁻⁵ (∂e/∂τ = −115) and
   +1.8×10⁻⁴ (∂e/∂τ = 0), which is the 2-cycle. Under r2SCAN they stay at −71, which converges but biases
   E by 0.30 meV.
6. **Without symmetry the problem is hidden.** Round-off gives σ ≈ 10⁻²⁰, so s ≈ 420 and ∂e/∂τ ≈ 0.
7. **TPSS fails at real density.** It has a 1/τ singularity, and both kernels blow up at the first xc
   call at ñ = 7.5×10⁻⁴ with τ̃ ≈ −10⁻⁵: ∂e/∂τ is 5×10²⁵ in the native kernel and 4×10⁵ in libxc.

Sign at each stage (`probe_negative_n.py`): CH4 box; coarse grid 42,875 points, fine grid 343,000.

| quantity | min | negative points |
|---|---|---|
| valence ñ, coarse | +1.2×10⁻⁷ | 0 |
| ñ_c, coarse | −5.7×10⁻⁶ | 20,858 |
| ñ passed to libxc, fine | −3.0×10⁻⁶ | 565–629 |
| valence τ̃, coarse | +4.4×10⁻⁷ | 0 |
| τ̃_c, coarse | −7.6×10⁻⁵ | 20,874 |
| τ̃ passed to libxc, fine | −3.5×10⁻⁵ | ~14,000–15,000 |

## Fix

**Fine-grid cores** (`probe_finecore.py`). For the xc input only, replace the interpolated coarse cores
with ñ_c and τ̃_c evaluated on the fine grid. The coarse cores stay in place for the Hartree term, the
zero potential and the kinetic-energy correction.

The cores can be evaluated in either of two ways:

- **PW fine sphere (≈ 8·E_cut):** ringing is about 80× smaller.
- **Real space (`REALSPACE=1`):** the radial splines are sampled directly, so the cost is O(N) and the
  values are exactly ≥ 0.

The two agree to within about 10 µeV.

| CH4 2 Å, 800 eV, symmetry on, no mask | stock | fine-grid cores | fine-grid cores, symmetry off |
|---|---|---|---|
| LAK | 2-cycle | −24.556426 (12 it) | −24.556441 |
| r2SCAN | −24.858047 | −24.857299 (11 it) | −24.857319 |
| libxc TPSS | diverges | −25.983814 (12 it) | |
| GPAW native TPSS | diverges | −25.983813 (12 it); real space −25.983821 | −25.983821 (real space) |
| negative fine-grid ñ / τ̃ points | 565 / ~14,000 | 0 / 0 | |

| test | stock | fine-grid cores |
|---|---|---|
| LAK E − stock at 800 / 1200 / 1600 eV (symmetry off) | | +0.348 / +0.068 / +0.002 meV |
| methane dimer E_int, 3 Å vacuum | −26.145 meV | −26.368 (PW sphere), −26.371 (real space) |
| negative ñ points in the dimer / monomer box | 277,924 / 496,161 | 178 / 9,855 (real space) |
| diamond C₈ vacancy E_f (3×3×3 k) | 6.5696 eV | 6.5684 eV |
| wall time for the same runs | | equal within noise; build < 0.1 s |

- The stock-to-fine gap closes with cutoff, and the two fine-grid variants agree. So the shift is
  stock's own truncation error, not an artifact of the patch.
- In bigger vacuum, interpolating the valence density onto the fine grid still leaves some negative
  points. The **mask** handles them: where ñ < 10⁻¹⁰, set e = v = ∂e/∂σ = ∂e/∂τ = 0
  (`probe_vacuum_mask.py`). With stock cores, the mask alone fixes LAK and r2SCAN (−24.556787 and
  −24.858343 eV) but not TPSS.
- **Cost.** The real-space build is O(N). The PW-sphere build is O(N_atoms × N_G), about +20% on the
  existing compensation-charge evaluation on the same sphere. Both run once per geometry.
- **Not done:** the nonlinear-core-correction forces and stress, ∫ v_xc ∂ñ_c/∂R and the τ̃_c analogue,
  still use the coarse cores. They must be moved to the fine-grid cores before relaxations or MD.

Upstream patch:

1. Evaluate ñ_c and τ̃_c on the fine grid for xc, with matching force and stress terms.
2. In `c/xc/libxc.cpp`, zero the outputs where n < NMIN instead of clipping n.

## What does not work

| attempt | result |
|---|---|
| clip τ to τ_W, or floor it at 10⁻⁷ | τ_W: same ∂e/∂τ = −115 (libxc already floors α); 10⁻⁷: ∂e/∂σ stays ≈ 10¹¹ |
| hard τ ≥ τ_W floor on the fine grid, plus the mask | native TPSS converges; libxc TPSS still fails; LAK breaks (its α = 0 kink) |
| clip σ to 8nτ | that is libxc's Fermi-hole-curvature mode, which GPAW disables (discontinuous derivatives) |
| Pulay mixer, β = 0.08 or 0.02 | same cycle: τ̃ is never mixed |
| **clip ñ_c and τ̃_c to ≥ 0** (`probe_coreclip.py`) | converges, but see below |

Clipping the cores:

- **With rescaling** to keep the integral: E shifts by about 25 meV.
- **Without rescaling:**
  - E shifts by about +5.1 meV per C at 800 eV, falling to +2.6 and +1.3 meV at 1200 and 1600 eV.
  - Not additive: the methane-dimer E_int moves from −26.14 to −27.28 meV.
  - Not transferable: CH4 boxes of 2, 3 and 4 Å shift by 5.1–5.6 meV, diamond by 1.04 meV per atom. The
    diamond vacancy E_f moves only 0.46 meV.
  - The ringing, band-limited core is the consistent object, and clipping adds content above the cutoff.

Apodizing the cores instead (`core_apodization.py`): to suppress the ringing, a window has to reshape
ñ_c by 20–70 % of its peak. The 3-D Fejér window (ball autocorrelation) is strictly positive but
reshapes it by 41 %. That makes apodization a change to the dataset, valid only if the PAW sphere uses
the same function.

## Eggbox

Orientation dependence of benzene in a fixed 11 Å cube, 500 eV (`eggbox_xc_compare.py`,
`probe_finecore.py`):

| | as built vs a generic rotation |
|---|---|
| PBE | 1.27 meV |
| r2SCAN | 2.15 meV |
| LAK, stock cores | 5.79 meV |
| LAK, fine-grid cores (PW sphere / real space) | 5.99 / 6.03 meV |
| LAK, stock cores, 80³ grid (h = 0.14 Å) | 1.53 meV |

- The cause is the meta-GGA xc quadrature on the real-space grid. LAK, with its sharp α dependence, is
  the worst.
- The cores contribute nothing to it.
- CH4 translation by fractions of the grid spacing: 0.28 meV with stock cores, 0.61 meV with fine-grid
  cores, which have a sharper integrand.
- Benchmarks with rigid fragments in the same cell cancel this. Crystal-versus-molecule comparisons need
  h ≤ 0.14 Å.

## Secondary findings

- **LAK has a kink at α = 0** (`xc_alpha_sign.py`). Its ∂e/∂τ is exactly 0 for α ≤ 0 and finite for
  α > 0 (exchange and correlation both), consistent with α being floored. r2SCAN is smooth there. Near
  0⁺, f_x(α) = 1 − 0.336 α + O(α²). The kink matters only under a hard τ floor.
- **Scaling** (`xc_tail_scaling.py`). At fixed s and α, exchange ∂e/∂τ scales as n^(−1/3). Real
  exponential tails have large s, so ∂e/∂τ is small there; the danger is low n together with low s.
- **TPSS without fixes.** libxc TPSS converges with symmetry off (−25.983866 eV). GPAW's `'TPSS'` is a
  separate native C kernel (`gpaw/xc/__init__.py:122`) and diverges even with symmetry off.

## Related work

N.A.W. Holzwarth, Comput. Phys. Commun. 243, 25 (2019). It treats negative xc density arguments in the
Kresse form of PAW: negative compensation charges inside the augmentation spheres, at LDA/GGA level, and
leaves meta-GGAs open. The fix there is a dataset condition, ñ_c + n̂ ≥ 0. The same principle applies
here: the xc input has to be non-negative by construction.

## Open

- Why only some grids stall: 35³ and 36³ at 800 eV, and 28³ at 500 eV.
- Forces and stress with fine-grid cores.
- Spin-polarized and k-point systems; slabs with vacuum.

## Files (`probe/`)

| script | outputs | content |
|---|---|---|
| `probe_sym.py`, `probe_trace.py` | `probe_summary.txt`, `trace_summary.txt` | which symmetrization triggers the cycle; per-iteration fields; mixer |
| `probe_negative_n.py` | `negative_n_output.txt` | sign of ñ and τ̃ at each stage |
| `probe_alpha_flip.py`, `xc_edge_input.py`, `xc_clip_options.py` | `alpha_flip_*.txt`, `xc_edge_input_output.txt`, `xc_clip_options_output.txt` | the cell-edge point and libxc's response |
| `probe_vacuum_mask.py` | `vacuum_mask_output.txt`, `r2scan_symoff_output.txt`, `tpss_mask_output.txt`, `taufloor_output.txt` | the mask, and τ floors |
| `probe_tpss.py` | `tpss_probe_output.txt`, `tpss_libxc_probe_output.txt`, `libxc_tpss_stock_output.txt` | where TPSS blows up |
| `probe_coreclip.py`, `probe_clip_differences.py`, `probe_vacancy.py` | `coreclip_*.txt`, `clip_diff_*.txt`, `vacancy_output.txt` | core clipping (rejected) |
| `core_apodization.py` | `core_apodization_output.txt`, `core_fine_sphere_output.txt` | radial ringing for each window and sphere |
| `probe_finecore.py` | `finecore_*.txt` | fine-grid cores (the fix) |
| `eggbox_xc_compare.py` | `eggbox_*.txt` | translation and orientation eggbox |
| `probe_fix.py`, `xc_alpha_*.py`, `xc_tail_scaling.py` | `fix_summary.txt`, `valid_summary.txt`, `*_output.txt` | earlier cut test; the LAK kink; scaling |
