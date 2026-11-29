# GPAW: LAK meta-GGA SCF stalls under point-group symmetrization (MWE)

## The issue

Symmetric CH4 has 24 point-group operations. In a 2 Å-vacuum box at PW 800 eV, with every other
setting at the `gpaw.dft` defaults (PPCG, default convergence, default 35³ grid), LAK never converges:

- the eigenstate residual sticks at ~10^-2.7, while the energy is converged to ~1 µeV;
- with `symmetry='off'` the same calculation converges in ~15 iterations;
- r2SCAN converges with symmetry on.

## Reproduce

```
OMP_NUM_THREADS=1 python mwe.py        # serial, ~3 min; writes one GPAW log per case
```

Expected output (`mwe_output.txt`):

| case | result | last iteration |
|---|---|---|
| LAK, symmetry on | not converged in 40 iterations | E converged, eigst −2.67, dens −4.04 |
| LAK, `symmetry='off'` | converged | eigst −8.28, dens −6.50 |
| r2SCAN, symmetry on | converged | eigst −7.66, dens −6.12 |
| TPSS, symmetry on | diverges | E −6×10³⁰ eV |
| TPSS, `symmetry='off'` | diverges | E −2×10⁷ eV |

TPSS diverges with or without symmetry, so that is a separate problem in this small box, not part of
the LAK stall.

Environment: GPAW master d1337a4ced (26.7.1b1, new code path), libxc master a44ece69, ASE 3.30.0,
numpy 2.4.6, Python 3.11. The stall also reproduces on 8 MPI ranks.

## Possible causes we considered

Tested and ruled out:

- **Eigensolver.** PPCG and Davidson stall identically.
- **Gradient discretization.** Finite-difference stencils of range 1-4 for ∇n, and an exact spectral
  (FFT) gradient patched into `gpaw.xc.mgga`, all give the same stuck residual. So a mismatch between
  the finite-difference τ_W (from ∇n) and the spectral τ is not it.
- **α < 0 clipping.** About 7 % of fine-grid points have τ < τ_W, but that fraction is the same on
  grids that converge and grids that stall.
- **Plain grid resolution / aliasing of n and τ.** The stall is non-monotonic in the grid (800 eV:
  35³/36³ stall while 30³ and 40³-70³ converge; 500 eV: 28³ stalls), and every grid converges with
  symmetry off.
- **libxc LAK α ≈ 0 discontinuity.** The libxc master fix (MR !880) changes nothing.

Still open (best guess first):

1. **Symmetrization of τ̃ (or of ∂e/∂τ) is inconsistent with the energy.**
   - If the symmetrized kinetic-energy density, or its potential, does not match what the
     unsymmetrized wave functions produce, H is not the derivative of E. The energy then converges
     while the residual cannot.
   - Supporting this: at the symmetric position (24 ops) the LAK energy sits 0.24 meV above shifted
     positions (4 ops), while the shifted positions agree to 0.01 meV. PBE shows no such shift.
2. **Grid-dependent mapping of symmetry operations.** The stall appears only on particular grid sizes,
   so how the operations, with their fractional translations, map grid points for odd versus even N
   (and the box-centred atom) may enter through τ̃ symmetrization but not through ñ.
3. **A functional-specific amplifier.** r2SCAN does not stall on the same grids. LAK's sharper α
   dependence could amplify a small symmetrization inconsistency in τ̃ that r2SCAN's regularized α
   tolerates.

Suggested next checks:

- symmetrize ñ but not τ̃ (and the reverse);
- compare τ̃ before and after symmetrization on a stuck grid;
- finite-difference E against the gradient of an orbital rotation, to test whether H is consistent
  with E.
