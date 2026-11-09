# Rigid-molecule volume scans for a LiPF6 / EC:EMC electrolyte: does the augmentation itself help?

## Motivation: an open, publicly available dataset and protocol

This experiment builds on an open study whose data are public:

> I.-B. Magdău, D. J. Arismendi-Arrieta, H. E. Smith, C. P. Grey, K. Hermansson, G. Csányi,
> **"Machine learning force fields for molecular liquids: Ethylene Carbonate/Ethyl Methyl Carbonate binary solvent"**,
> *npj Computational Materials* **9** (2023). DOI: [10.1038/s41524-023-01100-w](https://doi.org/10.1038/s41524-023-01100-w) (open access, CC BY 4.0).
> Data, training/test sets (incl. volume scans and intra/inter-molecular splits), GAP potential and MD trajectories:
> Zenodo [10.5281/zenodo.8043753](https://doi.org/10.5281/zenodo.8043753).

We test two ideas from the paper:
1. **The scale separation.** Because intermolecular forces are small next to intramolecular ones, an overall force error says little about the quality of the intermolecular part.
2. **Rigid-molecule volume scans.** Rescaling the box while keeping every molecule's internal geometry fixed changes only the intermolecular distances.

We perform causal intervention studies to ask whether **volume scans themselves improve the intermolecular part of an MLIP**, or whether any extra data of the same size, be it copies, naively scaled frames or fresh MD, does just as well. The use case behind this is getting small energy differences right, such as Li⁺ binding to a carbonyl versus an ether oxygen, and EMC is a hard case because its two oxygen types behave similarly.

## Setup
- **Teacher and student:**
  - The teacher is PET-MAD-m (pet-jax), i.e. PET-MAD-1.6: r²SCAN, 102 elements, trained on MAD-1.6 (Malosso et al., arXiv:2603.02089). It has no explicit long-range dispersion correction, so we focus on student-teacher fidelity and not on the absolute correctness of energies and densities.
  - The student is an apax GMNN with r_max 5 Å, an identity readout with zero-initialised output, energy and force training only, `energy_regularisation 1e-5` and the Muon optimiser.
- **Boxes** (`scripts/build_mols.py`, `scripts/pack.py`): packmol with PBC builds boxes of 135–151 atoms with 10.8–12.5 Å cells at 1.10/1.20/1.30 g/cm³.
  - The main composition is 1 LiPF6 + 3 EC + 7 EMC by molecule count, with variants that drop the salt, use 2 LiPF6, use EC:EMC 4:6, swap one EMC for DMC, or add LiF or HF.
  - These variants make the composition matrix full rank (6 of 6 elements), so the per-element energy regression cannot collapse.
  - Every atom carries a `mol_id`.
- **Teacher MD** (`scripts/teacher_md.py`) aims at fast sampling for a dataset rather than at physics, with H mass 4 amu, dt 2 fs and a Langevin thermostat, running 0.5 ps per box at 300/400/500 K and saving a frame every 20 fs.
  - The s1 packings form the training base and the s2 packings are used only for validation and testing, while "fresh" reruns the s1 packings with a new seed at T + 50 K.
- **Rigid-molecule scans** (`scripts/volume_scan.py`) unwrap each molecule along its bond graph before scaling the centres of mass and the cell by s ∈ {0.95, 1.05, 1.10}, and we verify that internal geometry is preserved to 1e-8 Å. With `--affine` the script instead applies plain ASE scaling with `scale_atoms=True`, which stretches every bond too.

## The intervention (`scripts/make_arms.py`, `configs/arm_*.yaml`)
All arms have the same size and the same training recipe (200 epochs):

| arm | training set |
|---|---|
| `dup` | s1 MD + one unchanged copy of the source frame per scan (controls for dataset size and number of gradient steps) |
| `scan` | s1 MD + rigid-molecule volume scans of every 3rd frame |
| `aff` | s1 MD + affine (bond-stretching) scans of the same (frame, s) pairs |
| `fresh` | s1 MD + the same number of new teacher-MD frames (controls for "more teacher labels of any kind") |

**Test:** held-out s2 MD frames, plus rigid scans of the s2 frames.

**Metrics** (`scripts/eval_inter_intra.py`):
- Forces are split per molecule into translational (net force), rotational (net torque, from α = I⁻¹τ) and intramolecular (the rest) parts, as in Magdău et al.
- For each part and each molecule type (EC/EMC/DMC/PF6/Li/LiF/HF) we report the RMSE and the RMSE relative to the teacher's RMS, together with the per-atom energy error per scan factor.
- The decomposition is unit-tested: the parts sum to F, rigid-body forces give a zero intramolecular part, and forces with zero net force and torque give a zero intermolecular part.

**Solvation observable** (`scripts/solvation.py`): Li⁺ first-shell counts of carbonyl O vs ether O per solvent and of F per anion, compared between student and teacher MD.

## Side finding: molify `compress(freeze_molecules=True)` needs unwrapped input
- **The problem:** it computes each molecule's centre of mass on wrapped coordinates, so in small periodic boxes a bond that crosses the boundary changes by (1 − s)·L. On a 143-atom frame, 12–13 of 188 bonds changed, by up to −0.55 Å at s = 0.95 and +1.15 Å at s = 1.10, which corresponds to the change in cell edge length.
- **The workaround:** passing an unwrapped structure (e.g. via `molify.unwrap_structures`) makes it exact, with bond changes of 1e-15 Å and positions that match our scan to 2e-6 Å.
- **Suggested fix:** unwrap inside `compress`.

## Results (2026-10-21, one seed per arm)

**Headline (v1, isotropic scans; anisotropic general-strain scans do better still, see §5).**
- **Rigid-molecule volume scans give the same intermolecular-force gain on held-out MD as new teacher MD of the same size, at about 1/18 of the teacher calls,** and they are the only augmentation that keeps the energy flat across density.
- **Duplicating frames gives the lowest training loss but the worst test error, while bond-stretching (affine) scaling recovers only a third of the intermolecular gain.**

**Sizes.** Every arm has 441 s1 MD frames plus 399 extra, for 840 training frames trained for 200 epochs with the same recipe and seed. Validation uses 48 held-out s2 MD frames, and the test uses 393 held-out s2 MD frames plus 399 rigid scans of s2 frames; the s2 packings and trajectories are never seen in training.

### 1. Held-out MD frames (393): force-component RMSE in meV/Å (change vs `dup`)

| arm | translational | rotational | intramolecular | Li⁺ (all translational) | E MAE (meV/atom) |
|---|---|---|---|---|---|
| `dup` | 36.4 | 18.5 | 102.3 | 372 | 2.47 |
| `scan` | 24.5 (**−33 %**) | 14.4 (**−22 %**) | 93.8 (−8 %) | 240 (**−35 %**) | 2.31 |
| `aff` | 32.5 (−11 %) | 17.6 (−5 %) | 93.2 (−9 %) | 337 (−9 %) | 2.67 |
| `fresh` | 22.7 (**−38 %**) | 14.5 (**−22 %**) | 90.4 (−12 %) | 216 (**−42 %**) | 2.09 |

Teacher RMS of each component over all atoms: translational 53, rotational 42, intramolecular 970 meV/Å.

### 2. Held-out rigid scans of s2 (399): intermolecular forces and energy vs density

| arm | translational | rotational | E MAE at s = 0.95 / 1.05 / 1.10 (meV/atom) |
|---|---|---|---|
| `dup` | 48.1 | 24.8 | 3.05 / 2.57 / 3.66 |
| `scan` | 25.2 (**−48 %**) | 15.7 (**−37 %**) | **2.84 / 2.16 / 2.30** (flat) |
| `aff` | 32.6 (−32 %) | 19.4 (−22 %) | 3.40 / 2.57 / 2.80 |
| `fresh` | 31.5 (−35 %) | 19.2 (−23 %) | 2.49 / 2.37 / 3.19 |

The scan test set naturally favours the scan arm, since it is the same kind of augmentation. What matters is that fresh MD does *not* buy this density transferability.

### 3. Validation learning curves (`figs/arms_loss.png`)

| arm | final train loss | val E MAE (meV/atom, ≈143 atoms) | val F MAE (meV/Å) |
|---|---|---|---|
| `dup` | **0.0098** (lowest) | 1.84 | 66.9 (worst) |
| `scan` | 0.0148 | **1.51** (−18 %) | 60.5 (−10 %) |
| `aff` | 0.0175 | 1.78 (−3 %) | 60.7 (−9 %) |
| `fresh` | 0.0187 | 1.67 (−9 %) | **57.6** (−14 %) |

`dup` memorises, with the lowest training loss and the worst validation error. Validation loss creeps up slightly after epoch ~110 for every arm alike, a sign of mild overfitting at 200 epochs.

![learning curves](figs/arms_loss.png)

### 4. Cost: teacher calls per extra labelled frame

| arm | how the 399 extra frames were made | teacher calls | calls per frame | GPU wall time |
|---|---|---|---|---|
| `fresh` | 21 MD runs × (100 FIRE pre-relax + 250 MD steps); 441 frames, 399 used | ~7,350 | **~18** | ~25 min |
| `scan` | one call per rescaled frame, reusing MD frames already labelled for the base set | 399 | **1** | ~3 min |

The ~18× already flatters fresh MD, because our sampling is aggressive (H mass 4 amu, dt 2 fs, a frame every 20 fs). With conventional settings (0.5 fs steps, a frame every ≥50 fs, plus equilibration) new MD costs 100+ teacher calls per frame, so scans would be roughly 100× cheaper per frame for the same intermolecular gain.

### Reading
1. **Intermolecular forces are the weak part, as Magdău et al. found.** Relative RMSE on held-out MD is 0.08–0.10 for the intramolecular part but 0.35–0.68 for the translational and 0.29–0.45 for the rotational parts, and 0.50–0.86 for Li⁺.
   - A small overall force error therefore hides an intermolecular part that is barely learned, because the overall error is dominated by the ~20× larger intramolecular component.
2. **New data goes mostly into the weak part:** the best arms cut intermolecular error by 22–38 % but intramolecular error by only 8–12 %.
3. **Rigid scans match fresh MD on held-out MD frames at ~1/18 of the labelling cost,** and they clearly beat fresh MD away from the equilibrium density, with an energy error that stays flat to s = 1.10.
4. **Keeping molecules rigid matters.** Affine scaling of the same frames and factors gets about a third of the translational gain on MD frames (−11 % vs −33 %) and no energy gain, because it spends the extra frames on correlated bond stretches that the liquid never samples.
5. **Duplicates are not data:** they give the lowest training loss and the worst test error, buying fitting rather than information.
6. **Scans multiply MD rather than replace it,** since they need source frames, so the efficient recipe looks like a modest amount of MD plus several rigid scans per frame.

### Caveats
- **One seed per arm.** Differences of about 5 % (`scan` vs `fresh` on MD-frame forces, `scan` vs `aff` on intramolecular forces) are within plausible seed noise, whereas the −33 to −48 % intermolecular gains and the `dup` overfitting are large compared with it.
- **Teacher:** PET-MAD-1.6-m (r²SCAN, MAD-1.6, no explicit long-range dispersion), so this is a student-vs-teacher study rather than a statement about real electrolyte physics.
- **Short, fast-sampled MD** (0.5 ps per box, H mass 4, from packmol starts). The frames are not equilibrated, which is fine for labelled training and test data, but solvation statistics, the downstream target, have not yet been evaluated.
- **HF and LiF** have only 1–2 molecules per box, so their per-type numbers are noise.
- The validation per-atom energies assume ≈143 atoms per frame (boxes are 135–151), while the test tables use exact per-frame atom counts.

### 5. Anisotropic rigid scans: orthorhombic vs general strain (2026-10-22)
Two more arms are each dose-matched to `scan`, using the same source frames, the same s values with the same per-s counts (106 / 146 / 147) and the same volume change, det U = s³.

Centres of mass and cell move by U = expm(ln s · I + D), where D is traceless with its Frobenius norm fixed at 0.06 (about ±3.5 % per direction), and molecules stay rigid. The arms differ only in D (`scripts/volume_scan.py --aniso 0.06 --aniso_mode ...`):
- **`ortho`:** D is diagonal (stretch only), so the cell stays orthorhombic.
- **`gen`:** D is a general symmetric matrix (stretch + shear), so the cell becomes triclinic.

Each also has its own held-out s2 test set (`scripts/crossed_eval.sh`; raw output in `logs/eval/`).

![crossed heatmap](figs/crossed_heatmap.png)

`figs/crossed_heatmap.png` has one panel per metric, coloured by value ÷ best in that test column (white = best, darker = worse) and labelled with absolute values (`scripts/plot_crossed_heatmap.py`).

**Crossed evaluation, all atoms.** Each cell is translational / rotational / intramolecular force RMSE (meV/Å) / E MAE (meV/atom; for scan-type sets, the mean over s). Bold marks the best value in each column.

| arm \ test | MD (393) | isotropic scan (399) | ortho scan | general scan |
|---|---|---|---|---|
| `dup` | 36.4 / 18.5 / 102.3 / 2.47 | 48.1 / 24.8 / 112.9 / 3.09 | 50.6 / 26.6 / 116.8 / 3.09 | 48.9 / 25.5 / 114.5 / 3.05 |
| `scan` | 24.5 / 14.4 / 93.8 / 2.31 | 25.2 / 15.7 / 92.9 / 2.43 | 26.8 / 17.1 / 94.3 / 2.37 | 25.3 / 16.3 / 93.3 / 2.34 |
| `aff` | 32.5 / 17.6 / 93.2 / 2.67 | 32.6 / 19.4 / 96.2 / 2.92 | 35.2 / 21.6 / 98.0 / 2.90 | 32.6 / 20.2 / 96.7 / 2.84 |
| `fresh` | 22.7 / 14.5 / **90.4** / 2.09 | 31.5 / 19.2 / 96.1 / 2.68 | 34.9 / 21.5 / 99.6 / 2.66 | 33.4 / 20.3 / 97.9 / 2.67 |
| `ortho` | 23.7 / 14.5 / 92.4 / **2.04** | 25.2 / **15.2** / **91.2** / **2.22** | 26.0 / 16.0 / **91.7** / **2.15** | 25.3 / 15.9 / **91.3** / **2.12** |
| `gen` | **22.1** / **13.9** / 93.0 / 2.11 | **22.8** / **15.2** / 91.6 / 2.32 | **23.5** / **15.6** / 91.8 / 2.25 | **22.8** / **15.4** / 91.6 / 2.21 |

**Reading:**
- **General strain has the lowest intermolecular force error on every test set.** On held-out MD it edges out `fresh` (22.1 vs 22.7 translational, 13.9 vs 14.5 rotational) at about 1/18 of the teacher calls, which is −39 % translational vs `dup`, and on `scan`'s own isotropic test it beats `scan` (22.8 vs 25.2).
- **Orthorhombic strain gives the best energies** on all four test sets (2.04–2.22 meV/atom), with the flattest scan-energy curves.
- **Isotropic and anisotropic training transfer to each other's tests,** each being ~5–10 % better on its own kind, so anisotropy is the better bet overall.
- **`fresh` MD does not transfer off equilibrium,** at 31–35 translational on every scan-type test against 23–27 for any rigid-scan arm.
- **With one seed per arm,** gaps of ~5–10 % between the scan arms need the second seeds.
- **Superseded by the two-seed results in §7,** where the `ortho`-best-energy claim and the `gen`-beats-`fresh`-on-MD claim did not survive.

### 6. Error structure (held-out MD)

![component errors](figs/err_components_md.png)

**Least-squares slope of error vs teacher component** (student ≈ (1 + slope) × teacher; `figs/err_components_md.png`):

| arm | translational, all | translational, Li⁺ | rotational | intramolecular |
|---|---|---|---|---|
| `dup` | +0.044 | +0.107 | −0.082 | −0.007 |
| `scan` | +0.055 | +0.103 | −0.064 | −0.006 |
| `aff` | +0.068 | +0.143 | −0.052 | −0.005 |
| `fresh` | +0.044 | +0.101 | −0.060 | −0.005 |

- **Rotational slopes are negative,** which is ordinary regression to the mean of an MSE-optimal (conditional-mean) predictor with residual variance, where the slope against the target is ≈ −Var(ε)/Var(y); extra data reduces it.
- **Translational slopes are positive, which shrinkage cannot produce.** They reflect a systematic overestimate of net forces on molecules, ~5 % for the solvent and **10–14 % for Li⁺**, so the Li⁺–environment interaction is effectively too stiff. The augmentations reduce variance but not this bias.

![error vs magnitude](figs/err_vs_mag_md.png)

**Error vs component magnitude** (12 equal-count bins; `figs/err_vs_mag_md.png`):
- Translational error is flat up to ~100 meV/Å and then jumps to 120–200 meV/Å in the top bin, which is mostly Li⁺ and other ions; `gen` cuts that bin the most (0.58× `dup`).
- Rotational error grows steadily with magnitude, and `gen` is lowest in most bins (0.69–0.80×).
- For intramolecular error, `fresh` is best at large forces (0.86×) and the scan arms reach ~0.9×.

Plain parity plots are in `figs/parity_components_md.png`.

### 7. Two seeds per arm, and the pairwise energy-difference loss (2026-10-22)

**Pairwise loss (`pairwise_mse`, added to `apax/train/loss.py`; upstream in `model-and-perf-improvements` as `d8787dc9`).**
- With d_i the per-atom energy error of structure i in a batch, the term is the mean over all batch pairs of (d_i − d_j)². That equals 2N/(N−1) × the within-batch variance of d, so a batch-common error offset is invisible to it.
- It is added on top of the normal energy MSE with weight λ = 150 and `atoms_exponent: 0`, which puts about 3.8× extra weight on the within-batch error spread.
- We test two batching variants, both on the `gen` training data:
  - `genroll` uses random batches;
  - `genroll_pbp` uses pbp batching with size buckets of ratio 1.1, and since pbp buckets by neighbour-pair count, in these liquids it groups frames of similar density.

Held-out s2 data, mean of seeds 1 and 2 (seed 1 / seed 2 in brackets). Forces in meV/Å, E in meV/atom:

| arm | test MD trans | rot | intra | E | general-scan trans | rot |
|---|---|---|---|---|---|---|
| `scan` | 21.6 (24.5 / 18.8) | 14.3 | 95.2 | 2.19 (2.31 / 2.07) | 23.1 (25.3 / 20.8) | 16.5 |
| `fresh` | 22.4 (22.7 / 22.0) | 15.2 | **89.7** | 2.13 (2.09 / 2.17) | 31.7 (33.4 / 30.0) | 21.1 |
| `ortho` | 21.9 (23.7 / 20.1) | 14.6 | 94.6 | 1.92 (2.04 / 1.80) | 23.6 (25.3 / 21.9) | 16.3 |
| `gen` | 20.4 (22.1 / 18.6) | 13.9 | 94.8 | 2.09 (2.11 / 2.07) | 21.8 (22.8 / 20.8) | 15.6 |
| `genroll` | 20.4 (21.3 / 19.4) | 14.5 | 94.2 | 1.85 (1.88 / 1.83) | 21.0 (20.8 / 21.1) | 15.4 |
| `genroll_pbp` | **19.6** (20.1 / 19.0) | **13.4** | 93.0 | **1.85** (1.82 / 1.89) | **20.8** (21.0 / 20.6) | **14.6** |

**Reading:**
- **Seed noise is large.** One seed can move test-MD translational error by ±3 meV/Å (`scan`: 24.5 vs 18.8) and validation energy by ~25 %, so differences among `scan` / `ortho` / `gen` / `fresh` on MD-frame forces fall within it.
- **Two findings survive two seeds:** rigid scans beat fresh MD off equilibrium (general-scan translational 21–24 vs 31.7; rotational 15–16.5 vs 21.1), and fresh MD is best on intramolecular forces (89.7 vs 93–95).
- **The pairwise loss is the first energy effect consistent across seeds.**
  - Test-MD E is 1.85 for both `genroll` and `genroll_pbp`, with all four individual seeds at 1.82–1.89, against 2.09 for `gen` (2.11 / 2.07), a change of **−11 %**.
  - Force errors do not get worse, and `genroll_pbp` has the lowest translational and rotational errors in both seeds.
  - This happens even though the pairwise term is ~1e-4 of the loss at the end of training (§ on loss shares), so we treat it as promising but not settled, and λ, batch-size and batch-composition sweeps with 3–4 seeds are queued to stress-test it.
- **`mix`** (50/50 `ortho` + `gen` scans, dose-matched, seed 1) lands between its parents (test MD 23.4 / 14.1 / 94.9, E 2.16), with no sign that the strain types add up.

### 8. Energy-weighting arms (2026-10-22, one seed each)

Do the energies get better if we simply weight them more? We compare four arms on the `gen` data against the same `gen` seed (`configs/arm_gen_{cont,estage,estage_roll,ew100}.yaml`, `scripts/job_ew.sh`):
- `gen_cont`: `gen` plus 50 more epochs at the same weights, which controls for the extra epochs.
- `gen_estage`: plus 50 epochs with the energy weight ×300, like MACE's stage two.
- `gen_estage_roll`: the same plus the pairwise loss at λ = 3e3.
- `gen_ew100`: energy weight ×100 from the start.

Test MD (forces meV/Å, E meV/atom):

| arm | trans | rot | intra | E | vs `gen` E |
|---|---|---|---|---|---|
| `gen` (200 epochs) | 22.1 | 13.9 | 93.0 | 2.11 | — |
| `gen_cont` (+50) | **21.2** | **13.8** | 93.6 | **1.99** | −6 % |
| `gen_estage` (+50, E ×300) | 23.0 | 14.5 | 100.5 | 2.15 | +2 % |
| `gen_estage_roll` (+ pairwise 3e3) | 23.0 | 14.5 | 100.4 | 2.16 | +2 % |
| `gen_ew100` (E ×100 throughout) | 35.1 | 21.7 | 129.3 | 2.73 | +29 % |

- **Weighting energies up makes everything worse,** forces and energies alike. Each frame carries 3N ≈ 430 force labels against one energy, and the forces are energy gradients, so moving weight onto the single number throws away the denser signal; and because Muon follows only the direction of the summed gradient, a dominant term takes over completely.
- **The pairwise term does nothing under a ×300 energy weight,** where it is swamped.
- **The +50-epoch control is slightly better than `gen`,** so fixed-epoch comparisons should match total epochs.

The figure is `figs/err_components_ew.png`.

### 9. Stress tests: strain size, strain type, and new test sets (2026-10-23)

**New held-out test sets** (all from s2 MD, teacher-labelled; `scripts/job_stress_data.sh`, `scripts/swap_pairs.py`):
- `shear`: general strain at norm 0.08, volume unchanged.
- `uniax`: orthorhombic strain at norm 0.15, volume unchanged.
- `o12`, `g12`, `o20`, `g20`: scans at those norms.
- `shift`: new teacher MD at 1.00 / 1.40 g/cm³ and 300 / 600 K.
- `x2`: 286-atom boxes at 300 / 450 K.
- `swapall` / `swapemc`: carbonyl↔ether rigid swaps of the solvent bound to Li⁺, for energy-difference ordering (see §12).

**Arms:** strain norm 0.03 / 0.06 / 0.12 / 0.20 × orthorhombic or general, 4 seeds each, all dose-matched to 441 MD frames plus 399 scan frames with the isotropic `scan` arm's per-scale counts (`scripts/make_strain_arms.py`), while `fresh` and `scan` have 2 seeds. Below are seed means; full tables are in `logs/strain_ladder_summary.md`, with raw output in `logs/eval/`.

| metric (forces meV/Å, E meV/atom, swap ΔE meV) | fresh | g03 | gen (0.06) | g12 | **g20** | g20 vs fresh | g20 vs g12 |
|---|---|---|---|---|---|---|---|
| test MD trans | 22.4 | 20.9 | 19.7 | 19.1 | **18.0** | −20 % | −6 % |
| test MD intra | 89.7 | 95.2 | 93.9 | 92.2 | **86.9** | −3 % | −6 % |
| test MD E | 2.13 | 2.09 | 2.00 | 1.92 | **1.61** | −24 % | −16 % |
| uniax trans | 44.1 | 33.1 | 30.1 | 23.5 | **21.3** | −52 % | −9 % |
| shear trans | 26.2 | 21.8 | 20.4 | 19.4 | **18.5** | −29 % | −5 % |
| shift E | 1.42 | 1.34 | 1.50 | 1.49 | **0.96** | −32 % | −36 % |
| x2 E | 1.77 | 2.12 | 2.18 | 1.84 | **1.45** | −18 % | −21 % |
| swap ΔE, all | 309 | 280 | 254 | 193 | **159** | −49 % | −18 % |
| swap ΔE, EMC/DMC (Kendall τ) | 1219 (0.75) | 980 (0.82) | 911 (0.85) | 696 (0.90) | **502 (0.92)** | −59 % | −28 % |

The orthorhombic ladder follows the same trend: test MD trans 21.9 / 20.5 / 21.0 / 18.2; uniax trans 33.8 / 30.4 / 26.8 / 22.8.

**Reading:**
- **Strain size is the main knob, with no turnover yet.** Errors fall from 0.03 to 0.20 on every test set, including unstrained MD and the swap pairs, and at 0.20 the rigid scans beat fresh MD even on intramolecular forces (86.9 vs 89.7), which no smaller strain did.
- **Larger strain acts as a regulariser** (`figs/loss_strain_ladder.png`): final training loss rises with strain (g03 0.0146, gen 0.0154, g12 0.0173, g20 0.0207) while validation loss falls (0.117, 0.107, 0.102, 0.091), and g03's validation loss creeps up after epoch 125.
- **General vs orthorhombic** (same-seed differences, gen − ortho, mean ± sd over 4 seeds):
  - At 0.03 there is no difference.
  - At 0.06 and 0.12, general is ~1–3 meV/Å better on translational force, with a consistent sign but only 1–2 sd (uniax at 0.12: −3.25 ± 1.55).
  - At 0.20, translational force is equal and general is better on intramolecular force by ~4 meV/Å on every test set (MD: −4.05 ± 0.33).
  - So general ≥ orthorhombic, but strain size matters far more than strain type.
- **Confound at 0.20: source-frame diversity.**
  - At 0.20 most compressed frames fail the 1.5 Å contact check (5–7 % survive), so the pools were oversampled with every 2nd MD frame plus an extra compressed-only pass with 6 strains per frame.
  - As a result, the 399 g20/o20 scan frames come from **236 / 229 distinct MD frames, vs 147** for every arm at ≤ 0.12, and the surviving compressed frames are a selected subset whose strain directions happen to avoid close contacts.
  - A g12 rebuilt from the same oversampled source set (`g12w`) separates strain size from diversity (see §13): diversity explains most of the energy-transfer gain, and strain size explains the force and swap gains.

**Error structure** (`figs/err_stress_uniax.png`, `figs/err_stress_md.png`; seed 1, error vs teacher value, slope of the linear fit):

| arm (uniax test) | trans RMSE / slope | rot RMSE / slope | Li⁺ trans slope |
|---|---|---|---|
| fresh | 37.8 / −0.139 | 33.4 / −0.193 | −0.005 |
| gen | 30.4 / −0.068 | 25.1 / −0.118 | +0.044 |
| g12 | **25.6 / −0.045** | **18.7 / −0.067** | −0.003 |
| gen, λ = 1e3 | 29.2 / −0.074 | 23.5 / −0.102 | +0.010 |

- Shrinkage toward the mean falls with strain size, consistent with slope = −Var(ε)/Var(y), since larger strains both widen the target range and reduce the error.
- The Li⁺ "too stiff" slope seen with `gen` vanishes at 0.12, while intramolecular errors show no structure for any arm (slope ≈ −0.01).

**A mechanism to test.**
- Intramolecular forces are ~1 eV/Å, against ~50–70 meV/Å for the translational and rotational parts, so the intermolecular part is only ~0.5 % of the force MSE.
- Compressive strain pushes contacts into the repulsive wall, which makes intermolecular forces large, raises their share of the loss and pins the curvature of the intermolecular PES.
- The test is to up-weight the translational and rotational components in the loss with no extra strain.

### 10. Pairwise energy-difference loss under stress (2026-10-23)

**λ sweep** (random batches of 4, `gen` data; 3 seeds, λ = 0 has 4):

| λ | test MD E | shift E | x2 E | test MD trans / intra | x2 trans | swap ΔE (all) | scan-family ΔE |
|---|---|---|---|---|---|---|---|
| 0 | 2.00 | 1.50 | 2.18 | 19.7 / 93.9 | 15.9 | 254 | 1.13 |
| 150 | 1.81 (−10 %) | 1.15 (−23 %) | 1.56 (−28 %) | 19.6 / 94.1 | 16.5 | 266 | 1.04 |
| **1e3** | **1.64 (−18 %)** | **0.78 (−48 %)** | **1.19 (−45 %)** | 20.6 / 93.7 | 18.1 | 270 | **0.99** |
| 3e3 | 1.94 | 1.11 | 1.31 | 20.3 / 97.8 | 19.8 | 321 | 1.04 |
| 1e4 | 1.97 | 0.98 | 1.84 | 22.6 / 103.6 | 22.3 | 328 | 1.08 |

- **λ = 1e3 is the sweet spot.** Energies improve most where the model extrapolates (composition/temperature shift, 2× boxes), at a small force cost on test MD (+5 % translational) and a larger one on x2 (+14 % translational); above 1e3, forces degrade.
- **Validation on MD and scan frames from the training distribution did not see any of this,** with val E at λ = 1e3 equal to λ = 0, so this loss should be judged on held-out shifted data only.
- **It does not help the carbonyl↔ether swap ΔE** (270 vs 254 meV), so on its own it is not a fix for the ordering problem.

**Batch size** (2 seeds, λ = 0 / 3e3; fixed 200 epochs):
- Batches of 8 and 16 are much worse on forces (test MD trans 31–32 vs 19.7, intra 104–114 vs 94), although this is confounded by 2–4× fewer optimiser steps.
- λ = 3e3 does lower energies at larger batches (test MD E 2.62 → 1.94 at bs 8 and 2.49 → 1.99 at bs 16), since more pairs per batch give the term more to work with.

**Batch composition** (pbp batching, 2 seeds; test MD trans / rot / intra / E):

| batching | trans | rot | intra | E |
|---|---|---|---|---|
| bucket by pair count (density), λ = 0 | 20.9 | 14.0 | 93.3 | 1.96 |
| bucket by pair count, λ = 150 (`genroll_pbp`) | 19.6 | 13.4 | 93.0 | 1.85 |
| bucket by atom count (composition), λ = 0 | 22.9 | 14.4 | 93.4 | 2.24 |
| bucket by atom count, λ = 3e3 | 20.9 | 13.9 | 95.5 | 1.83 |

- **No batching mode beats random batches,** and pbp is ~3× slower per epoch (no scanned epoch).
- `bucket_by: atoms` is a new option in the apax worktree, not upstream.

The loss itself is upstream in apax `model-and-perf-improvements` (`d8787dc9`, `"pairwise_mse"`, with a test).

### 11. Cutoff and tensor channels: 2 × 2 (2026-10-23)

We cross `r_max` 5 / 6 Å with `n_radial_tensor` 5 / 6 for `fresh`, `scan`, `gen` and `genroll`, 2 seeds each (`scripts/job_r6.sh`, `scripts/job_rx.sh`). The table averages over the four arms (variant = cutoff / tensor channels), with full tables in `logs/cutoff_tensor_summary.md`.

| metric | 5 / 5 | 5 / 6 | 6 / 5 | 6 / 6 |
|---|---|---|---|---|
| test MD trans | 21.2 | 21.5 (+1 %) | **19.1 (−10 %)** | 19.2 (−9 %) |
| test MD intra | 93.5 | 93.7 (0 %) | 91.5 (−2 %) | **89.5 (−4 %)** |
| test MD E | 2.07 | 2.09 (+1 %) | **2.03 (−2 %)** | 2.12 (+2 %) |
| uniax trans | 35.6 | 36.2 (+2 %) | 31.3 (−12 %) | **31.1 (−13 %)** |
| swap ΔE (all) | 276 | 265 (−4 %) | 235 (−15 %) | **227 (−18 %)** |
| shift E | 1.39 | 1.62 (+17 %) | **1.07 (−23 %)** | 1.22 (−12 %) |

- **The 6 Å cutoff does the work,** while the extra tensor channel does nothing at 5 Å.
- **At 6 Å the extra tensor channel buys ~2 % on intramolecular force but costs energy** (+14 % shift E vs 6 / 5). Training loss drops 21–28 % with it, so it is extra capacity that overfits energies (`figs/loss_cutoff_tensor.png`).
- **The best single model is `genroll` at 6 / 5,** with test MD E 1.73, x2 E 1.15 (vs 1.74 at 5 / 5) and uniax trans 28.1.
- **Scans still beat fresh off equilibrium at 6 Å** (uniax trans 28.9 vs 36.1), although on equilibrium MD fresh at 6 / 5 has the lowest translational error (18.2).
- **The recommended default** is `r_max` 6 and `n_radial_tensor` 5 plus the pairwise loss, at a cost of ~+20 % per epoch (1.1 vs 0.9 s).

### 12. The swap test set is too easy

- The rigid carbonyl↔ether swaps change the teacher energy by **1.8 eV on average (3.4 eV for EMC/DMC)**, so every model gets the sign right on every pair.
- They still rank models through ΔE error and Kendall τ, but they do not test the small differences between binding modes that motivated this study.
- A real ordering test needs teacher-relaxed swap pairs, or pairs selected for |ΔE| below ~50 meV.

### 13. Strain vs diversity, and the pairwise loss on wide data (2026-10-23)

Four new arms run with 4 seeds each (`scripts/job_pw2.sh`):
- `g12w`: g12 strain from a wide source set, whose 399 scans come from 254 distinct MD frames (g20: 236, g12: 147).
- `g20_l1e3`: g20 plus pairwise λ = 1e3.
- `g20_r6t5_l0` and `g20_r6t5_l1e3`: g20 at `r_max` 6 / `n_radial_tensor` 5, without and with λ = 1e3.

Full tables are in `logs/pw2_summary.md`.

**Strain size vs source diversity** (resolves the §9 confound):

| metric | g12 (147 src) | g12w (254 src) | diversity only | g20 (236 src) | strain only (g12w → g20) |
|---|---|---|---|---|---|
| test MD trans / intra | 19.1 / 92.2 | 18.8 / 91.5 | −2 % / −1 % | 18.0 / 86.9 | −4 % / −5 % |
| test MD E | 1.92 | 1.77 | −8 % | 1.61 | −9 % |
| uniax trans / intra | 23.5 / 102.9 | 23.8 / 103.0 | 0 % / 0 % | 21.3 / 96.0 | −11 % / −7 % |
| shift E | 1.49 | 1.02 | **−32 %** | 0.96 | −6 % |
| x2 E | 1.84 | 1.50 | **−18 %** | 1.45 | −3 % |
| swap ΔE all / EMC | 193 / 696 | 208 / 704 | +8 % / +1 % | 159 / 502 | **−24 % / −29 %** |

- **More distinct source frames mostly help energy transfer** to new densities, temperatures and box sizes, and do nothing for strained forces or swap ΔE.
- **Larger strain drives the force and swap gains,** because close contacts teach the repulsive wall.
- So about two-thirds of g20's shifted-set energy gain came from diversity, and all of its force and swap gain from strain size.

**Pairwise λ = 1e3 on wide data:**

| metric | g20 | + λ | Δ | g20 6/5 | + λ | Δ |
|---|---|---|---|---|---|---|
| test MD E | 1.61 | 1.77 | +10 % | 1.62 | 1.57 | −3 % |
| shift E | 0.96 | 1.05 | +9 % | 1.08 | 0.86 | −20 % |
| x2 E | 1.45 | 0.84 | **−42 %** | 1.22 | 0.80 | **−34 %** |
| uniax E | 1.64 | 1.78 | +9 % | 1.66 | 1.48 | −11 % |
| scan-family ΔE | 0.913 | 0.814 | −11 % | 0.913 | 0.771 | −16 % |
| test MD trans / intra | 18.0 / 86.9 | 17.2 / 89.1 | −4 % / +3 % | 17.0 / 86.0 | 16.2 / 85.5 | −5 % / −1 % |
| swap ΔE (all) | 159 | 170 | +7 % | 149 | 155 | +4 % |

- **The 2× box gain holds in every setting tested,** at −34 to −45 % across `gen`, g20 and g20 at 6/5.
- **At 5 Å on g20 the other energies get ~10 % worse,** because the wide data already pins them and the extra term competes.
- **At 6/5 it improves every energy metric,** with forces slightly better.
- **It never helps swap ΔE.**

**Best recipe so far: g20 + 6 Å / 5 tensor channels + λ = 1e3, against fresh MD** (same teacher budget: 441 MD + 399 labelled frames):

| | trans | rot | intra | test MD E | x2 E | swap ΔE |
|---|---|---|---|---|---|---|
| fresh (5/5) | 22.4 | 15.2 | 89.7 | 2.13 | 1.77 | 309 |
| g20 6/5 + λ | 16.2 (−28 %) | 12.6 (−17 %) | 85.5 (−5 %) | 1.57 (−26 %) | 0.80 (−55 %) | 155 (−50 %) |

**What the pairwise loss fixes** (`figs/err_pairwise_scatter.png`, `scripts/plot_pw_scatter.py`; seed 1, three matched pairs; per-frame energy error vs teacher energy, and force-component error):
- **Energy errors form vertical blobs,** one per trajectory (i.e. per composition / density / temperature), each with its own offset.
- **The 2× box error is almost pure offset** (MAE ≈ |mean|), and the pairwise term pulls the blob offsets toward zero:
  - x2 mean offset +2.28 → +0.92, +1.42 → +0.27 and +1.77 → +0.76 meV/atom;
  - shift +0.61 → +0.16, +0.45 → +0.28, +0.88 → +0.43.
- **The spread within each blob does not change.**
- **One test-MD trajectory near −6.10 eV/atom stays at +5–7 meV/atom in every model,** and it has not yet been identified.
- **Forces are unchanged,** with RMSE within ±4 % and a fit slope of ≈ −0.005 everywhere.

**What it optimises.**
- With per-atom energy errors d_i in a batch of B, the term mean_{i<j}(d_i − d_j)² equals 2B/(B−1) · Var_batch(d), while the energy MSE splits as Var_batch(d) + (mean d)².
- The pairwise term therefore up-weights only the within-batch variance of per-atom energy errors (λ = 1e3 ≈ 25× here), with a per-structure gradient ∝ (d_i − d̄).
- Because batches mix compositions, this mainly corrects composition-dependent offsets, i.e. mis-apportioned per-element reference energies, which makes it a gauge fix learned jointly with the network. Only a single offset common to all structures is invisible to it, and that one is physically meaningless.
- **Consequences that match the data:**
  - batches bucketed by atom count (one composition per batch) hide the offsets it fixes, consistent with that mode never beating random batches;
  - more pairs per batch (B² growth) strengthen it, from −3 % energy at batch 4 to −20–26 % at batches 8–16;
  - carbonyl vs ether binding is a within-composition difference, so it is the wrong tool for the ordering question.

### 14. Large batches at matched optimiser steps (2026-10-23)

Batch 16 on the `gen` data is trained for 800 epochs so that it gets as many optimiser steps as batch 4 does in 200 epochs. The cosine period (200 → 800 epochs) and the EMA start (100 → 400) are scaled to match in steps, and the EMA updates every step. Three variants (`scripts/job_bs.sh`, configs `arm_gen_bs16_e800_*`) run with 3 seeds each and are compared on seeds 1–3:

| arm | MD trans / intra | MD E | uniax trans | shift E | x2 E | swap ΔE |
|---|---|---|---|---|---|---|
| batch 4, 200 ep (reference) | 19.3 / 94.5 | 2.00 | 29.7 | 1.43 | 2.10 | 256 |
| batch 16, 200 ep (4× fewer steps) | 32.3 / 112.5 | 2.49 | 44.6 | 1.36 | 3.45 | 292 |
| batch 16, 800 ep (matched steps) | 27.4 / 104.6 (+42 % / +11 %) | 1.94 | 46.3 (+56 %) | 1.15 | 1.92 | 274 |
| batch 16, 800 ep, all LRs ×2 (√4 scaling) | 21.3 / 99.4 (+10 % / +5 %) | 2.31 (+16 %) | 39.2 (+32 %) | 2.07 (+45 %) | 2.41 (+15 %) | 321 |
| batch 16, 800 ep, pairwise λ = 3e3 | 23.5 / 104.0 (+22 % / +10 %) | **1.75 (−13 %)** | 33.9 (+14 %) | **0.88 (−38 %)** | **1.71 (−19 %)** | 253 |

- **Step count explains part of the large-batch force gap, but not all of it.** Matching steps cuts the test-MD translational penalty from +67 % to +42 %, yet uniaxial forces do not improve at all (44.6 → 46.3), so a real generalization gap remains off equilibrium.
- **√-scaled learning rates (Muon and the other LRs ×2) recover most of the equilibrium force accuracy** (MD +10 %, x2 forces at the reference), but they raise energy errors by 15–45 % and still miss on uniaxial (+32 %).
- **The pairwise loss is the best large-batch arm.** It gives the best energies of any arm here, including the batch-4 reference, partly fixes the off-equilibrium forces (uniax 46.3 → 33.9 at the same LR) and matches the reference on swap ΔE, since with 120 pairs per batch the term has much more to compare.
- **There is no speed gain on this GPU:** batch 16 takes 0.53 s/epoch vs 0.98 s for batch 4, so matched steps take 2.2× the wall time.

Full tables are in `logs/bs_summary.md`.

### 15. Dropping the cosine radial cutoff (2026-10-23)

- **Motivation:** the Kocer Bessel basis f_n = a(−1)^n [sinc((n+1)r/r_c) + sinc((n+2)r/r_c)] already reaches zero with zero slope at r_c (`figs/bessel_basis.png`), so the cosine cutoff adds no smoothness and only damps the 3–6 Å shell further.
- **Change:** apax branch `optional-cutoff` adds `radial_cutoff: cosine | none`, where `none` zeroes only pairs beyond r_max (neighbour-list skin pairs) and is allowed for the Bessel basis only.
- **Run:** the best recipe (g20, 6 Å / 5 tensor channels, λ = 1e3), 4 seeds each (`logs/nocut_summary.md`).

| test set | trans: cutoff → none | intra | E |
|---|---|---|---|
| MD | 16.2 → 18.5 (+14 %) | 85.5 → 85.0 | 1.57 → 1.70 (+8 %) |
| uniax | 19.5 → 22.6 (+16 %) | 94.1 → 93.7 | 1.48 → 1.62 (+9 %) |
| shear | 16.5 → 18.5 (+12 %) | 86.9 → 85.8 | 1.56 → 1.68 |
| shift | 11.5 → 12.1 (+5 %) | 78.9 → 77.5 | 0.86 → 0.82 |
| x2 | 14.2 → 15.4 (+8 %) | 86.6 → 85.8 | 0.80 → 0.84 |
| swap ΔE all / EMC | 155 → 171 / 508 → 551 | | |

**Every intermolecular metric gets worse without the cutoff, and only intramolecular forces improve slightly.**
- One possible explanation (untested) is that the cutoff acts as a prior that the outer shell matters little, and that without it the model spends capacity on the weak, noisy 4–6 Å information.
- **Keep the cosine cutoff.**

### 16. Tabulated radial functions for inference, and MD with them (2026-10-23/24)

The trained radial of each element pair is a smooth 1-D function of distance. The apax branch `radial-tabulation` (`apax/layers/descriptor/radial_table.py`) adds `TabulatedRadialFunction`, which is built by sampling any trained radial through its public `apply` and injected through `ModelBuilder(..., radial_fn=...)`, together with an MD option `radial_table`. The backends are:
- `pair_table`: exact, using the model's own basis with one coefficient matrix per element pair, recovered by least squares;
- `hermite`: a cubic Hermite grid;
- `piecewise`: odd-degree Hermite pieces, C^m;
- `chebyshev`: a global expansion.

How many grid points are needed (worst case over 36 element pairs × 17 channels; `figs/interp_vs_cheb.png`, `figs/table_pareto.png`):
- Hermite reaches fp32 precision at about 512 nodes and Chebyshev at about 32–36 coefficients (exponential convergence), while piecewise degree 7 × 16 intervals or 5 × 32 reaches about 1e-5.

**Force calls on the GPU** (RX 9070 XT, trained g20 6 Å model, energy + forces, 7,722 / 18,304 atoms; `logs/bench_radial_gpu_v2.log`):

| radial | ms per call | vs exact | max \|ΔF\| (meV/Å) |
|---|---|---|---|
| exact (factorized, as trained) | 10.5 / 22.3 | — | — |
| exact + sine recurrence for the Bessels | 12.5 / 23.4 | 0.84–0.95× | 0.007 |
| **pair_table (exact)** | **8.0 / 17.3** | **1.29–1.31×** | 0.005 |
| **Hermite 256** | **7.2 / 16.1** | **1.38–1.45×** | 0.08 |
| piecewise 7 × 16 | 7.6 / 16.7 | 1.34–1.38× | 0.05 |
| Chebyshev 32 | 14.7 / 30.3 | 0.71–0.73× | 0.01 |

- **Most of the gain is exact:** the cost was the factorized contraction's P × rank × n_radial intermediate (22 MB per training step in the XLA dump), not the Bessel functions, and the sine recurrence is slower on the GPU.

**NVE MD, 7,722 atoms, 10 ps, dt 0.5 fs, real masses** (`md_radial/`, `scripts/nve_drift.py`):

| radial | µs per atom-step | vs exact | drift (meV/atom/ps) | E_tot std (meV/atom) |
|---|---|---|---|---|
| exact | 2.94 | — | −0.0013 | 0.0042 |
| pair_table | 2.43 | 1.21× | −0.0012 | 0.0041 |
| Hermite 256 | 2.28 | 1.29× | −0.0013 | 0.0042 |
| piecewise 7 × 16 | 2.57 | 1.14× | −0.0012 | 0.0039 |

- **Energy conservation is identical for all four,** because forces are the exact gradient of the tabulated energy, so the approximation does not break conservation.
- MD speedups are smaller than force-call speedups because the neighbour list, integrator and output are unchanged.
- A neighbour-list skin benchmark showed that the 0.5 Å skin is fastest, because extra pairs cost more than the rebuilds they save, so rebuilds are not the bottleneck.

**Observables** (`scripts/observables.py`, `figs/obs_nve.png`, `figs/obs_small.png`):
- **7,722-atom NVE (7 ps after equilibration):** the Li⁺–O carbonyl / ether / F RDFs overlap for all four variants. The carbonyl fraction of Li–O contacts is 0.70–0.71 everywhere, coordination numbers agree within ±3 % and pressure within ±1 %, and the VACF / VDOS and shear-stress ACF overlap. Diffusion estimates scatter by up to 20 %, but since the MSD reaches only about 5 Å² in 3.5 ps (still caged), they are not resolvable.
- **151-atom training box, NVT 200 ps at 330 K, dt 1 fs, H mass 4:** two *exact* runs that differ only in seed give carbonyl fractions of 0.70 vs 0.87 and Li⁺ D differing 4×. With 2 Li⁺ and solvation shells that rearrange on roughly ns timescales, each run stays near its initial shell and every table run falls within this noise, so the small box cannot resolve the comparison.
- **Stability:** 7,722 atoms at dt 2 fs with H mass 4 ran 60 ps cleanly for one seed and hit a NaN at about 38 ps for the other, with no heating or bond breaking in the saved frames before it, while dt 1 fs ran 4 × 200 ps cleanly.

**Conclusion:**
- The tables reproduce forces to ≤ 0.1 meV/Å (about 200× below the model's own error vs the teacher) and conserve energy identically, so trajectories are statistically equivalent by construction.
- `pair_table` gives 1.21× in MD with no approximation, and the same element-pair form is the fix for training, since it removes the factorized intermediate.
- Hermite adds about 6 % more in MD, while piecewise and Chebyshev do not earn their place on these numbers.

### 17. apax / znh5md trajectory-file bugs found along the way

1. **apax `io.py`:** the trajectory `Atoms` carried momenta without masses, so stored velocities were momenta divided by ASE default masses, which is wrong for any custom masses (4× too large for H at 4 amu, a factor of ~8 in a recomputed temperature).
2. **apax `simulate.py`:** the H5 writer got `dt` as its time step, but frames are written every `sampling_rate` steps, so stored times were `sampling_rate` × too small.
3. **znh5md (0.4.8 and current main):** with `store="time"`, `step`/`time` lag `value` by the last `extend()` batch (900 vs 1000 frames), so readers that size by `step` drop the last buffer. The cause is `extend_group()` resizing to the pre-batch length.

- Fixes 1–2 are on apax branch `fix-h5md-masses-time` with tests, and a minimal example and suggested patch for 3 are written up for an upstream issue.
- Other unit gotchas: apax `stress` is dE/dε (stress × volume, eV), and velocities are in ASE units (not Å/fs).

### Next
- **Student vs teacher Li⁺ solvation:** carbonyl vs ether O, RDFs and diffusion from the best model vs PET-MAD MD on the 7,722-atom box (54 Li⁺) or several replicas, which is the observable-level question the project is about.
- **Batch 16 with LR ×2 and λ = 3e3 together:** since the LR fixes forces and the pairwise term fixes energies, check whether they stack.
- **Energy weight ×25 without pairwise vs pairwise λ = 1e3:** is the pairwise term more than "energy weight minus the batch-mean part"?
- **Push the strain further,** to 0.30, to find the turnover.
- **Loss-share mechanism:** a force loss with up-weighted translational and rotational components, without extra strain.
- **A small-ΔE ordering test set** of relaxed carbonyl / ether Li⁺ pairs.
- **Element-pair table as the training-time radial forward,** with a compact-species one-hot backward (from the XLA probe; see `~/apax-wt/notes/2026-10-23_xla_kernel_probe.md` in the apax workspace).

### Bugs hit along the way (kept for the record)
- `Atoms.copy()` drops the attached SinglePointCalculator, so the first `dup` build had 399 unlabelled frames and crashed apax's shift statistics; we fixed it by reusing the labelled source objects.
- packmol from Python needs a seekable stdin (a file, not a pipe).
- molify `compress(freeze_molecules=True)` needs unwrapped input (see above).
- **Silent eval failure:**
  - `eval_model.sh` ran `$P script.py` with `P` a bash array, which expands to its first element only (`taskset`), and it piped the output through `grep -v warn`, which hid the exit code, so all 61 evals "succeeded" while running nothing.
  - We fixed it with `"${P[@]}"`, and the script now checks each log for its result table and exits non-zero if it is missing. Queued batches are also watched by `scripts/qwatch.py`, which exits on the first failure, on completion, or when overdue.
- **Short scan pools:** at 0.12 the contact rejection left one scale's pool 3 frames short, so `make_strain_arms.py` now tops up with repeats (≤ 3 of 399) and reports it.
- **pueue daemon in an agent shell's process group:** a low-memory reaper killed that group and took the daemon down mid-run, so start it with `setsid -f pueued -d`.

Raw evaluation output is in `logs/arms_eval_raw.md` and `logs/eval/` (one file per model × test set), summaries in `logs/strain_ladder_summary.md`, `logs/stress_summary.md`, `logs/cutoff_tensor_summary.md` and `logs/pw2_summary.md`, and training logs in `logs/log_arm_*.csv`.

## 5 vs 6 Å cutoff: error distributions, not just RMSEs (2026-11-04)
Do 6 Å students have a narrower error distribution than 5 Å ones? We compare two pairs of arms whose configs differ **only** in `r_max` (checked by diffing the YAMLs): `g20_l1e3` vs `g20_r6t5_l1e3` (4 seeds each, on the g20 data with pairwise λ = 1e3) and `fresh` vs `fresh_r6t5` (2 seeds each). We take per-frame predictions on `test_md` (393 frames) and `test_gen` (376 frames) of 135–151 atoms as student minus PET-MAD-m teacher, with forces split into translational / rotational / intramolecular parts as above. The scripts are `scripts/dist_predict.py`, `scripts/dist_job.sh` (CPU) and `scripts/dist_plot.py`, and the full table is in `logs/dist_5v6_stats.md`.

![g20](figs/dist_5v6_g20.png)

Width is the standard deviation of the signed error, as a mean over seeds (seed sd in brackets):

| arms, test | quantity | 5 Å | 6 Å | 6 Å / 5 Å | \|e\| 99 % ratio | \|e\| 99.9 % ratio |
|---|---|---|---|---|---|---|
| g20, md | force (meV/Å) | 90.86 (1.21) | 87.07 (1.60) | **0.96** | 0.94 | 1.01 |
| g20, gen | force | 88.52 (0.72) | 84.62 (1.22) | **0.96** | 0.95 | 1.00 |
| g20, md | translational | 17.24 (1.52) | 16.18 (1.51) | 0.94 | 0.94 | 0.94 |
| g20, gen | translational | 18.30 (1.25) | 17.77 (1.23) | 0.97 | 0.95 | 0.95 |
| g20, md | energy (meV/atom) | 1.89 (0.07) | 1.94 (0.15) | **1.03** | 1.02 | 1.08 |
| g20, gen | energy | 1.81 (0.03) | 1.86 (0.10) | **1.03** | 1.00 | 1.10 |
| fresh, md | force | 92.53 (0.48) | 86.55 (0.24) | 0.94 | 0.91 | 0.91 |
| fresh, gen | force | 102.64 (0.38) | 96.08 (1.48) | 0.94 | 0.93 | 0.95 |
| fresh, md | translational | 22.35 (0.32) | 18.19 (0.27) | **0.81** | 0.87 | 0.92 |
| fresh, gen | translational | 31.68 (1.70) | 26.20 (0.67) | **0.83** | 0.87 | 0.85 |
| fresh, md | energy | 2.59 (0.06) | 2.60 (0.14) | 1.00 | 1.11 | 1.08 |
| fresh, gen | energy | 3.05 (0.00) | 2.98 (0.20) | 0.98 | 0.88 | 0.95 |

- **With good data, 6 Å barely narrows anything.** On g20, force width drops by 4 % (more than the seed spread) and translational width by 3–6 % (within it), while the extreme tail (99.9 %) and the energy width don't change.
- **The cutoff mostly compensates for sparse data:** on `fresh`, 6 Å cuts the translational width by 17–19 %, but on g20 that shrinks to 3–6 %.
- **6 Å makes the energy bias far more repeatable across seeds.** The seed sd of the mean energy error falls from 0.82 to 0.20 (md) and from 0.79 to 0.14 (gen) meV/atom on g20, and from 0.35 to 0.12 and 0.53 to 0.08 on `fresh`; with only 2–4 seeds, treat this with care.
- **Translational errors are a sharp core plus a heavy tail,** with a median |e| of ~1.5 meV/Å against a std of 16–18 and kurtosis in the hundreds, so a small fraction of components sets the RMSE. Which atoms (or molecule types) those are has not been checked.
- **What 5 Å buys (a separate measurement with a randomly initialised GMNN on an RX 9070 XT):** a force call with no skin is 1.57× faster than 6 Å on a 9,664-atom EC:EMC supercell (42 vs 73 raw pairs per atom), and with an MD skin of 0.5–1.0 Å the pair ratio drops from 1.73× to 1.59–1.65×.

**Verdict:** for neat EC:EMC with g20-sized data, 5 Å costs ~4 % in force width and nothing in energy width, for roughly 1.5× speed. The remaining costs are the seed-to-seed energy bias and whatever this test can't see, such as liquid properties (density, transport) and salt beyond one LiPF6 per box.
