---
orphan: true
---

# diffractom for agents: choosing a pipeline

*Skeleton (2026-12-14). Sections marked TODO are not filled yet; each says what will fill it.*

This page is for AI agents (and people) who analyze a new scanning-diffraction dataset with diffractom and have to
choose the basis, the data representation, the solver, the model terms and the binning. It does not prescribe one
pipeline per instrument. It says what to **measure** about the data, which choice each measurement points to, how
much GPU memory each choice costs, and how to **check** the choice on the dataset at hand. Read it whole before the
first fit; follow the links for details.

Three rules hold everywhere:

1. **Measure first, then choose.** Every choice below is keyed to a number you can compute from the data or the
   sample (section 2), not to the instrument's name.
2. **Every choice is checked on held-out data**, against the same fit without it, in a space both fits predict, on a
   reduced problem first ([held-out angles](user-guide/held-out.md)). A recommendation here is a starting point,
   not a result for your data.
3. **Resolution is given up last.** When memory runs short, first use the options that cost nothing in accuracy,
   then those that cost time, and only then coarser bins, grids or bases (section 4).

## 1. The backbone (the same for every dataset)

1. **Inspect the data**: the measurements of section 2.
2. **Null model and bulk texture**: the per-voxel isotropic (powder) fit, and the bulk ODF on coarse rotation bins.
   The null model is the reference every later score is compared with.
3. **Spatial fit at reduced resolution**: binned angles, translations or eta; a coarse orientation grid or the bulk
   ODF's basis.
4. **Model terms, one at a time** (section 3.5), each against a control without it, on held-out angles. Keep a
   term only if it beats the control (and a null, for added phases or crystals).
5. **Scale up what won**: full resolution, finer grids, more orientations, within the memory budget (section 4).
6. **Report**: held-out deviance per point of the final model and of the null model, `op.resolved()` /
   `diffractom.provenance(op, solver)` (what the "auto" options chose), wall time and peak GPU memory.

TODO: a minimal code sketch of steps 2-6 (OSEM, held-out split, null model), linked to the tutorials.

## 1b. From detector frames to ring data

The beamline-specific part is yours: reading the frames and motors from the files, and sorting each scan's frames by
rotation angle. Everything after that goes through diffractom with the pyFAI calibration:

```python
rings = diffractom.RingTable.from_material(mat, half_width=..., two_theta_max=...)
binner = diffractom.RingBinner(ai, rings, n_eta, mask=mask, rotation_axis=..., origin=...)
b[:, j] = binner(frames_of_translation_j)          # (N_Omega, n_eta, n_rings); b / binner.gain = photon counts
cfg.update(binner.cfg)                             # eta_angles, eta_0_direction, wavelength
loss = diffractom.Poisson(b, gain=binner.gain, weights=binner.weights)
op = diffractom.SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, rings=rings.operator_rings(mat))
```

Rules that keep the Poisson model right (user-guide/preparing-data):
- Keep b / gain equal to the photon counts. Never divide the data by a monitor, a flat field or a normalization
  without multiplying the gain by the same factor.
- Solid angle and polarization (factor 0.99 by default; set it for your source) are in the gain; the Lorentz factor
  is in the model: do not correct for it.
- `origin` (where pixel (0, 0) is, seen from the sample) and `rotation_axis` have no defaults: a wrong one mirrors
  eta and every orientation.
- Window width: wide enough for the peak at every eta, neighbors apart; `RingTable.from_material` merges families
  closer than a window.

## 2. Measure the data

| Measure | How | Decides |
|---|---|---|
| Counted fraction: cells above background + k sqrt(background), and their share of the photons | histogram of the integrated data against the background | dense arrays or `SparseCounts` (3.1) |
| Spot width in rotation and eta, compared with the bin widths | profile of a few strong spots | rotation and eta binning; orientation grid spacing and kernel width (3.1, 3.2) |
| Spottiness of the rings: few strong spots or a smooth ring | azimuthal variance of a ring compared with Poisson | basis: global grid, bulk-ODF basis, local basis, searched crystals (3.2) |
| Number of phases; overlapping rings | ring positions against the candidate phases | multi-phase fit, per-reflection 2θ (3.5) |
| Sample size relative to the detector distance | geometry | window parallax (3.5) |
| Background: measured or not | the experiment | measured background, or fitted (3.5) |
| Problem size: angles x translations x eta x rings; orientations x voxels | the configuration | the memory plan (4) |

TODO: a `diagnostics` script (or function) that prints these numbers for a `cfg` and the integrated data.

## 3. Choices

Each entry: **when** (in terms of section 2), **choice**, **evidence** (data types where it was tested), **check**.

### 3.1 Data representation and binning

- **Sparse counts.** When the counted cells are a small share of all cells (s3DXRD of metals: below 1 % of the
  cells, about 70 % of the photons), store them as `SparseCounts`: no data-sized arrays on the GPU, so the full
  rotation and eta resolution fits. When most cells have counts (powder-like rings), it gains nothing.
- **Binning.** TODO: rule relating spot widths to rotation and eta bins; what binning costs on held-out data.
- **bfloat16 data** (`data_storage="bfloat16"`, dense OSEM): half the memory of `b`; TODO evidence.

### 3.2 Orientation basis

TODO: decision between a uniform grid, the bulk-ODF basis (`odf_basis`), the local basis (`diffractom.experimental`,
[local basis](user-guide/local-basis.md)) and searched crystals ([residual search](user-guide/residual-search.md)),
keyed to spottiness and grain size relative to the voxel. Evidence to collect: polycrystalline aluminum (global
grid), metal s3DXRD (local basis), multi-mineral rocks (searched crystals plus a matrix basis).

### 3.3 Local basis: support and start

- **Start**: start a fine fit from a coarse one by interpolating its images (smooth), never by copying coarse
  voxels. A copied start leaves a checkerboard at the coarse grid: EM updates are multiplicative, so neighbors that
  start apart stay apart for many epochs (more epochs halve the steps but do not remove them). A flat (cold) start
  is as good as the smooth one on held-out data and costs only a few more epochs.
- **Support**: take it from a coarse fit with all orientations everywhere (a seed fit), keeping each voxel's few
  orientations with the most fitted mass. A support scored without a fit (one EM step per orientation and voxel
  from a flat start) was worse on metal s3DXRD even with 50 candidates per voxel (+2.4 % held-out deviance): such
  a score is a back-projection, so weak grains are hidden by strong grains on the same rays, and a fit cannot add
  orientations its support lacks.
- **Pruning is free**: fitting on a generous support and then keeping each voxel's orientations with the most fitted
  mass (`LocalSupport.from_coefficients`) cut the pairs tenfold (to about 8 per voxel) with no change in held-out
  deviance. Use it when the support of a fine fit runs out of memory.
- **Dilation**: a fixed dilation radius leaves weaker steps at its edge. TODO: soft edge.

### 3.4 Solver

- **Poisson loss** for counts ([losses, regularizers and solvers](user-guide/data-terms.md)).
- **OSEM** with 2 angle subsets is the default for count data: on metal s3DXRD it reached 15-26 % lower held-out
  deviance than SPDHG at equal epochs, and 1-2 subsets beat 8.
- **Number of epochs**: chosen on held-out data (the deviance has a minimum; later epochs fit noise).
- TODO: when SPDHG or FISTA is the better choice (regularized fits, least squares, TV).

### 3.5 Model terms

Try in this order (physics before searches, so a search sees missing crystals and not model errors):

| Term | When to try | Seen on |
|---|---|---|
| Orientation refinement (Gauss-Newton on orientations and widths) | always, after the first fit; stop when held-out stops improving (usually a few steps) | metals, rocks |
| Per-reflection 2θ | strained or multi-phase samples | rocks |
| Window parallax | large samples relative to the detector distance | rocks |
| Window scales | cheap; try always | rocks |
| Lattice per phase | when ring positions disagree with the nominal lattice | rocks |
| Measured background | when available; a fitted background can absorb real signal | rocks |
| Residual orientation search | spotty data with crystals the basis misses; stop when a pass gains about 1 % | rocks |
| Extra phases, twins | rings or spots no phase explains; always against a null (wrong-phase candidates) | rocks |

TODO: typical gains per term and data type (relative held-out deviance), from the evidence table (section 7).

## 4. GPU memory

What fills the GPU: the operator (the pole-figure (PF) matrix, the quadrature coordinates, the orientation batch
buffers), the coefficients (`K x Ny x Nx`, or the pairs of a local support), the data (dense arrays or counted
cells), and the solver's own coefficient- and data-sized arrays.

**Estimate before building:**

```python
est = diffractom.estimate_memory(cfg, material, grid, data=b, solver="osem", subsets=2, device="A40")
print(est)          # each part in GB, what it grows with, whether it fits, what shrinks the largest part
est.fits            # True if it fits that GPU (device=None: the GPU at hand and its free memory)
est.pf_modes        # the PF matrix as stored sparse and as spots
```

Once the operator exists, `solver.plan_memory(device="V100-16")` gives the solver's plan without running it (the
estimate uses the same plans), and every solver checks its plan again when it starts, raising `MemoryError` before it
allocates anything. Mind the largest single buffer: NVIDIA's OpenCL allows a quarter of the GPU's memory per buffer,
so a data array can fail even when the total fits.

**What to give up, in order:**

1. Free in accuracy: `SparseCounts`; `pf_mode="spots"` (PF often 10-100x smaller); compact OSEM subsets;
   `data_storage="bfloat16"`; coefficients in host memory (a NumPy `x0`, streamed).
2. Costs time only: a generated PF matrix (`pf_mode="generated"`); recomputed subset sensitivities; smaller
   orientation batches (`max_gb`).
3. Costs resolution: coarser rotation or eta bins, a coarser orientation grid, larger voxels, a smaller local
   support. Give these up only where held-out data shows they do not matter.

**The local basis decouples resolution from memory**: it stores only the (orientation, voxel) pairs of a support, so
memory grows with the orientations present per voxel, not with all orientations times all voxels.

TODO: typical sizes by data type (from the reports); shared GPUs (other processes' memory, NVML).

## 5. Scoring and comparing fits

- Held-out angles: `diffractom.evaluation.block_split` (blocks of angles, every n-th block held out).
- Score: Poisson deviance per held-out point (`evaluation.poisson_deviance`); report the null model's next to it.
- Compare in a space both fits predict (e.g. the same binning); a control has the same schedule without the change.
- Stop a series (search passes, refinement steps) when the gain falls to about 1 %.

## 6. Pitfalls

- Held-out rows used by a fitting step (a lattice or scale fit on all angles) make every later score optimistic.
- A gain that the control also shows is not a gain of the feature.
- Any added phase or crystal fits a few isolated spots by chance: compare with a null.
- Copied coarse-to-fine starts leave block artifacts (3.3).
- TODO: more from the reports.

## 7. Evidence

TODO: one table, features x data types (metal s3DXRD, polycrystalline aluminum, rocks, neutron Bragg edge), each
cell the relative held-out change against its control, linked to the report it comes from. A row seen on only one
data type is marked "test first".

## 8. Worked examples

TODO: three short examples, each a path through sections 2-4: a metal s3DXRD slice (sparse counts, local basis,
OSEM), polycrystalline aluminum (dense data, global grid), a multi-mineral rock (window parallax, searched crystals).
