---
orphan: true
---

# diffractom for agents: choosing a pipeline

*Draft (2026-12-18). Sections marked TODO are not filled yet; each says what will fill it.*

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

## 0. Write the decision record first

No script or tutorial is "the pipeline". Every analysis makes the same decisions, and an existing script only makes
them silently through its defaults. Before the first fit, write down for each decision below: the candidates (all of
them, not only the one a script uses), what the data say about each (section 2), and how the choice will be tested
(section 5). A default is allowed, but as a stated decision with a reason. Keep the record and report it with the
results.

| Decision | Candidates | Section |
|---|---|---|
| Orientation basis | uniform grid, bulk-ODF basis, indexed grains, their union, searched crystals added later | 3.2 |
| Spatial representation | global basis (all orientations everywhere), local basis (a support per voxel) | 3.2, 3.3 |
| Data representation | dense arrays, `SparseCounts` | 3.1 |
| Binning | rotation, eta and translation bins; rings used | 3.1 |
| Solver and loss | OSEM, SPDHG, FISTA; Poisson, Huber, least squares; regularizers | 3.4 |
| Background | measured beside the rings (per angle, or averaged over the rotation), rotation median, fitted per ring | 3.6 |
| Phases | which phases, how they share windows, one intensity scale | 3.7 |
| Model terms | orientation refinement, per-reflection 2θ, parallax, window scales, attenuation | 3.5 |
| Resolution path | which reduced problem decides what, and what is scaled up | 1, 4 |

Read what is already known before choosing: earlier analyses of the same sample or of the same kind of sample
(section 7) are the cheapest evidence there is. But an input taken over from an earlier analysis (its basis, its
background, its window scales, its counted cells, its attenuation) is a decision too: list it in the record with
where it came from, and test it like any other choice. A script's defaults are decisions in the same way (which
stages it runs, which basis it builds): read what the script does before using it.

## 1. The backbone (the same for every dataset)

1. **Inspect the data**: the measurements of section 2.
2. **Null model and bulk texture**: the per-voxel isotropic (powder) fit, and the bulk ODF on coarse rotation bins.
   The null model is the reference every later score is compared with.
3. **Spatial fit at reduced resolution**: binned angles, translations or eta, for each basis candidate of the
   decision record (3.2), with the same schedule; the candidates are compared on held-out data (3.2: full-resolution
   fits are the proven comparison).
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
profile = ai.integrate1d(mean_frame, 4000, unit="2th_rad", mask=mask)            # the mean of many frames
binner = diffractom.RingBinner(ai, rings, n_eta, mask=mask, rotation_axis=..., rows=..., columns=...,
                               side_windows=rings.side_windows(profile))
b[:, j], bg[:, j] = binner(frames_of_translation_j, background=True)     # (N_Omega, n_eta, n_rings); b / binner.gain = photon counts
cfg.update(binner.cfg)                             # eta_angles, eta_0_direction, wavelength
loss = diffractom.Poisson(b, gain=binner.gain, weights=binner.weights, background=bg)
op = diffractom.SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, rings=rings.operator_rings(mat))
```

Rules that keep the Poisson model right (user-guide/preparing-data):
- Keep b / gain equal to the photon counts. Never divide the data by a monitor, a flat field or a normalization
  without multiplying the gain by the same factor.
- Solid angle and polarization (factor 0.99 by default; set it for your source) are in the gain; the Lorentz factor
  is in the model (azimuthal part) and in the scale of each ring (its 2θ part, 1 / sin θ): do not correct the data for it.
- The model has no background: give the loss one. Which one, and how to check it: section 3.6.
- `rows`, `columns` (where the row and column indices grow on the detector, seen from the sample) and `rotation_axis` have no defaults: a wrong one mirrors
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
| Background: share of the ring intensity | `RingBinner(side_windows=...)`, `background=True`; in air it must equal the data | which background the loss gets (3.6) |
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

The basis decides which orientations the fit can use at all; a fit cannot recover an orientation its basis lacks.
There is no single best basis: build the candidates the data allow and let held-out data choose.

**Candidates**

- **Uniform grid** over the fundamental zone: no assumptions; the number of orientations grows as (1 / spacing)^3,
  so it suits smooth textures, small grids or a first look.
- **Bulk-ODF basis** (`diffractom.odf_basis`): the orientations where the bulk orientation distribution (fitted on
  all translations together) has weight, refined level by level. Captures smooth texture and the orientations that
  carry most of the intensity; it can miss weak or small grains, whose share of the bulk ODF is small.
- **Indexed grains**: segment the diffraction spots into peaks, index them grain by grain or point by point (e.g.
  ImageD11's point-by-point indexing) and use the indexed orientations, each initially at the voxels where it
  indexed. Precise orientations for grains that give enough separate spots; misses texture that does not form
  separate spots. The orientations must be converted into diffractom's frame: check the frame (and the grid
  orientation of the indexed points) by agreement with a seed fit, never assume it.
- **Union** of the bulk-ODF basis and the indexed grains: rarely much worse than the better of the two (below).
- **Searched crystals** (residual orientation search, [residual search](user-guide/residual-search.md)): added
  after a fit, for crystals both bases missed (3.5).
- For any of these the spatial representation is a separate choice: all orientations everywhere (global) or a
  support per voxel (local basis, 3.3), usually global at reduced resolution and local at full resolution.

**What the data say** (section 2): the spottiness of the rings; how many separate peaks a ring has per translation
and how much of the ring's intensity sits in them; after segmenting the peaks, how many points index and with how
many unique peaks; the grain size relative to the voxel. Many separate, strong spots per translation point to the
indexed grains; smooth rings point to the bulk-ODF basis. These numbers rank the candidates; they do not replace the
test.

**The test**: fit each candidate with the same schedule (binning, epochs, refinement steps), score on held-out
angles, keep the winner. The safe form is a full-resolution fit per candidate. A cheaper form, fits at the reduced
resolution of the seed fit, is plausible but not yet shown to pick the same winner (TODO: evidence). On five public
ID11 s3DXRD datasets, full-resolution fits gave:

| Sample (ID11, public) | Union vs bulk-ODF basis, scored at full resolution | Same fits, scored at the seed's binning |
|---|---|---|
| Ni superalloy | −14.7 % | −34 % |
| FeSi | −23 % | −26 % |
| Cu2O | −1.0 % | −1.5 % |
| NMC battery cathode | −0.5 % | −0.5 % |
| Alumina | +0.9 % | +0.8 % |

(Relative held-out deviance, negative = the union with the indexed grains is better. The two columns score the same
fits in two data spaces; they agree in sign everywhere.) Grainy samples with strong,
separate spots gain most from indexed grains; fine textures gain little or nothing. Indexed grains alone lost to
the union where tested (they miss the texture that does not form separate spots).

**Grain size decides how the basis is used, as much as where it comes from.** A global basis puts every orientation
in every voxel. When the grains are large compared with the voxel, most voxels hold only a few orientations, and a
global basis of thousands of orientations fits noise: watch the gap between the fitted and the held-out deviance
(section 5). On one coarse-grained rock (granite, four minerals) a global bulk-ODF basis (about 4000 orientations
per mineral) reached held-out 7.11 with fitted 5.85, where a local basis of crystal-level orientations reached
5.88 with fitted 5.85; a local support taken from the global fit (3.3) still reached only 6.93. On one fine-grained
rock (phyllite) the global bulk-ODF basis was as good as the earlier route at the same stage. So: fine texture, small
grains -> bulk-ODF basis, global is fine; coarse grains -> crystal-level orientations (indexed or searched) on a local
support. (One rock each: test it on your data.)

**Indexing settings are data dependent.** Default tolerances can index nothing without an error (an ID11 steel layer:
0 of 1.2 million points with settings that worked on other datasets). Before a full point-by-point run, index a few
thousand random points with a few settings (the hkl tolerance mattered most, then the fraction of expected peaks) and
check the share of points indexed and their unique-peak counts; give the rotation-axis offset explicitly. Thinning
hundreds of thousands of indexed points greedily point by point takes hours: thin with a k-d tree
(`odf_basis.thin`), which gave the same fit.

TODO: the package functions for peak segmentation on ring data and for bringing indexed orientations into
diffractom's frame (planned, with ImageD11 as an optional dependency); until then the indexing is external.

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
  deviance than SPDHG at equal epochs, and 1-2 subsets beat 8. On a multi-mineral rock (granite, local basis,
  same schedule with orientation refinement) OSEM was 1 % better than SPDHG.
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
| Residual orientation search | spotty data with crystals the basis misses; stop when a pass gains about 1 % | rocks |
| Extra phases, twins | rings or spots no phase explains; always against a null (wrong-phase candidates) | rocks |

The background is not in this list: settle it before the first fit (3.6).

**Factors on the prediction** (attenuation, window scales, a beam monitor) can enter in two ways. In the model:
`differentiable.AbsorptionOperator` computes self-absorption from an attenuation map along the entry path and each
reflection's exit path (exact, a few times the cost of a projection; native projector, one phase). Or through the
gain: a known factor f on the prediction is the same as data, background and gain all divided by f, which keeps
b / gain the photon count (`Poisson(b / f, gain=gain / f, background=bg / f)`, f data-shaped or per segment). The
second works with any operator, `SumOperator` included, but only for factors that are known (a per-ray attenuation
from the sample's outline and an assumed mu, scales fitted before). Fit window scales, per phase if several, with
`diffractom.em_scales` (EM for the scales of fixed components), not with a one-pass ratio of data over prediction
(that was 1.5 % worse on one rock).

TODO: typical gains per term and data type (relative held-out deviance), from the evidence table (section 7).

### 3.6 Background

The model predicts diffraction only. Everything else that lies under a ring (air, Compton and thermal diffuse
scattering, fluorescence) has to reach the loss as `background`, or the fit explains it with a nearly random texture.
This can matter more than any other choice on this page: on Al1050 the held-out deviance fell from 46 to 8.

**Which one**

| Your data | Use | Why |
|---|---|---|
| Frames at hand, rings that stand apart | Measured beside the rings, per angle: `RingBinner(..., side_windows=rings.side_windows(profile))`, `binner(frames, background=True)` | Best or equal in every such test; nothing is fitted; the same for a powder and for large grains |
| The same, fitted as `SparseCounts` | The measured one averaged over the rotation, `background.mean(0)`: `SparseCounts` takes only a background that is the same at every angle, at most `(My, N_eta, N_rings)` | Costs 0 to 7 % of the deviance; if that matters, use coarser bins and dense data |
| Only integrated rings left, spotty rings | `diffractom.utils.counting.median_background(b, rotation_bins, eta_bins, rows=fitted)` | Spots fill few rotation bins of a cell, so the median is the background |
| Only integrated rings left, smooth rings | Fit it on the fitted angles, per ring: a constant (air) plus a part that follows the path through the sample (the projection of the summed coefficients); `em_scales` fits such scales | Close to the measured one on Al1050; the constant alone was twice as bad (17.9) |
| Rings that overlap everywhere (rocks with several minerals) | Try the measured one against a clipped local mean, on held-out angles | No place beside a ring is free of peaks; on the one rock tested the clipped mean was 1 % better |
| A broad hump under the rings (amorphous phase, polymer) | None of these is right: the straight line between the side windows misses part of the hump | Fit peak and hump in the radial profile outside diffractom |

**Never** use a median over the rotation or a clipped mean on smooth rings: there are no gaps between spots, and the
ring itself is taken as background (simulated powder: 30 to 380 % too high; real powder rings: all of the ring).

**Evidence** (held-out Poisson deviance per point; same start, same schedule, one run each)

| Data | None | Rotation median | Fitted: constant + path per ring | Measured, rotation average | Measured, per angle |
|---|---|---|---|---|---|
| Al1050 (smooth rings) | 46.2 | | 8.39 | 8.80 | **8.20** |
| NMC cathode (ID11) | 3.14 | 2.72 | 2.73 | 2.70 | **2.58** |
| Cu2O (ID11, spotty) | 2.40 | 2.22 | 2.22 | 2.21 | 2.21 |

**Check it, in this order**

1. Plot the side windows on the mean radial profile. No peak may lie inside one, also not from a phase you do not fit.
   Give `side_windows` the profile: from the ring table alone, a peak of another phase made one Cu2O background 50 %
   too high.
2. Where the beam misses the sample, the background must equal the data (Al1050: within about 1 % on every ring).
3. The background must not lie above the weakest parts of a ring beyond the photon noise. If it does, the windows
   hold peak tails: raise `margin`.
4. Held-out deviance against a fit without background, and against the next candidate in the table.

**Use it right**

- Whatever is done to the data is done to the background: sum it over the same frames, scale it with the same ring
  factors. Balance the rings by their diffracted intensity, `(b - background).sum((0, 1, 2))`.
- A background made from the ring data themselves (median, clipped, fitted) may use the fitted angles only, or the
  held-out score is too good. The side windows are not scored, so they may be used at every angle.
- `reconstruct_odf` has no `background` argument: give it `b - background` (it fits least squares, which takes the
  few negative values).
- A per-angle background takes as much GPU memory as the data; `data_storage="bfloat16"` halves both (dense OSEM).
- Well below one background photon per cell, also average it over a few neighboring rotation angles.

### 3.7 Several phases

When several phases scatter into the same rings or windows (rocks, multi-phase alloys):

- **Data layout**: one data channel per window, shared by the phases. Each phase gets its own operator with
  `rings=` the reflections of that phase in each window (weights = the share of each peak inside the window), and
  a window without a reflection of that phase gets its nearest reflection with weight 0, so all operators keep the
  same data shape. `SumOperator(ops)` predicts their sum and runs with every solver. (A `RingTable` that records the
  phase of each family is planned; until then build the `rings=` lists from the windows.)
- **One intensity scale**: `normalized=False` (structure-factor intensities) puts the phases on one scale, so the
  coefficients compare as volumes; with normalized rings each phase has its own arbitrary scale.
- **Bulk ODF of several phases**: `odf_basis.reconstruct_odf_phases` fits them together. Give it `b - background`
  (it has no background term) and the context and queue (`ctx=`, `queue=`; exclusive-process GPUs allow one context
  per process). Its first level is a uniform grid per phase: for low-symmetry phases (triclinic, monoclinic) start
  coarse (6-8 degrees), cap the orientations kept per phase, bin the data for this step, and budget host memory (four
  low-symmetry minerals took more than 100 GB and 2.4 h at 6 degrees).
- **Orientation refinement**: `OrientationRefiner` takes one operator. Refine one phase at a time with the other
  phases' current prediction added to the background, then run the joint solver for a few epochs; repeat while the
  held-out deviance falls.
- **Which phases**: add a phase only if it beats a fit without it on held-out data, and a null (a wrong phase with
  similar rings), as for any added component (section 6).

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
- Report the fitted deviance next to the held-out one: a gap that opens (fitted falls, held-out does not) means the
  model has more freedom than the data support (too many orientations per voxel, too many epochs).

## 6. Pitfalls

- Held-out rows used by a fitting step (a lattice or scale fit on all angles, a background made from all angles)
  make every later score optimistic.
- A gain that the control also shows is not a gain of the feature.
- Any added phase or crystal fits a few isolated spots by chance: compare with a null.
- Copied coarse-to-fine starts leave block artifacts (3.3).
- Loss weights say which cells count (0 or 1). Balancing factors (per window, per ring) in the weights change both
  the fit and the score (one rock: a held-out deviance 6x too high); balance with scales instead (3.5).
- A score in another data space is not comparable: a model fitted on counted (thresholded) cells and one scored on all
  cells, or on other bins, need the same scorer before their numbers are compared.
- TODO: more from the reports.

## 7. Evidence

TODO: one table, features x data types (metal s3DXRD, polycrystalline aluminum, rocks, neutron Bragg edge), each
cell the relative held-out change against its control, linked to the report it comes from. A row seen on only one
data type is marked "test first".

## 8. Worked examples

TODO: three short examples, each a path through sections 2-4: a metal s3DXRD slice (sparse counts, local basis,
OSEM), polycrystalline aluminum (dense data, global grid), a multi-mineral rock (window parallax, searched crystals).
