# First reconstruction

This script fits the simulated example data in the repository. Run it from the repository root; it took 6 s on a
V100.

```{include} ../../README.md
:start-after: <!-- basic-usage:start -->
:end-before: <!-- basic-usage:end -->
```

The script has five parts:

1. The scan geometry, a dictionary ({doc}`../user-guide/geometry` lists every key). Any key can also be
   passed as a keyword argument of the operator, which overrides the dictionary.
2. The material, from lattice parameters (`Material.from_lattice_parameters`) or a CIF file (`Material.from_cif`).
3. The orientation basis ({doc}`../user-guide/orientation-bases`).
4. The forward operator.
5. A loss, optional regularizers and a solver ({doc}`../user-guide/data-terms`).

The solvers keep the reconstruction inside the field of view by default (`support="fov"`): the voxels that stay
inside the translation range at every rotation angle (for a full rotation, a disk about the rotation axis).
`support=None` turns this off, and a boolean `(Ny, Nx)` array sets a custom support.

## Reading the result

`x[k]` is the image of orientation k (`grid.matrices[k]`, crystal to sample frame). Two maps cover most uses:

```python
density = x.sum(axis=0)                       # (Ny, Nx): how much material
dominant = grid.matrices[x.argmax(axis=0)]    # (Ny, Nx, 3, 3): the strongest orientation of every voxel
```

The {doc}`example notebook <../tutorials/examples/simulated/example_diffractom_pipeline>` colors the dominant
orientation as inverse pole figure (IPF) maps with orix (orix uses the inverse matrices: sample to crystal).

## Your own data

The example data come with a tailored basis (`apriori_grid.npy`). For your own measurement, go through the four
basic pages of the {doc}`../user-guide/index`:

1. {doc}`../user-guide/geometry`: write `cfg` for your scan; `geometry_from_pyfai` and
   `rotation_angles_from_frames` give most of it.
2. {doc}`../user-guide/preparing-data`: integrate the frames with pyFAI into the data `(N_Omega, My, N_eta, N_rings)`,
   with weight 0 for detector gaps, the gain (data units per photon), and the rings scaled to a common total.
3. {doc}`../user-guide/orientation-bases`: a uniform grid (`OrientationSet.uniform`) needs nothing else; indexing
   results or the bulk ODF (the orientation distribution of the whole slice) give fewer, sharper orientations.
4. {doc}`../user-guide/data-terms`: a loss, optional regularizers and a solver, e.g.
   `SPDHG(op, Poisson(b, gain=gain, weights=weights), TV(weight))`.

The material: `Material.from_lattice_parameters(a=, b=, c=, alpha=, beta=, gamma=, crystal_system=, wavelength_A=,
hkl_list=)` (b and c default to a, the angles to 90°) with one reflection family (hkl) per ring of the data, or
`Material.from_cif(path, wavelength_A=, hkl_list=)`.

:::{media}
:light: first_result_light.webp
:dark: first_result_dark.webp
:alt: Two orientation maps of the simulated sample, colored by orientation, and two images of one rotation step: the measured ring intensities and the prediction of the fit.
:width: 1920
:height: 660

Left: the orientation map with a uniform grid (orientations 3° apart, 2° kernels). Middle: the map from the
script above. Right: one rotation step of the data and of both predictions. The tailored grid reproduces the
spots; the wide kernels of the uniform grid blur them. The two maps differ by 2° (median). The white specks are
voxels the unregularized fit leaves nearly empty; a `TV` regularizer removes most of them.
:::
