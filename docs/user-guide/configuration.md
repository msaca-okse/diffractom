# Configuration and operator options

## The `cfg` dictionary

The operators take the scan geometry as a plain dictionary. Any key can be overridden as a keyword argument of the
operator, e.g. `SinglePhaseForwardOperator(cfg, mat, grid, max_gb=2.0, N_Omega=100)`.

| Key | Type | Description |
|---|---|---|
| `Nx`, `Ny` | int | Reconstruction grid in pixels. |
| `My` | int | Number of translation steps (detector bins of the sinogram). |
| `N_Omega` | int | Number of rotation steps. |
| `angle_range` | [float, float] | Rotation range in degrees; `N_Omega` equal bins over it ({doc}`conventions`). |
| `cor_offset` | float | Centre-of-rotation offset in translation steps. |
| `N_eta` | int | Number of azimuthal bins. |
| `eta_angle_range` | [float, float] | Azimuthal range in degrees, default [0, 360]. |
| `energy` | float | X-ray energy in keV. It sets the ring 2θ of the detector geometry and should match the material's wavelength. |
| `p_direction_0` | [3] | Beam direction. |
| `k_direction_0` | [3] | Rotation axis. |
| `detector_direction_origin` | [3] | Direction of η = 0 on the detector. |
| `detector_direction_positive_90` | [3] | Direction of η = 90° on the detector. |
| `voxel_size` | float, optional | Edge of a reconstruction pixel in translation steps, e.g. 0.5 for a grid twice as fine as the scan (`Nx`, `Ny` then count the finer pixels; the image stays centred on the rotation axis; coefficients are densities, so their scale does not change). Not given: the image is `Nx` bins wide. |
| `N_Omega_subdivisions`, `N_eta_subdivisions` | int, optional | Equal sub-bins per rotation and azimuthal bin, only with `quadrature="midpoint"`. |
| `peak_width` | float | Gaussian peak width in degrees 2θ (`MultiPhaseForwardOperator` only). |

## Options of `SinglePhaseForwardOperator`

The main keyword arguments; the {doc}`API reference <../api/index>` has all of them.

| Option | Default | What it sets |
|---|---|---|
| `max_gb` | (required) | GPU memory budget in GB for the batches of orientations processed together. |
| `normalized` | `False` | `True`: every ring has the same weight (data normalised per ring). `False`: each ring scaled by its intensity predicted from structure factors ({doc}`structure-factors`). |
| `pf_mode` | `"auto"` | How the pole-figure matrix is applied: `"sparse"` (stored CSR), `"generated"` (the same sparse matrix, generated again in every call), `"dense"` (batched GEMM); `"auto"` picks from the fill fraction and the memory ({doc}`memory`). |
| `projector` | `"auto"` | Parallel-beam projection: `"native"`, `"fft"` (Fourier slice, needs pyvkfft) or `"gratopy"`; `"auto"` uses `"fft"` above 400 × 400 pixels if pyvkfft is installed. |
| `radon_kernel` | `None` (`"trapezoid"`) | Native projector only: the pixel footprint (`"trapezoid"`) or linear interpolation (`"hat"`, the discretisation until 0.2.0; reproduces earlier results bitwise). |
| `quadrature` | `"auto"` | How a pole-figure entry is integrated over its (ω, η) bin: Gauss-Legendre with the fewest nodes whose error bound is below `quadrature_tol` (0.05), `"midpoint"`, or a `QuadratureRule`. |
| `pf_cutoff_sigma` | `4.0` | Where each pole's Gaussian is cut to zero, in units of its width. |
| `reserve_coefficient_arrays` | `3` | Coefficient-sized arrays the default sparse budget leaves room for on the GPU; 0 when the solver streams the coefficients from host memory. |
| `ctx`, `queue` | `None` | An existing OpenCL context and queue, to share one context between several operators. |

:::{placeholder} Choosing the options
:kind: text

When the defaults are not enough: a short decision guide for `max_gb`, `pf_mode`, the projector and the
quadrature, with the measured costs from the benchmarks.
:::
