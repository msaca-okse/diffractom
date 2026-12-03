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
| `projector` | `"auto"` | Parallel-beam projection: `"native"` or `"fft"` (Fourier slice, needs pyvkfft); `"auto"` uses `"fft"` above 400 × 400 pixels if pyvkfft is installed. |
| `radon_kernel` | `None` (`"trapezoid"`) | Native projector only: the pixel footprint (`"trapezoid"`) or linear interpolation (`"hat"`, the discretisation until 0.2.0; reproduces earlier results bitwise). |
| `quadrature` | `"auto"` | How a pole-figure entry is integrated over its (ω, η) bin: Gauss-Legendre with the fewest nodes whose error bound is below `quadrature_tol` (0.05), `"midpoint"`, or a `QuadratureRule`. |
| `pf_cutoff_sigma` | `4.0` | Where each pole's Gaussian is cut to zero, in units of its width. |
| `reserve_coefficient_arrays` | `3` | Coefficient-sized arrays the default sparse budget leaves room for on the GPU; 0 when the solver streams the coefficients from host memory. |
| `ctx`, `queue` | `None` | An existing OpenCL context and queue, to share one context between several operators. |

## Choosing the options

The defaults suit most problems; the options below are the ones worth changing, and when.

- **Coefficients larger than the GPU** (three coefficient arrays of 4 K Ny Nx bytes on the GPU with the arrays
  there): build the operator with `reserve_coefficient_arrays=0` and pass NumPy arrays; the solvers then stream the
  coefficients from host memory. On an A40 a FISTA iteration took the same time either way (10 000 orientations:
  0.36 s against 0.37 s on 120 × 120 pixels, 2.74 s against 2.77 s on 400 × 400; benchmarks/RESULTS.md).
- **`max_gb`**: the budget for the batches of orientations on the GPU. Leave room for the solver's arrays and for
  other processes on a shared GPU; with `verbose=True` the operator prints what it allocated.
- **`pf_mode`**: keep `"auto"`. `"generated"` gives the same results with little memory when the stored matrix
  does not fit; the gradients of the forward model (orientation refinement) need `"sparse"` or `"generated"`.
- **`projector`**: `"auto"` uses the Fourier-slice projector above 400 × 400 pixels when pyvkfft is installed. It
  repeats its 2D FFTs for every subset of the angles, so with many SPDHG subsets on a large grid compare it with
  `"native"`.
- **`quadrature`**: `"auto"` picks the Gauss-Legendre rule with the fewest nodes that keeps every pole-figure entry
  within 5 % of its exact bin integral; kernels much narrower than a rotation or azimuth bin need more nodes, which
  it adds. `"midpoint"` reproduces results from before version 0.3.
- **`normalized`**: `True` with data normalized per ring; `False` with ring intensities from structure factors
  ({doc}`structure-factors`).
