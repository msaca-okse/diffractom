"""Experimental parts of diffractom: methods that are still being tested. Their interface may change between
versions without a deprecation period.

Local basis
    LocalSinglePhaseForwardOperator, LocalSupport: each orientation only in the voxels where it can occur (e.g. where
    indexing found it); flat coefficients, one per allowed (orientation, voxel) pair.

Orientations between the kernels, a Gram-form solver, the L-curve (ideas from textom: Frewein et al., IUCrJ 11,
809-820, 2024; implemented independently for diffractom's operators, no textom code is used)
    mean_shift_orientations(coeffs, grid_mats, sigmas, symmetry): the orientation of each voxel as the maximum of
    its ODF next to its strongest kernel, found by mean shift (Fukunaga & Hostetler 1975; Cheng 1995), so that it can
    lie between the basis orientations; also the shift from the strongest kernel and the spread of the dominant
    component. On the simulated aluminum samples (99 x 99 voxels) the median misorientation to the ground truth
    fell from 0.216 to 0.194 deg (1 deg sample, indexed basis) and from 1.057 to 0.544 deg (uniform, 100 260
    orientations) compared with the weighted medoid of the 24 strongest kernels.

    FISTAGram(op, L): weighted least squares with FISTA in Gram form. Per rotation, G = P W P^T (K x K) and
    B = b W P^T are formed once; an iteration projects the orientation images, multiplies by G and backprojects,
    without the data array. Same iterates as FISTA with least squares (one weight per segment); G takes
    N_Omega K^2 floats, so it suits bases of up to a few thousand orientations (V100: 0.010 against 0.027 s per
    iteration at K = 345, 0.098 against 0.608 s at K = 1 975).

    lcurve_scan(make_solver, x0, b, lams, niter), lcurve_corner(residual, penalty): a regularization weight from
    the corner of the L-curve (largest Menger curvature of the normalized log-log curve; Hansen 1992). On the
    simulated samples with TV the corner over-regularized (maps 6-12 % worse than the best weight): check a weight
    chosen this way on held-out data.

Raw detector counts (diffractom.detector, diffractom.optimization.listmode)
    The model fitted to the detector counts themselves instead of integrated ring data: the expected counts of a
    pixel are its solid angle and polarization factor x a scale per ring x the ring's radial profile at the pixel's
    two-theta x the operator's prediction at the pixel's azimuth; the data term is the Poisson likelihood of the raw
    counts (list mode: only pixels with counts are stored). DetectorPixels, RadialProfiles, DetectorCells,
    EventList, RawDetectorModel, powder_ring_scales, DetectorRefinement (Levenberg-Marquardt on profiles, lattice,
    geometry, scales, B and parallax, with depth slabs for the sample-position parallax), ListModeSPDHG,
    ListModeMLEM.
"""
from ..analysis.orientations import mean_shift_orientations
from ..detector import (DetectorCells, DetectorPixels, DetectorRefinement, EventList, RadialProfiles, RawDetectorModel,
                        powder_ring_scales)
from ..operators.local_forward_operator import LocalSinglePhaseForwardOperator
from ..operators.local_support import LocalSupport
from ..optimization.fista_gram import FISTAGram
from ..optimization.lcurve import lcurve_corner, lcurve_scan
from ..optimization.listmode import ListModeMLEM, ListModeSPDHG

__all__ = ["LocalSinglePhaseForwardOperator", "LocalSupport", "mean_shift_orientations", "FISTAGram",
           "lcurve_corner", "lcurve_scan", "DetectorPixels", "RadialProfiles", "DetectorCells", "EventList",
           "RawDetectorModel", "powder_ring_scales", "DetectorRefinement", "ListModeSPDHG", "ListModeMLEM"]
