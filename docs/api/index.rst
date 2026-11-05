API reference
=============

Generated from the docstrings. Each entry links to its page with all parameters and its full import path;
the main classes and functions are also importable from ``diffractom`` directly. The theory behind an operator
or solver is often in its module's docstring, listed under :ref:`api-modules`.

Materials and intensities
-------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~diffractom.crystallography.material.Material
   ~diffractom.crystallography.intensity.IntensityModel
   ~diffractom.crystallography.intensity.reflection_intensities
   ~diffractom.crystallography.intensity.ring_intensities
   ~diffractom.crystallography.intensity.ring_scale_factors
   ~diffractom.crystallography.intensity.group_reflections_into_rings

Orientation bases
-----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~diffractom.utils.grid.Grid
   ~diffractom.utils.grid.MatrixGrid
   ~diffractom.operators.local_support.LocalSupport
   ~diffractom.odf_basis.reconstruct_odf
   ~diffractom.odf_basis.basis_from_odf
   ~diffractom.odf_basis.sample_from_odf
   ~diffractom.odf_basis.uniform_fundamental_zone

Forward operators
-----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~diffractom.operators.single_phase_forward_operator.SinglePhaseForwardOperator
   ~diffractom.operators.local_forward_operator.LocalSinglePhaseForwardOperator
   ~diffractom.operators.multi_phase_forward_operator.MultiPhaseForwardOperator
   ~diffractom.operators.bulk_texture_forward_operator.BulkTextureForwardOperator
   ~diffractom.operators.matrix_tomographic_operator.MatrixTomographicOperator
   ~diffractom.operators.bragg_edge_tomographic_operator.BraggEdgeTomographicOperator
   ~diffractom.operators.quadrature.QuadratureRule
   ~diffractom.operators.single_phase_forward_operator.estimate_L_power

Solvers
-------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~diffractom.optimization.spdhg_poisson.SPDHGPoisson
   ~diffractom.optimization.pdhg_poisson.PDHGPoisson
   ~diffractom.optimization.fista_poisson.FISTAPoisson
   ~diffractom.optimization.fista_huber.FISTAHuber
   ~diffractom.optimization.fista_l2.FISTAL2
   ~diffractom.optimization.fista_sum.FISTASum
   ~diffractom.optimization.fista_sum.estimate_L_sum
   ~diffractom.optimization.streaming.estimate_L_power_streamed

Data helpers
------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~diffractom.utils.counting.pyfai_gain
   ~diffractom.utils.counting.gain_from_pairs
   ~diffractom.utils.support.fov_support_mask
   ~diffractom.utils.coverage.segment_coverage
   ~diffractom.utils.coverage.segment_coverage_pyfai

Derivatives of the forward model
--------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~diffractom.differentiable.reference.ReferenceModel
   ~diffractom.differentiable.gradients.PFGradient
   ~diffractom.differentiable.gradients.ProjGradient
   ~diffractom.differentiable.update.set_pf_parameters
   ~diffractom.differentiable.update.set_proj_parameters
   ~diffractom.differentiable.update.set_geometry
   ~diffractom.differentiable.update.rotate_orientations
   ~diffractom.differentiable.absorption.AbsorptionOperator
   ~diffractom.differentiable.windows.WindowedOperator

Reinterpolation
---------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~diffractom.utils.reinterpolation.reinterpolationSO3.build_interpolation_kernelSO3
   ~diffractom.utils.reinterpolation.reinterpolationSO3.interpolateSO3
   ~diffractom.utils.reinterpolation.reinterpolationS2.build_interpolation_kernelS2
   ~diffractom.utils.reinterpolation.reinterpolationS2.interpolateS2
   ~diffractom.utils.reinterpolation.reinterpolationS2.project_rotations_to_s2

.. _api-modules:

Modules
-------

The module docstrings: the theory, the algorithms and the measured trade-offs behind the objects above.

.. autosummary::
   :toctree: generated
   :template: autosummary/module_docstring.rst

   diffractom.crystallography.intensity
   diffractom.odf_basis
   diffractom.operators.single_phase_forward_operator
   diffractom.operators.local_forward_operator
   diffractom.operators.quadrature
   diffractom.operators.parallel_radon
   diffractom.operators.fourier_radon
   diffractom.operators.pf_generate
   diffractom.optimization.spdhg_poisson
   diffractom.optimization.pdhg_poisson
   diffractom.optimization.fista_poisson
   diffractom.optimization.streaming
   diffractom.utils.counting
   diffractom.differentiable.absorption
   diffractom.differentiable.windows
