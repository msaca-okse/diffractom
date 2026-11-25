"""Constants of SinglePhaseForwardOperator."""
AUTO_FFT_PIXELS = 400 * 400  # projector="auto": the FFT projector for grids of more pixels
SPMM_TY = 24  # detector positions per work-group of the sparse products (pf_kernels.cl)
SPARSE_BATCH_MAX = 1024  # largest batch of the sparse modes (sparse_batch_size)
SPARSE_MIN_BATCHES = 4   # sparse modes: at least this many batches, if they hold at least the dense batch
