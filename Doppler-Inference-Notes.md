# Inference Notes

During this ADACS' project, we had time to refactor a few of the inference functions in addition to the forward refactoring.

The latest inference functions can be found [here](https://github.com/ADACS-Australia/sdholakia_2024a/blob/doppler-inference/python/jaxodi/doppler_inference.py) and their tests [here](https://github.com/ADACS-Australia/sdholakia_2024a/blob/doppler-inference/tests/test_doppler_inference.py).

**Please note** that the Doppler Inference code has not yet been updated to use Equinox classes. There will be some changes to some of the functions to use the jaxodi API.

## Refactoring
As requested, the starry inference functions have been jax-refactored **_as is_**: the naming, variables, comments, docstrings, function structures, etc. are similar/identical to the originals.

The refactored functions currently include only those used to produce Figure 7 of the [Paparazzi paper](https://arxiv.org/pdf/2110.06271) (produced by the script [spot_infer_y.py](https://github.com/rodluger/paparazzi/blob/main/src/scripts/spot_infer_y.py)), _minus the uncertainty plot_. The Figure 7 example solves the SPOT problem at high SNR with fixed rest frame spectrum and baseline. Within the refactored functions, only the logical branches followed as in this particular case have been refactored. To solve problems such as those shown in Figures 8, 9 & 10, other branches within the refactored functions will need to be added, as well as additional functions. Within the refactored functions, placeholder comments mark where other branches might be added during future development.

# Inference Functions

cho_solve() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L17) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/_core/math.py#L25)
* _Solve the linear system A x = b using the Cholesky decomposition of A._
* Details:
> Called by `map_solve` several times.

map_solve() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L33) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/_core/math.py#L244)
* _Compute the maximum a posteriori (MAP) prediction for the spherical harmonic coefficients of a map given a flux timeseries._
* Details:
> * Calls `cho_solve` several times to obtain Cholesky factorisations.
> * Uses the Cholesky factorisations to solve for predictions and their covariance.

process_inputs() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L90) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/doppler_solve.py#L222)
* _Process and normalise inputs for Doppler inference._
* Details:
> * Processes various parameters (spatial/spectral means/covariances, temperatures, scaling factors, etc.).
> * Determines whether a purely linear solve is possible.
> * Outputs a dictionary of processed inputs.

get_D_fixed_spectrum() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L291) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/_core/core.py#L1986)
* _Return the Doppler convolution matrix for a fixed spectrum._
* Details:
> * Calls `get_kT` (function used in forward problem) to get the convolution kernels.
> * Uses convolution operations to convert the spectrum into a form suitable for matrix operations with the Doppler kernel.

sparse_dot() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L340) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/_core/math.py#L218)
* _Performs matrix multiplication, optimising computation time by utilising sparse matrices._
* Details:
> * Chooses a multiplication method based on the sparsity of input matrices.
> * NOTE: current version is not jittable, so call in `design_matrix` has been replaced with a standard dot product.

get_default_theta() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L371) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/doppler.py#L1059)
* _Scale the parameters of the Doppler kernel by the provided angle factor._
* Details:
> * Converts theta between degrees/radians.

design_matrix() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L396) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/doppler.py#L1170)
* _Return the Doppler imaging design matrix._
* Details:
> * Modifies theta (by scaling factor).
> * Calls `get_D_fixed_spectrum`.
> * Returns D, a matrix representing the relationship between the observed spectral data and the underlying physical parameters (rotation, inclination, etc.).

_get_S() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L445) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/doppler_solve.py#L124)
* _Compute the design matrix for the Doppler inference, adjusted by the scaling factor._
* Details:
> * Modifies theta (by scaling factor).
> * Calls `design_matrix`.

solve_for_map_linear() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L485) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/doppler_solve.py#L467)
* _Solve the Doppler inference problem for a linear model, given a baseline of unnormalised data._
* Details:
> * Reshapes priors and computes the factorised data covariance.
> * Calls `_get_S` to obtain the design matrix.
> * Calls `map_solve` to obtain the solution to the linear problem.

solve_for_bilinear() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L576) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/doppler_solve.py#L737)
* _Solve the Doppler inference problem for the spatial and/or spectral map given a spectral timeseries, using a bilinear model approach._
* Details:
> * Calls `process_inputs` to prepare and normalise the inputs.
> * Calls `solve_for_map_linear` with the processed inputs.

solve() - [refactored jaxodi version](https://github.com/ADACS-Australia/sdholakia_2024a/blob/99438bd23f9691d278dee7bc77b0fe9a56c5088b/python/jaxodi/doppler_inference.py#L663) - [original starry version](https://github.com/rodluger/starry/blob/b72dff08588532f96bd072f2f1005e227d8e4ed8/starry/doppler.py#L1773)
* _Iteratively solves the Doppler inference problem for the spatial and/or spectral map given a spectral timeseries._
* Details:
> * Calls `get_default_theta` to convert theta to desired units (deg -> rad).
> * Calls `solve_bilinear` -> returns solution array and covariance matrix.
