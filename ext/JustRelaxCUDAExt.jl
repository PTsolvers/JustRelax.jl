module JustRelaxCUDAExt

using CUDA
using JustRelax: JustRelax
import JustRelax: PTArray, backend, CUDABackendTrait, CUDABackend

PTArray(::Type{CUDABackend}) = CuArray

@inline backend(::CuArray) = CUDABackendTrait()
@inline backend(::Type{<:CuArray}) = CUDABackendTrait()

# shortcut: since CUDA 6.6, throw paths break GPU compilation of Enzyme-differentiated kernels
# (Enzyme.jl#4154), and `Int(n)` in GeoParams.fastpow can throw. Remove once Enzyme is fixed.
import GeoParams
CUDA.@device_override @inline GeoParams.fastpow(x::Number, n::AbstractFloat) =
    isinteger(n) ? x^unsafe_trunc(Int, n) : (x > 0 ? exp(log(x) * n) : x^n)
# Same for CellArraysIndexing's per-access storage-layout check (throws DimensionMismatch);
# the layout is validated when the CellArray is constructed.
import CellArrays, CellArraysIndexing
CUDA.@device_override @inline CellArraysIndexing._check_cell_storage(::CellArrays.CellArray, index) =
    nothing
# Same for `sincosd`'s DomainError on infinite angles. Separate sin and cos: CUDA's device
# `sincos` writes through pointers that Enzyme cannot differentiate.
CUDA.@device_override @inline function JustRelax.kernel_sincosd(x)
    r = deg2rad(x)
    return sin(r), cos(r)
end

include("../src/ext/CUDA/2D.jl")
include("../src/ext/CUDA/3D.jl")

end
