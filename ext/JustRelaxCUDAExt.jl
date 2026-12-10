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

include("../src/ext/CUDA/2D.jl")
include("../src/ext/CUDA/3D.jl")

end
