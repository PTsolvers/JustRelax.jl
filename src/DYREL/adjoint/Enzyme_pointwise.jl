using Enzyme

"""
    enzyme_reverse_pointwise!(f, n, args)

Reverse-mode differentiate the point function `f(primals..., i, j)` over the 2D index range
`1:n[1] × 1:n[2]`. `args` lists the arguments of `f` as pairs `x => dx`: `dx` is the shadow
(adjoint) of `x`, and `x => nothing` keeps `x` constant. The seeds in the shadows of the outputs
are consumed and the input shadows accumulate, as for the reverse of the whole kernel.

Differentiating a whole `@parallel_indices` kernel makes Enzyme differentiate its threaded
loop, which stores every point's intermediate values on a heap tape and is ~100× slower than
the forward kernel. Here Enzyme differentiates one point at a time inside ParallelStencil
kernels, so the tape stays on the stack. The pairs are split on the host into a tuple of primals
and a tuple of shadows, plain arrays that ParallelStencil hands to any backend, and the Enzyme
annotations are built inside the kernel (see `annotate`).

The reverse of point `(i, j)` accumulates into the adjoints of its neighbours, so concurrent
points may add into the same shadow entry. All points still run in one launch: Enzyme makes
these additions atomic whenever the pullback can run in parallel, i.e. on every GPU target and
on the CPU when Julia runs with more than one thread. The order of the additions varies, so
results are reproducible only up to the last bits.
"""
function enzyme_reverse_pointwise!(f, n::NTuple{2, Integer}, args::Tuple)
    primals, shadows = map(first, args), map(kernel_shadow, map(last, args))
    reverse_all_points!(f, n, primals, shadows, nothing)
    return nothing
end

"""
    enzyme_reverse_pointwise!(f, n::Integer, args)

One-dimensional variant for the boundary kernels: reverse `f(primals..., i)` over `1:n`. Each
point must touch only its own boundary index `i`, so all points run concurrently without
coloring. Differentiating the whole boundary kernel instead fails on the CPU backend, where
Enzyme cannot reverse its `Threads.@threads` loop.
"""
function enzyme_reverse_pointwise!(f, n::Integer, args::Tuple)
    primals, shadows = map(first, args), map(kernel_shadow, map(last, args))
    compile_pullback_serially!(f, primals, shadows, nothing, (1,))
    @parallel (1:n) reverse_point!(f, primals, shadows)
    return nothing
end

@parallel_indices (i) function reverse_point!(f, primals, shadows)
    apply_point!(f, primals, shadows, nothing, i)
    return nothing
end

@inline function apply_point!(f, primals, shadows, context, index...)
    Enzyme.autodiff_deferred(
        Enzyme.Reverse, point_call(f, primals, shadows, index), Enzyme.Const,
        map(annotate, primals, shadows)...,
    )
    return nothing
end

# Enzyme drops the primal store into a `DuplicatedNoNeed` argument only if it can trace the
# stored-to pointer back to that argument. It cannot for an isbits device array, which is passed
# by value, so the reverse of a kernel would overwrite the forward outputs on a GPU. The GPU
# modules therefore annotate the pointer of such an array (`annotate`) and give its size
# (`pointer_dims`); `PointCall` rebuilds the array before it calls the point function.
struct PointCall{F, D, I}
    f::F
    dims::D
    index::I
end

# One method per argument count: a `args...` tuple would hold constant and duplicated arrays in
# one piece of memory, which Enzyme rejects as mismatched activity.
for n in 1:32
    x = [Symbol(:x, k) for k in 1:n]
    rebuilt = [:(rebuild($(x[k]), call.dims[$k])) for k in 1:n]
    @eval @inline (call::PointCall)($(x...)) = (call.f($(rebuilt...), call.index...); nothing)
end

@inline point_call(f, primals, shadows, index) =
    Enzyme.Const(PointCall(f, map(pointer_dims, primals, shadows), index))

@inline pointer_dims(x, dx) = nothing
@inline rebuild(x, ::Nothing) = x

# Enzyme compiles a deferred gradient on its first call. On the CPU backend that call happens
# inside the threaded kernel loop, and threads compiling the same gradient at once deadlock.
# Compile each pullback once on the main thread before its first launch, on copies, so the
# real shadows are not accumulated twice.
const compiled_pullbacks = Set{Any}()

function compile_pullback_serially!(
        op, primals, shadows, context, index, apply! = apply_point!
    )
    Threads.nthreads() > 1 || return nothing
    package = ParallelStencil.ParallelKernel.get_package(@__MODULE__)
    package in (ParallelStencil.ParallelKernel.PKG_THREADS, ParallelStencil.ParallelKernel.PKG_POLYESTER) ||
        return nothing
    signature = typeof((apply!, op, primals, shadows, context))
    signature in compiled_pullbacks && return nothing
    apply!(op, deepcopy(primals), deepcopy(shadows), deepcopy(context), index...)
    push!(compiled_pullbacks, signature)
    return nothing
end

"""
    enzyme_forward_pointwise!(f, n, args)

Forward-mode differentiate the point function `f(primals..., i, j)` over `1:n[1] × 1:n[2]`.
`args` lists pairs `x => dx`: `dx` is the tangent of `x`, the seed of an input and the result
of an output, and `x => nothing` keeps `x` constant. A point writes only its own outputs, so
all points run at once.
"""
function enzyme_forward_pointwise!(f, n::NTuple{2, Integer}, args::Tuple)
    primals, tangents = map(first, args), map(last, args)
    compile_pullback_serially!(f, primals, tangents, nothing, (1, 1), tangent_point!)
    @parallel (1:n[1], 1:n[2]) forward_point!(f, primals, tangents)
    return nothing
end

@parallel_indices (i, j) function forward_point!(f, primals, tangents)
    tangent_point!(f, primals, tangents, nothing, i, j)
    return nothing
end

@inline function tangent_point!(f, primals, tangents, context, i, j)
    Enzyme.autodiff_deferred(
        Enzyme.Forward, Enzyme.Const(f), Enzyme.Const,
        map(annotate_tangent, primals, tangents)..., Enzyme.Const(i), Enzyme.Const(j),
    )
    return nothing
end

@inline annotate_tangent(x, dx) = Enzyme.Duplicated(x, dx)
@inline annotate_tangent(x, ::Nothing) = Enzyme.Const(x)

# A type object cannot be passed as GPU kernel data. Construct Active on the device.
@inline kernel_shadow(dx) = dx === Enzyme.Active ? Val(:active) : dx

@inline annotate(x, dx) = Enzyme.DuplicatedNoNeed(x, dx)
@inline annotate(x, ::Nothing) = Enzyme.Const(x)

# Temporary fix for an Enzyme bug (0.13.199–0.13.216): a read-only input annotated
# `DuplicatedNoNeed` crashes reverse mode when the kept primal write reads it, as η and P in
# the frozen stress pullback. Wrap the shadow of such inputs to annotate them `Duplicated`;
# remove once Enzyme is fixed.
struct ReadOnlyShadow{A}
    dx::A
end
Adapt.@adapt_structure ReadOnlyShadow

@inline annotate(x, s::ReadOnlyShadow) = Enzyme.Duplicated(x, s.dx)
# @inline annotate(x, ::typeof(Enzyme.Active)) = Enzyme.Active(x)
@inline annotate(x, ::Val{:active}) = Enzyme.Active(x)

# Reverse one point update with the rheology argument active and store its material derivatives.
# `store_rheology_gradients!` is defined with the material-gradient helpers included below.
struct PointwiseMaterialGradient{F, rheology_argument}
    update!::F
end

# `x` with entry `k`, a one-element array, replaced by its element
@generated function load_entry(x::Tuple, ::Val{k}) where {k}
    entries = [j == k ? :(@inbounds x[$j][1]) : :(x[$j]) for j in 1:fieldcount(x)]
    return :(tuple($(entries...)))
end

@inline function apply_point!(
        op::PointwiseMaterialGradient{F, rheology_argument}, primals, shadows, context, i, j,
    ) where {F, rheology_argument}
    (; gradient_fields, parameter_paths_by_phase) = context
    primals = load_entry(primals, Val(rheology_argument))
    rheology = primals[rheology_argument]

    # Array fields paired with adjoint arrays become `DuplicatedNoNeed` arguments. Enzyme
    # therefore accumulates their reverse derivatives directly into the supplied adjoint
    # arrays, for example `adjoint.ε`, `adjoint.P`, and `adjoint.viscosity.η`.
    # The rheology is different: it is an `Active` argument without a shadow object, so its
    # complete nested derivative is returned by `autodiff_deferred` instead.
    annotations = map(annotate, primals, shadows)
    rheology_derivative = Enzyme.autodiff_deferred(
        Enzyme.Reverse, point_call(op.update!, primals, shadows, (i, j)), Enzyme.Const,
        annotations...,
    )[1][rheology_argument]

    # Select only the material-parameter paths requested in `gradients` from the returned
    # rheology derivative and accumulate them in the phase- and point-resolved fields.
    store_rheology_gradients!(
        gradient_fields, parameter_paths_by_phase, rheology, rheology_derivative, (i, j)
    )
    return nothing
end

function reverse_all_points!(op, n::NTuple{2, Integer}, primals, shadows, context)
    compile_pullback_serially!(op, primals, shadows, context, (1, 1))
    @parallel (1:n[1], 1:n[2]) reverse_point_2D!(op, primals, shadows, context)
    return nothing
end

@parallel_indices (i, j) function reverse_point_2D!(op, primals, shadows, context)
    apply_point!(op, primals, shadows, context, i, j)
    return nothing
end
