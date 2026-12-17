push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, GeoParams, ParallelStencil
using JustRelax, JustRelax.JustRelax3D
import JustPIC

const backend, backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
    JustRelax.AMDGPUBackend, AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
    JustRelax.CUDABackend, CUDA.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 3)
    JustRelax.CPUBackend, JustPIC.CPU
end

@parallel_indices (I...) function fill_phase!(phases)
    @index phases[1, I...] = 1.0
    return nothing
end

const ni = (10, 10, 10)
const igg = IGG(init_global_grid(ni...; init_MPI = !JustRelax.MPI.Initialized())...)
const free_slip = (left = true, right = true, top = true, bot = false, front = true, back = true)
const dt = 0.1

# Rock up to a surface that cuts a row of cells
function cut_mask()
    ϕ = RockRatio(backend, ni)
    surface = last(ni) - 2 + 0.3
    for f in (:center, :vertex, :Vx, :Vy, :Vz, :yz, :xz, :xy)
        A = getfield(ϕ, f)
        # fields on horizontal faces and edges sit half a cell below the cell of the same index
        shift = size(A, 3) == last(ni) + 1 ? 1.5 : 1.0
        copyto!(A, [clamp(surface - (I[3] - shift), 0.0, 1.0) for I in CartesianIndices(size(A))])
    end
    return ϕ
end

function model()
    grid = Geometry(ni, map(Float64, ni) ./ first(ni))
    el = ConstantElasticity(; G = 1.0, Kb = 5.0)
    rheology = (
        SetMaterialParams(;
            Phase = 1, Density = ConstantDensity(; ρ = 1.0), Gravity = ConstantGravity(; g = 0.1),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el)), Elasticity = el,
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for f in (:center, :vertex, :yz, :xz, :xy)
        ratios = getfield(phase_ratios, f)
        @parallel (@idx size(ratios)) fill_phase!(ratios)
    end
    stokes = StokesArrays(backend, ni)
    # compression along x with an uneven interior, so that the solve has work to do
    Vx = stokes.V.Vx
    copyto!(Vx, [-(I[1] - 1) / ni[1] * (1 + 0.3 * (1 < I[1] ≤ ni[1]) * sin(sum(Tuple(I)))) for I in CartesianIndices(size(Vx))])
    return (; grid, rheology, phase_ratios, stokes)
end

# Two time steps; the second starts from the fields that the first returned.
function run(solver, flow_bcs; ϕ = nothing)
    (; grid, rheology, phase_ratios, stokes) = model()
    flow_bcs!(stokes, VelocityBoundaryConditions(; free_slip, no_slip = map(!, free_slip)))
    if flow_bcs isa DisplacementBoundaryConditions
        velocity2displacement!(stokes, dt)
        foreach(V -> fill!(V, 0.0), @velocity(stokes))
    end
    ρg = ntuple(_ -> @zeros(ni...), Val(3))
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt)
    masks = isnothing(ϕ) ? () : (ϕ,)
    dyrel = DYREL(backend, stokes, rheology, phase_ratios, masks..., grid.di, dt; ϵ = 1.0e-7)
    out = map(1:2) do _
        solver(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, masks..., rheology, args, grid, dt, igg;
            verbose_PH = false, verbose_DR = false, linear_viscosity = true, nout = 20,
        )
    end
    return stokes, out
end

@testset "DYREL 3D, displacement boundary conditions" begin
    bcs = (; free_slip, no_slip = map(!, free_slip))
    for (solver, ϕ) in ((solve_DYREL!, nothing), (solve_VariationalDYREL!, cut_mask()))
        reference, out_V = run(solver, VelocityBoundaryConditions(; bcs...); ϕ)
        stokes, out_U = run(solver, DisplacementBoundaryConditions(; bcs...); ϕ)
        @test all(o -> o.converged, out_V)
        @test map(o -> o.iter, out_U) == map(o -> o.iter, out_V)
        # the prescribed wall motion reaches the solver
        @test maximum(abs, Array(stokes.V.Vx)[end, fill(5, 3 - 1)...]) ≈ 1
        for (V, V_ref, U) in zip(@velocity(stokes), @velocity(reference), @displacement(stokes))
            # the wall velocity is 1; a component may vanish by symmetry
            @test maximum(abs, Array(V) .- Array(V_ref)) < 1.0e-8
            @test Array(U) ≈ Array(V) .* dt
        end
        @test Array(stokes.P) ≈ Array(reference.P) rtol = 1.0e-8
        @test Array(stokes.τ.xx) ≈ Array(reference.τ.xx) rtol = 1.0e-8
    end
end
