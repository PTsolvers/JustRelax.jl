push!(LOAD_PATH, "..")
@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax2D
using ParallelStencil

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 2)
    JustRelax.CPUBackend
end

using JustPIC

const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

const JR2K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax2D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax2D
else
    JustRelax.JustRelax2D
end

const pT = -0.5     # tensile strength of the cap

# Homogeneous volumetric extension of a single-phase box: the only way to
# accommodate the imposed ∇V is elastic decompression, so the pressure walks
# into tension until the tensile cap opens the material (mode-I).
function tensile_box(; with_cap::Bool, solver = :pt, Pf = 0.0, nx = 32, ny = 32, nsteps = 8, finalize_mpi = true)
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_mpi)...)

    ly = lx = 1.0
    ni = nx, ny
    li = lx, ly
    di = @. li / ni
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    (; xci, xvi) = grid

    ϕ_fric = 30
    C = 1.0
    η0 = 1.0
    G0 = 1.0
    Kb = 4.0
    η_reg = 1.0e-3
    εbg = 1.0                      # volumetric background extension rate
    dt = η0 / G0 / 8.0

    el = ConstantElasticity(; G = G0, Kb = Kb)
    visc = LinearViscous(; η = η0)
    pl = if with_cap
        DruckerPragerCap(; C = C, ϕ = ϕ_fric, η_vp = η_reg, Ψ = 0.0, pT = pT)
    else
        # same cone, no tensile cap: nothing stops the pressure from going tensile
        DruckerPrager_regularised(; C = C, ϕ = ϕ_fric, η_vp = η_reg, Ψ = 0.0)
    end

    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((visc, el, pl)),
            Elasticity = el,
        ),
    )

    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    fill!(phase_ratios.center.data, 1.0)
    fill!(phase_ratios.vertex.data, 1.0)

    stokes = StokesArrays(backend, ni)
    pt_stokes = PTStokesCoeffs(li, di; ϵ_abs = 1.0e-6, ϵ_rel = 1.0e-6, CFL = 0.95 / √2.1)

    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = @zeros(ni .+ 2...), P = stokes.P, dt = dt)
    iszero(Pf) || (args = (; args..., Pf = @fill(Pf, ni...)))

    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        no_slip = (left = false, right = false, top = false, bot = false),
    )
    # outward velocities on every boundary: isotropic extension
    stokes.V.Vx .= PTArray(backend)([(x - 0.5lx) * εbg for x in xvi[1], _ in 1:(ny + 2)])
    stokes.V.Vy .= PTArray(backend)([(y - 0.5ly) * εbg for _ in 1:(nx + 2), y in xvi[2]])
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    local iters
    kwargs = (verbose = false, iterMax = 50.0e3, nout = 1.0e3, viscosity_cutoff = (-Inf, Inf), allow_unconverged = false)
    for _ in 1:nsteps
        # the single-phase path goes through `compute_τ_nonlinear!`, the multiphase one
        # through `update_stresses_center_vertex_ps!`; both must record the opening
        iters = if solver === :pt
            solve!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, rheology, args, dt, igg; kwargs)
        elseif solver === :pt_single
            solve!(stokes, pt_stokes, grid, flow_bcs, ρg, rheology[1], args, dt, igg; kwargs)
        elseif solver === :variational
            ϕ = RockRatio(backend, ni)
            update_rock_ratio!(ϕ, phase_ratios, 0)
            solve_VariationalStokes!(stokes, pt_stokes, grid, flow_bcs, ρg, phase_ratios, ϕ, rheology, args, dt, igg; kwargs)
        elseif solver === :dyrel
            dyrel = JustRelax2D.DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ = 1.0e-6)
            solve_DYREL!(stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg; kwargs = (; verbose_PH = false, verbose_DR = false, allow_unconverged = false))
        else
            error("unknown solver $solver")
        end
        tensor_invariant!(stokes.τ)
        tensor_invariant!(stokes.ε_pl)
    end

    finalize_global_grid(; finalize_MPI = finalize_mpi)

    return (;
        iters,
        Pmin = minimum(Array(stokes.P)),
        Pmax = maximum(Array(stokes.P)),
        τII_max = maximum(Array(stokes.τ.II)),
        ε_pl_max = maximum(Array(stokes.ε_pl.II)),
        ε_vol_extrema = extrema(Array(stokes.ε_vol_pl)),
        EVol_max = maximum(abs, Array(stokes.EVol_pl)),
        λ_max = maximum(Array(stokes.λ)),
    )
end

# same material, but incompressible: the cap has no volumetric compliance to correct
# the pressure with, and the solver must say so instead of failing on a NaN later
function incompressible_cap_rheology()
    el = SetConstantElasticity(; G = 1.0, ν = 0.5)
    pl = DruckerPragerCap(; C = 1.0, ϕ = 30.0, η_vp = 1.0e-3, Ψ = 0.0, pT = pT)
    return (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, pl)),
            Elasticity = el,
        ),
    )
end

@testset "Cap tensile opening on a homogeneous grid" begin
    @suppress begin
        cap = tensile_box(; with_cap = true, finalize_mpi = false)

        @test cap.iters.norm_Rx[end] < 1.0e-5
        @test cap.iters.norm_Ry[end] < 1.0e-5
        @test cap.iters.norm_∇V[end] < 1.0e-5
        @test isfinite(cap.Pmin) && isfinite(cap.Pmax)
        # mode-I: the box opens volumetrically, well below the shear envelope
        @test cap.ε_pl_max > 0
        @test cap.τII_max < 1.0
        @test cap.ε_vol_extrema[2] > 0          # volumetric opening
        @test cap.ε_vol_extrema[1] ≥ -1.0e-12
        @test cap.EVol_max > 0                  # accumulated once per timestep
        @test cap.λ_max > 0                     # the solver publishes the multiplier
        # the tensile cap bounds the pressure; only the Perzyna overstress may exceed it
        @test cap.Pmin > pT - 0.05

        # control: the same setup without a tensile cap cannot stop the decompression
        nocap = tensile_box(; with_cap = false, finalize_mpi = false)
        @test nocap.Pmin < pT
        @test cap.Pmin > nocap.Pmin

        # the single-phase stress kernel must record the opening too
        single = tensile_box(; with_cap = true, solver = :pt_single, finalize_mpi = false)
        @test single.ε_vol_extrema[2] > 0
        @test single.EVol_max > 0
        @test single.Pmin > pT - 0.05

        # DYREL starts from an exactly zero momentum residual here (homogeneous extension)
        dy = tensile_box(; with_cap = true, solver = :dyrel, finalize_mpi = false)
        @test dy.ε_vol_extrema[2] > 0
        @test dy.Pmin > pT - 0.05
        @test isapprox(dy.Pmin, cap.Pmin; rtol = 1.0e-2)
    end
end

# `args.Pf` shifts the cap: it opens at the effective pressure P - Pf = pT
@testset "Fluid pressure moves the tensile cap ($solver)" for solver in (:pt, :pt_single, :variational, :dyrel)
    @suppress begin
        Pf = 0.3
        dry = tensile_box(; with_cap = true, solver, finalize_mpi = false)
        wet = tensile_box(; with_cap = true, solver, Pf, finalize_mpi = false)
        @test all(isfinite, (wet.Pmin, wet.Pmax))
        @test wet.ε_vol_extrema[2] > 0
        @test wet.Pmin > pT + Pf - 0.05
        @test wet.Pmin > dry.Pmin + Pf / 2
    end
end

# Variational DYREL: a cell mixing rock and air particles. Air lies outside the rock domain, so
# with `air_phase` set the stress is the rock's own return mapping and stays on its yield surface;
# mixed in, the air keeps its unreturned trial stress and drags the cell state past that surface.
# Trial states: tension past the cap, and shear past the cone.
@testset "Variational DYREL excludes air from the return mapping ($(nameof(typeof(pl))))" for (pl, P0, ε0) in (
        (DruckerPragerCap(; C = 1.0, ϕ = 30.0, η_vp = 1.0e-3, Ψ = 0.0, pT = pT), -2.0, 1.0),
        (DruckerPrager_regularised(; C = 1.0, ϕ = 30.0, η_vp = 1.0e-3, Ψ = 0.0), 0.0, 20.0),
    )
    ni = (4, 4)
    dt = 1 / 8
    el = ConstantElasticity(; G = 1.0, Kb = 4.0)
    rock = SetMaterialParams(; Phase = 1, CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), el, pl)), Elasticity = el)
    air = SetMaterialParams(; Phase = 2, CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)))
    rheology = (rock, air)

    phase_ratios = PhaseRatios(backend_JP, 2, ni)
    fill!(phase_ratios.center.data, 0.5)
    fill!(phase_ratios.vertex.data, 0.5)
    ϕ = RockRatio(backend, ni)
    update_rock_ratio!(ϕ, phase_ratios, 0)

    # largest Perzyna-consistent yield function F - η_vp λ over the cell centers
    function overstress(air_phase)
        stokes = StokesArrays(backend, ni)
        fill!(stokes.viscosity.η, 1.0)
        fill!(stokes.P, P0)
        fill!(stokes.ε.xx, ε0)
        fill!(stokes.ε.yy, -ε0)
        JR2K.compute_stress_DYREL!(stokes, rheology, phase_ratios, ϕ, 1.0, dt; air_phase)
        P = Array(stokes.P .+ stokes.ΔPψ)
        F = map((p, s) -> GeoParams.compute_yieldfunction(pl; P = p, τII = s), P, Array(stokes.τ.II))
        return maximum(F .- 1.0e-3 .* Array(stokes.λ))
    end

    @test abs(overstress(2)) < 1.0e-8
    @test overstress(0) > 0.1
end

@testset "Incompressible tensile cap is rejected" begin
    rheology = incompressible_cap_rheology()
    for solver in (JustRelax.JustRelax2D.solve!, JustRelax.JustRelax2D.solve_VariationalStokes!)
        # the check runs before anything is solved, so the remaining arguments are irrelevant
        err = try
            solver(StokesArrays(backend, (2, 2)), nothing, rheology; kwargs = (;))
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("finite `Kb`", err.msg)
    end
    @test JustRelax.JustRelax2D.reject_incompressible_cap(nothing, "solver") === nothing
end
