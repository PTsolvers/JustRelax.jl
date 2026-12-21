@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
    AMDGPU.allowscalar(false)
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
    CUDA.allowscalar(false)
end

using Test, GeoParams, JustRelax, JustPIC

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    JustRelax.CUDABackend
else
    JustRelax.CPUBackend
end

const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

# a single phase, as phase ratios
function single_phase_ratios(ni)
    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    foreach(f -> fill!(getfield(phase_ratios, f).data, 1.0), (:center, :vertex, :Vx, :Vy, (length(ni) == 3 ? (:Vz, :yz, :xz, :xy) : ())...))
    return phase_ratios
end

@testset "Single-material shear heating $N D" for (N, JR) in (
        (2, JustRelax.JustRelax2D), (3, JustRelax.JustRelax3D),
    )
    ni = ntuple(_ -> 4, N)
    stokes = JR.StokesArrays(backend, ni)
    thermal = JR.ThermalArrays(backend, ni)
    elasticity = ConstantElasticity(; G = 2.0, Kb = 4.0)
    rheology = SetMaterialParams(;
        Phase = 1,
        Elasticity = elasticity,
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), elasticity)),
        ShearHeat = ConstantShearheating(1.0NoUnits),
    )
    stokes.τ.xx .= 2.0
    stokes.τ.yy .= -2.0
    stokes.ε.xx .= 3.0
    stokes.ε.yy .= -3.0

    # Elastic strain rate is ±0.5; heating is 2 * 2 * (3 - 0.5) = 10.
    JR.compute_shear_heating!(thermal, stokes, rheology, 1.0)
    @test all(==(10.0), Array(thermal.shear_heating))

    stokes.ε.xx .= -3.0
    stokes.ε.yy .= 3.0
    JR.compute_shear_heating!(thermal, stokes, rheology, 1.0)
    @test all(iszero, Array(thermal.shear_heating))

    # `compute_viscosity!` has no `(η, ν, εII, args, rheology, cutoff)` method on any backend.
    @test !applicable(JR.compute_viscosity!, stokes.viscosity.η, 1.0, stokes.ε.II, (;), rheology, (0.0, Inf))
end

@testset "Center shear history pairs with the center shear stress $N D" for (N, JR) in (
        (2, JustRelax.JustRelax2D), (3, JustRelax.JustRelax3D),
    )
    ni = ntuple(_ -> 4, N)
    stokes = JR.StokesArrays(backend, ni)
    thermal = JR.ThermalArrays(backend, ni)
    elasticity = ConstantElasticity(; G = 2.0, Kb = 4.0)
    rheology = SetMaterialParams(;
        Phase = 1,
        Elasticity = elasticity,
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0), elasticity)),
        ShearHeat = ConstantShearheating(1.0NoUnits),
    )
    # A stress that does not change over the time step, with its center shear the mean of
    # the vertex or edge shear stress. Shear heating then has no elastic part.
    for A in (stokes.τ, stokes.ε)
        foreach(B -> B .= PTArray(backend)(rand(size(B)...)), (A.xx, A.yy, A.xy))
        N == 3 && foreach(B -> B .= PTArray(backend)(rand(size(B)...)), (A.zz, A.yz, A.xz))
    end
    JR.shear2center!(stokes.τ)
    JR.shear2center!(stokes.ε)
    foreach((B, A) -> B .= A, (stokes.τ_o.xx, stokes.τ_o.yy, stokes.τ_o.xy), (stokes.τ.xx, stokes.τ.yy, stokes.τ.xy))
    N == 3 && foreach((B, A) -> B .= A, (stokes.τ_o.zz, stokes.τ_o.yz, stokes.τ_o.xz), (stokes.τ.zz, stokes.τ.yz, stokes.τ.xz))
    JR.shear2center!(stokes.τ_o)

    JR.compute_shear_heating!(thermal, stokes, rheology, 1.0)
    H = Array(thermal.shear_heating)
    JR.compute_shear_heating!(thermal, stokes, rheology, Inf)
    @test any(>(0), H)
    @test H == Array(thermal.shear_heating)
end

# Each shear owner (vertex in 2D, edge in 3D) contributes its own dissipation 2 τ (ε̇ - ε̇_el); the
# cell takes their mean. A cell on a viscosity contrast, without elasticity: owner viscosities
# (1, 1, 100, 100) and ε̇xy = (1, 1, -0.03, -0.03) give owner stresses (2, 2, -6, -6) and
# dissipations (4, 4, 0.36, 0.36), mean 2.18. The product of the means, 2 (-2) (0.485), is -1.94.
@testset "Shear heating across a viscosity contrast $N D, $(ratios ? "phase ratios" : "one rheology")" for (N, JR) in (
            (2, JustRelax.JustRelax2D), (3, JustRelax.JustRelax3D),
        ), ratios in (false, true)
    ni = ntuple(_ -> 1, N)
    stokes = JR.StokesArrays(backend, ni)
    thermal = JR.ThermalArrays(backend, ni)
    rheology = SetMaterialParams(;
        Phase = 1,
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ShearHeat = ConstantShearheating(1.0NoUnits),
    )
    η = [1.0 1.0; 100.0 100.0]
    εxy = [1.0 1.0; -0.03 -0.03]
    stokes.ε.xy .= PTArray(backend)(reshape(εxy, size(stokes.ε.xy)))
    stokes.τ.xy .= PTArray(backend)(reshape(2 .* η .* εxy, size(stokes.τ.xy)))
    stokes.τ_o.xy .= stokes.τ.xy
    if ratios
        JR.compute_shear_heating!(thermal, stokes, single_phase_ratios(ni), (rheology,), 1.0)
    else
        JR.compute_shear_heating!(thermal, stokes, rheology, 1.0)
    end
    @test only(Array(thermal.shear_heating)) ≈ 2.18
end

@testset "Uniform viscous and elastic shear heating $N D" for (N, JR) in (
        (2, JustRelax.JustRelax2D), (3, JustRelax.JustRelax3D),
    )
    ni = ntuple(_ -> 3, N)
    stokes = JR.StokesArrays(backend, ni)
    thermal = JR.ThermalArrays(backend, ni)
    η, G, dt = 3.0, 2.0, 1.0
    rheology = SetMaterialParams(;
        Phase = 1,
        CompositeRheology = CompositeRheology((LinearViscous(; η),)),
        ShearHeat = ConstantShearheating(1.0NoUnits),
    )
    # viscous: τ = 2 η ε̇, H = 2 η (Σ normal ε̇² + 2 Σ shear ε̇²)
    normal, shear = (0.5, -0.25, -0.25)[1:N], (0.75, -0.5, 1.0)[1:(N == 2 ? 1 : 3)]
    N == 2 && (normal = (0.5, -0.5))
    for (A, a) in zip((N == 2 ? (:xx, :yy, :xy) : (:xx, :yy, :zz, :yz, :xz, :xy)), (normal..., shear...))
        getfield(stokes.ε, A) .= a
        getfield(stokes.τ, A) .= 2η * a
    end
    JR.compute_shear_heating!(thermal, stokes, single_phase_ratios(ni), (rheology,), dt)
    @test all(≈(2η * (sum(abs2, normal) + 2 * sum(abs2, shear))), Array(thermal.shear_heating))

    # elastic loading of every owner, τ = τ_o + 2 G dt ε̇ with ε̇ varying between owners: no heating
    el = ConstantElasticity(; G, Kb = Inf)
    rheology_el = SetMaterialParams(;
        Phase = 1, Elasticity = el,
        CompositeRheology = CompositeRheology((el,)),
        ShearHeat = ConstantShearheating(1.0NoUnits),
    )
    for A in (N == 2 ? (:xx, :yy, :xy) : (:xx, :yy, :zz, :yz, :xz, :xy))
        ε, τ_o = getfield(stokes.ε, A), getfield(stokes.τ_o, A)
        ε .= PTArray(backend)(rand(-4:4, size(ε)...) ./ 4)
        τ_o .= PTArray(backend)(rand(-4:4, size(τ_o)...) ./ 4)
        getfield(stokes.τ, A) .= τ_o .+ 2G * dt .* ε
    end
    JR.compute_shear_heating!(thermal, stokes, single_phase_ratios(ni), (rheology_el,), dt)
    @test all(iszero, Array(thermal.shear_heating))
end
