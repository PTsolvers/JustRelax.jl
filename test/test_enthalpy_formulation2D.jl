push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor, SpecialFunctions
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

const melt = MeltingParam_Quadratic(; T_s = 0.4, T_l = 0.6)
ϕ(T) = clamp(compute_meltfraction(melt, (; T)), 0, 1)

# Nondimensional single-phase material with ρ = Cp = k = 1, so the stored energy per unit
# volume is E(T) = T + Q_L ϕ(T).
function material(; Q_L = 0.0, H_r = 0.0)
    Cp = ConstantHeatCapacity(; Cp = 1.0)
    return (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            HeatCapacity = iszero(Q_L) ? Cp : Latent_HeatCapacity(; Cp, Q_L),
            Conductivity = ConstantConductivity(; k = 1.0),
            RadioactiveHeat = ConstantRadioactiveHeat(H_r),
            Melting = melt,
        ),
    )
end
energy(T, Q_L) = T + Q_L * ϕ(T)
interior(A) = A[2:(end - 1), 2:(end - 1)]
mean_energy_change(T1, T0, Q_L) = sum(energy.(interior(T1), Q_L) .- energy.(interior(T0), Q_L)) / length(interior(T0))

const insulated = TemperatureBoundaryConditions(;
    no_flux = (left = true, right = true, top = true, bot = true),
)
T_smooth(x, y) = 0.3 + 0.4 * x + 0.1 * sin(3y)

# Runs `nt` steps of `heatdiffusion_PT!`. `enthalpy = nothing` omits the keyword. With
# `dϕdT = true` the args carry dϕ/dT evaluated at the start of each step, as the temperature
# formulation needs for `Latent_HeatCapacity`.
function solve_heat(
        rheology, enthalpy; ni = (16, 16), dt = 1.0e-2, nt = 1, T0 = T_smooth,
        bc = insulated, ϵ = 1.0e-10, dϕdT = false, use_phase_ratios = true,
    )
    igg = IGG(init_global_grid(ni..., 1; init_MPI = JustRelax.MPI.Initialized() ? false : true, quiet = true)...)
    li = (1.0, 1.0)
    di = li ./ ni
    grid = Geometry(ni, li)
    xg, yg = ([(i - 1.5) * di[d] for i in 1:(ni[d] + 2)] for d in 1:2)

    thermal = ThermalArrays(backend, ni)
    thermal.T .= PTArray(backend)([T0(x, y) for x in xg, y in yg])
    thermal_bcs!(thermal, bc)

    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for r in (phase_ratios.center, phase_ratios.Vx, phase_ratios.Vy)
        fill!(r.data, 1.0)
    end
    args = (; P = @zeros(ni...), T = thermal.T)
    args = dϕdT ? (; args..., dϕdT = @zeros(ni...)) : args
    CFL = 0.95 / √2
    # Without phase ratios the solver takes a single `MaterialParams`, not a tuple.
    pt_thermal, rheology, phase = if use_phase_ratios
        PTThermalCoeffs(backend, rheology, phase_ratios, args, dt, ni, di, li; ϵ, CFL), rheology, phase_ratios
    else
        PTThermalCoeffs(backend, only(rheology), args, dt, ni, di, li; ϵ, CFL), only(rheology), nothing
    end

    solver_kwargs = (; igg, phase, iterMax = 1.0e5, nout = 10, verbose = false)
    solver_kwargs = isnothing(enthalpy) ? solver_kwargs : (; solver_kwargs..., enthalpy)

    T_start = Array(thermal.T)
    iters, converged = 0, true
    for _ in 1:nt
        dϕdT && compute_melt_fraction_derivative!(args.dϕdT, phase_ratios, rheology, args)
        out = heatdiffusion_PT!(thermal, pt_thermal, bc, rheology, args, dt, grid; kwargs = solver_kwargs)
        iters += out.iter_count[end]
        converged &= out.norm_ResT[end] ≤ ϵ
    end
    finalize_global_grid(; finalize_MPI = false)
    return Array(thermal.T), T_start, iters, converged, Array(thermal.ΔE)
end

@testset "Enthalpy formulation 2D" begin
    @suppress begin
        @testset "precomputed K and ρCp reject the enthalpy formulation" begin
            ni = (4, 4)
            thermal = ThermalArrays(backend, ni)
            K, ρCp = @ones(ni...), @ones(ni...)
            pt_thermal = PTThermalCoeffs(backend, K, ρCp, 1.0, (0.25, 0.25), (1.0, 1.0))
            @test_throws "enthalpy = true requires material parameters" heatdiffusion_PT!(
                thermal, pt_thermal, insulated, K, ρCp, 1.0, Geometry(ni, (1.0, 1.0));
                kwargs = (; enthalpy = true, verbose = false),
            )
        end

        @testset "explicit temperature formulation equals the default" begin
            T_default, _, _, _, ΔE = solve_heat(material(; H_r = 1.0), nothing; nt = 2)
            T_explicit, = solve_heat(material(; H_r = 1.0), false; nt = 2)
            @test T_explicit == T_default
            @test all(iszero, ΔE)
        end

        ϵ = 1.0e-10
        dt = 1.0e-2

        @testset "reduces to the temperature formulation without latent heat" begin
            T_T, _, _, conv_T = solve_heat(material(), false; nt = 3, ϵ)
            T_E, _, _, conv_E = solve_heat(material(), true; nt = 3, ϵ)
            @test conv_T && conv_E
            @test T_E ≈ T_T atol = 10ϵ
        end

        @testset "solves without phase ratios" begin
            Q_L = 0.5
            T_phase, _, _, conv_phase = solve_heat(material(; Q_L), true; dt, ϵ)
            T_single, _, _, conv_single = solve_heat(
                material(; Q_L), true; dt, ϵ, use_phase_ratios = false
            )
            @test conv_phase && conv_single
            @test T_single ≈ T_phase atol = 10ϵ
        end

        # Zero-flux walls: the flux divergence sums to zero, so a converged step with
        # mean(|ResT|) ≤ ϵ changes the mean stored energy by H dt to within dt ϵ.
        @testset "insulated box conserves energy with a radiogenic source" begin
            H, nt = 2.0, 2
            T1, T0, _, conv = solve_heat(material(; H_r = H), true; dt, nt, ϵ)
            @test conv
            @test abs(mean_energy_change(T1, T0, 0.0) - H * dt * nt) ≤ nt * dt * ϵ
        end

        # Cp(T) of Whittington et al. (2009), in J/kg/K with T in K, jumps at its 846 K cutoff.
        # The stored energy is ρ h(T) with h from `compute_enthalpy`, so the budget closes
        # exactly over several steps that cross the cutoff.
        @testset "insulated box conserves energy with a temperature-dependent Cp" begin
            Cp_law = T_HeatCapacity_Whittington()
            H, dt_W, nt, ϵ_W = 5.0e5, 0.1, 3, 1.0e-6
            rheology = (
                SetMaterialParams(;
                    Phase = 1,
                    Density = ConstantDensity(; ρ = 1.0),
                    HeatCapacity = Cp_law,
                    Conductivity = ConstantConductivity(; k = 1.0),
                    RadioactiveHeat = ConstantRadioactiveHeat(H),
                ),
            )
            T1, T0, _, conv = solve_heat(
                rheology, true; dt = dt_W, nt, ϵ = ϵ_W, T0 = (x, y) -> 750.0 + 100x + 20sin(3y)
            )
            h(T) = compute_enthalpy(Cp_law, (; T))
            @test conv
            @test any(<(846), interior(T0)) && all(>(846), interior(T1))
            @test abs(sum(h.(interior(T1)) .- h.(interior(T0))) / length(interior(T0)) - H * dt_W * nt) ≤ nt * dt_W * ϵ_W
        end

        @testset "insulated box conserves energy across the melting interval" begin
            Q_L = 0.5
            T1, T0, _, conv = solve_heat(material(; Q_L), true; dt, ϵ)
            latent = Q_L * sum(ϕ.(interior(T1)) .- ϕ.(interior(T0))) / length(interior(T0))
            @test conv
            @test abs(latent) > 1.0e-3
            @test abs(mean_energy_change(T1, T0, Q_L)) ≤ dt * ϵ

            T1, T0, _, conv, ΔE = solve_heat(material(; Q_L, H_r = 2.0), true; dt, ϵ)
            @test conv
            @test abs(mean_energy_change(T1, T0, Q_L) - 2.0 * dt) ≤ dt * ϵ
            # ΔE belongs to the returned temperature, not to the iterate before the last update
            @test ΔE ≈ energy.(interior(T1), Q_L) .- energy.(interior(T0), Q_L) rtol = 1.0e-13
        end

        # The same boxes in the temperature formulation, with dϕ/dT frozen at the start of the
        # step: the stored energy misses the budget by a fixed fraction, not by ϵ.
        @testset "temperature formulation with latent heat does not conserve energy" begin
            Q_L, H = 0.5, 2.0
            T1, T0, _, conv = solve_heat(material(; Q_L, H_r = H), false; dt, ϵ, dϕdT = true)
            @test conv
            @test abs(mean_energy_change(T1, T0, Q_L) - H * dt) / (H * dt) ≈ 0.159 rtol = 0.02

            T1, T0, _, conv = solve_heat(material(; Q_L), false; dt, ϵ, dϕdT = true)
            latent = Q_L * sum(ϕ.(interior(T1)) .- ϕ.(interior(T0))) / length(interior(T0))
            @test conv
            @test mean_energy_change(T1, T0, Q_L) / latent ≈ 0.362 rtol = 0.02
        end

        # Reaction-dominated steps (dx²/(κΔt) = 156 and 1562) from below the solidus into the
        # melting interval. Here E(T) has a kink at the solidus and is concave above it, so a
        # step with the tangent capacity can land back below the solidus and a step with the
        # sensible capacity can return above it, a two-cycle that a capacity bounded only by
        # the current secant and tangent does not prevent.
        @testset "converges across the solidus in reaction-dominated steps (S = $S, Δt = $dt)" for S in (0.55, 0.6, 0.65), dt in (1.0e-4, 1.0e-5)
            Q_L, ϵ = 0.5, 1.0e-8
            T1, T0, _, conv = solve_heat(
                material(; Q_L, H_r = S / dt), true; ni = (8, 8), dt, ϵ, T0 = (x, y) -> 0.0
            )
            @test conv
            @test mean_energy_change(T1, T0, Q_L) ≈ S rtol = 1.0e-8
        end

        @testset "Dirichlet nodes hold the prescribed temperature" begin
            ni = (16, 16)
            T_fixed = 0.9
            Ω_T = zeros(ni .+ 2)
            Ω_T[9, 9] = T_fixed
            bc = TemperatureBoundaryConditions(;
                no_flux = (left = true, right = true, top = true, bot = true),
                dirichlet = (; mask = PTArray(backend)(Ω_T)),
            )
            T1, _, _, conv = solve_heat(material(; Q_L = 0.5), true; ni, dt, bc, ϵ)
            @test conv
            @test T1[9, 9] == T_fixed
        end

        # A column heated from below through the solidus. The total latent heat converges at
        # first order in Δt, like the sensible part.
        @testset "latent heat is independent of the time step" begin
            ni = (4, 64)
            T_top, T_bot = 0.2, 0.9
            bc = TemperatureBoundaryConditions(;
                no_flux = (left = true, right = true, top = false, bot = false),
                constant_value = (top = T_top, bot = T_bot),
            )
            Q_L, t_end = 0.5, 0.04
            run(enthalpy, nt) = solve_heat(
                material(; Q_L), enthalpy; ni, dt = t_end / nt, nt, bc, ϵ = 1.0e-9,
                T0 = (x, y) -> T_top, dϕdT = !enthalpy,
            )
            latent(T) = Q_L * sum(ϕ.(interior(T))) / length(interior(T))

            nts = (4, 8, 16)
            runs_E = [run(true, nt) for nt in nts]
            runs_T = [run(false, nt) for nt in nts]
            @test all(r -> r[4], runs_E)
            L = [latent(r[1]) for r in runs_E]
            @test 1.5 < (L[2] - L[1]) / (L[3] - L[2]) < 2.5
            @test L[3] ≈ L[2] rtol = 0.05
            # the constant-value boundary sets the face temperature
            @test all(all(((T1[:, 1] + T1[:, 2]) / 2)[2:(end - 1)] .≈ T_bot) for (T1,) in runs_E)
            # iteration counts of the two formulations stay comparable
            @test all(rE[3] ≤ 1.25 * rT[3] for (rE, rT) in zip(runs_E, runs_T))
        end

        # One-phase Stefan problem (Turcotte and Schubert, solidification): liquid at T_m is
        # cooled from the top, held at T_c. The front sits at depth 2λ√t, with λ the root of
        # exp(-λ²) / (λ erf λ) = Q_L √π / (Cp (T_m - T_c)). A melting interval of width δ just
        # below T_m stands in for the isothermal phase change.
        @testset "one-phase Stefan problem" begin
            T_m, T_c, δ, Q_L, t_end = 2.0, 1.0, 0.01, 1.0, 0.04
            ni = (4, 64)
            f(λ) = exp(-λ^2) / (λ * erf(λ)) - Q_L * sqrt(π) / (T_m - T_c)
            λ = let a = 1.0e-6, b = 5.0
                for _ in 1:100
                    m = (a + b) / 2
                    f(m) > 0 ? (a = m) : (b = m)
                end
                (a + b) / 2
            end
            T_exact(d) = d < 2λ * sqrt(t_end) ? T_c + (T_m - T_c) * erf(d / (2sqrt(t_end))) / erf(λ) : T_m
            T_ref = [T_exact(1 - (j - 0.5) / ni[2]) for _ in 1:ni[1], j in 1:ni[2]]

            rheology = (
                SetMaterialParams(;
                    Phase = 1,
                    Density = ConstantDensity(; ρ = 1.0),
                    HeatCapacity = Latent_HeatCapacity(; Cp = ConstantHeatCapacity(; Cp = 1.0), Q_L),
                    Conductivity = ConstantConductivity(; k = 1.0),
                    Melting = MeltingParam_Quadratic(; T_s = T_m - δ, T_l = T_m),
                ),
            )
            bc = TemperatureBoundaryConditions(;
                no_flux = (left = true, right = true, top = false, bot = true),
                constant_value = (top = T_c,),
            )
            L2(enthalpy, nt) = sqrt(
                sum(
                    abs2, interior(
                        solve_heat(
                            rheology, enthalpy; ni, dt = t_end / nt, nt, bc, ϵ = 1.0e-9,
                            T0 = (x, y) -> T_m, dϕdT = !enthalpy,
                        )[1]
                    ) .- T_ref
                ) / length(T_ref)
            )

            nts = (4, 8, 16)
            e_E = [L2(true, nt) for nt in nts]
            e_T = [L2(false, nt) for nt in nts]
            # first order in Δt: 1.60e-2, 7.86e-3, 3.99e-3
            @test all(1.8 .< e_E[1:(end - 1)] ./ e_E[2:end] .< 2.2)
            @test e_E[end] < 5.0e-3
            # the temperature formulation's error is 8 to 18 times larger: 0.132, 0.107, 0.074
            @test all(e_T .> 5 .* e_E)
        end
    end
end
