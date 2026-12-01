push!(LOAD_PATH, "..")

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    using AMDGPU
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    import CUDA
end

using Test, Suppressor
using GeoParams
using JustRelax, JustRelax.JustRelax3D
using ParallelStencil

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
    JustRelax.AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
    JustRelax.CUDABackend
else
    @init_parallel_stencil(Threads, Float64, 3)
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
interior(A) = A[2:(end - 1), 2:(end - 1), 2:(end - 1)]
mean_energy_change(T1, T0, Q_L) = sum(energy.(interior(T1), Q_L) .- energy.(interior(T0), Q_L)) / length(interior(T0))

const insulated = TemperatureBoundaryConditions(;
    no_flux = (left = true, right = true, front = true, back = true, top = true, bot = true),
)

function solve_heat(rheology, enthalpy; ni = (8, 8, 8), dt = 1.0e-2, nt = 1, ϵ = 1.0e-10)
    igg = IGG(init_global_grid(ni...; init_MPI = JustRelax.MPI.Initialized() ? false : true, quiet = true)...)
    li = (1.0, 1.0, 1.0)
    di = li ./ ni
    grid = Geometry(ni, li)
    xg, yg, zg = ([(i - 1.5) * di[d] for i in 1:(ni[d] + 2)] for d in 1:3)

    thermal = ThermalArrays(backend, ni)
    thermal.T .= PTArray(backend)([0.3 + 0.4 * x + 0.1 * sin(3y) - 0.05 * z for x in xg, y in yg, z in zg])
    thermal_bcs!(thermal, insulated)

    phase_ratios = PhaseRatios(backend_JP, 1, ni)
    for r in (phase_ratios.center, phase_ratios.Vx, phase_ratios.Vy, phase_ratios.Vz)
        fill!(r.data, 1.0)
    end
    args = (; P = @zeros(ni...), T = thermal.T)
    pt_thermal = PTThermalCoeffs(backend, rheology, phase_ratios, args, dt, ni, di, li; ϵ, CFL = 0.95 / √3)

    T_start = Array(thermal.T)
    converged = true
    for _ in 1:nt
        out = heatdiffusion_PT!(
            thermal, pt_thermal, insulated, rheology, args, dt, grid;
            kwargs = (; igg, phase = phase_ratios, iterMax = 1.0e5, nout = 10, verbose = false, enthalpy),
        )
        converged &= out.norm_ResT[end] ≤ ϵ
    end
    finalize_global_grid(; finalize_MPI = false)
    return Array(thermal.T), T_start, converged, Array(thermal.ΔE)
end

@testset "Enthalpy formulation 3D" begin
    @suppress begin
        ϵ, dt = 1.0e-10, 1.0e-2

        @testset "reduces to the temperature formulation without latent heat" begin
            T_T, _, conv_T = solve_heat(material(), false; nt = 2, ϵ)
            T_E, _, conv_E = solve_heat(material(), true; nt = 2, ϵ)
            @test conv_T && conv_E
            @test T_E ≈ T_T atol = 10ϵ
        end

        # Zero-flux walls: a converged step with mean(|ResT|) ≤ ϵ changes the mean stored
        # energy by H dt to within dt ϵ. The temperature varies in all three directions, so
        # cells enter the melting interval from below, where a secant-only capacity stalls.
        @testset "insulated box conserves energy across the melting interval, H = $H" for H in (0.0, 2.0)
            Q_L = 0.5
            T1, T0, conv, ΔE = solve_heat(material(; Q_L, H_r = H), true; dt, ϵ)
            @test conv
            @test abs(Q_L * sum(ϕ.(interior(T1)) .- ϕ.(interior(T0)))) > 1.0e-3
            @test abs(mean_energy_change(T1, T0, Q_L) - H * dt) ≤ dt * ϵ
            @test ΔE ≈ energy.(interior(T1), Q_L) .- energy.(interior(T0), Q_L) rtol = 1.0e-13
        end
    end
end
