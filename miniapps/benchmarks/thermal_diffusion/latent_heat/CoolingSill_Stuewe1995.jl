# Cooling of a partially molten sill (Stüwe, 1995, Tectonophysics 248, 39–51).
# A 50 km thick sill at 1000 °C cools in rock at 400 °C; the rock melts between 600 °C and
# 1200 °C following Eq. (3) of the paper. Without latent heat the centre temperature follows
# Eq. (1); with latent heat the centre reaches the solidus about three times later.
# Select the backend with ENV["JULIA_JUSTRELAX_BACKEND"] (CPU, CUDA or AMDGPU).

const backend_name = get(ENV, "JULIA_JUSTRELAX_BACKEND", "CPU")
@static if backend_name == "CUDA"
    using CUDA
elseif backend_name == "AMDGPU"
    using AMDGPU
end

using JustRelax, JustRelax.JustRelax2D

const backend = @static if backend_name == "CUDA"
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
elseif backend_name == "AMDGPU"
    JustRelax.AMDGPUBackend
else
    JustRelax.CPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences2D

@static if backend_name == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 2)
elseif backend_name == "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 2)
else
    @init_parallel_stencil(Threads, Float64, 2)
end

# Load script dependencies
using GeoParams, SpecialFunctions, Printf, CairoMakie

# Melt fraction of Eq. (3), clamped to [0, 1]; GeoParams has no exponential melting law.
struct MeltingParam_Stuewe{T} <: GeoParams.MeltingParam.AbstractMeltingParam{T}
    α::T   # K⁻¹
    T_s::T # K
    T_l::T # K
end

function GeoParams.compute_meltfraction(p::MeltingParam_Stuewe, args)
    (; α, T_s, T_l) = p
    ϕ = (exp(α * args.T) - exp(α * T_s)) / (exp(α * T_l) - exp(α * T_s))
    return clamp(ϕ, zero(ϕ), one(ϕ))
end

function GeoParams.compute_dϕdT(p::MeltingParam_Stuewe, args)
    (; α, T_s, T_l) = p
    T = args.T
    dϕdT = α * exp(α * T) / (exp(α * T_l) - exp(α * T_s))
    return T_s ≤ T ≤ T_l ? dϕdT : zero(dϕdT)
end

# Eq. (1): the sill without latent heat, at distance z from its mid-plane
T_analytical(z, t, d, Ti, Tb, κ) =
    Tb + (Ti - Tb) / 2 * (erf((d / 2 + z) / (2sqrt(κ * t))) + erf((d / 2 - z) / (2sqrt(κ * t))))

@parallel_indices (i, j) function init_T!(T, z, d, Ti, Tb)
    T[i + 1, j + 1] = z[j] < d / 2 ? Ti : Tb
    return nothing
end

# Time at which T first drops to Tx, interpolated linearly between steps
function crossing_time(t, T, Tx)
    i = findfirst(≤(Tx), T)
    (isnothing(i) || i == 1) && return NaN
    return t[i - 1] + (T[i - 1] - Tx) / (T[i - 1] - T[i]) * (t[i] - t[i - 1])
end

function main(
        igg; nx = 4, ny = 120, figdir = "Stuewe1995", enthalpy = true,
        latent = true, dt = 1.0e6 * 3600 * 24 * 365.25,
    )
    Myr = 1.0e6 * 3600 * 24 * 365.25
    ttot = 250 * Myr # total simulation time

    # Physical domain: the bottom face is the mid-plane of the sill, the top is far away
    ly = 300.0e3
    lx = ly * nx / ny # square cells
    ni = (nx, ny)
    li = (lx, ly)
    di = @. li / ni
    grid = Geometry(ni, li)
    (; xci) = grid

    # Physical parameters of the paper
    d = 50.0e3 # sill thickness
    Ti, Tb = 1000.0 + 273.15, 400.0 + 273.15
    ρ0, k0, cp0, L = 2800.0, 2.5, 1100.0, 320.0e3
    κ = k0 / (ρ0 * cp0)
    melting = MeltingParam_Stuewe(-0.01, 600.0 + 273.15, 1200.0 + 273.15)
    isinteger(d / 2 / di[2]) || throw(ArgumentError("the sill edge must lie on a cell face: d / 2 = $(d / 2), Δy = $(di[2])"))

    heat_capacity = ConstantHeatCapacity(; Cp = cp0)
    rheology = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = ρ0),
        HeatCapacity = latent ? Latent_HeatCapacity(; Cp = heat_capacity, Q_L = L) : heat_capacity,
        Conductivity = ConstantConductivity(; k = k0),
        Melting = melting,
    )

    ## Allocate arrays needed for every Thermal Diffusion
    thermal = ThermalArrays(backend, ni)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = true),
        constant_value = (left = false, right = false, top = Tb, bot = false),
    )
    @parallel (@idx ni) init_T!(thermal.T, xci[2], d, Ti, Tb)
    thermal_bcs!(thermal, thermal_bc)

    # dϕdT is read by Latent_HeatCapacity in the temperature formulation only
    args = (; P = @zeros(ni...), T = thermal.T, dϕdT = @zeros(ni...))
    pt_thermal = PTThermalCoeffs(backend, @fill(k0, ni...), @fill(ρ0 * cp0, ni...), dt, di, li; ϵ = 1.0e-11, CFL = 0.95 / √2)

    # Time loop
    t, it, iters = 0.0, 0, 0
    nt = Int(ceil(ttot / dt))
    time = [0.0]
    T_centre = [Ti] # first cell centre, Δy / 2 above the mid-plane
    while it < nt
        compute_melt_fraction_derivative!(args.dϕdT, rheology, args)
        out = heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            rheology,
            args,
            dt,
            grid;
            kwargs = (;
                igg,
                iterMax = 1.0e5,
                nout = 10,
                verbose = false,
                enthalpy,
            ),
        )
        iters += out.iter_count[end]

        t += dt
        it += 1
        push!(time, t)
        push!(T_centre, Array(thermal.T)[2, 2])
    end

    # Centre temperature against Eq. (1) and time to reach the solidus
    T_ref = T_analytical.(first(Array(xci[2])), max.(time, eps()), d, Ti, Tb, κ)
    t_solidus = crossing_time(time, T_centre, melting.T_s)
    name = "$(enthalpy ? "enthalpy" : "temperature")$(latent ? "" : "_no_latent_heat")"
    @printf("%-40s Δt = %.1f Myr: centre at 600 °C after %.1f Myr, %d PT iterations\n", name, dt / Myr, t_solidus / Myr, iters)
    latent || @printf(
        "%-40s max |T - Eq. (1)| = %.2f K; Eq. (1) reaches 600 °C after %.1f Myr\n",
        "", maximum(abs, T_centre .- T_ref), crossing_time(time, T_ref, melting.T_s) / Myr,
    )

    take(figdir)
    fig = Figure(size = (1000, 450))
    ax1 = Axis(fig[1, 1], xlabel = "T [°C]", ylabel = "distance from mid-plane [km]", title = "t = $(round(t / Myr)) Myr")
    ax2 = Axis(fig[1, 2], xlabel = "time [Myr]", ylabel = "centre temperature [°C]", title = name)
    lines!(ax1, Array(thermal.T)[2, 2:(end - 1)] .- 273.15, Array(xci[2]) ./ 1.0e3, color = :black)
    lines!(ax2, time ./ Myr, T_ref .- 273.15, color = :gray, label = "Eq. (1), no latent heat")
    lines!(ax2, time ./ Myr, T_centre .- 273.15, color = :black, label = "JustRelax")
    hlines!(ax2, [600.0], color = :gray, linestyle = :dot)
    axislegend(ax2)
    save(joinpath(figdir, "$(name)_dt$(dt / Myr)Myr.png"), fig)

    return time, T_centre, t_solidus
end

nx = 4
ny = 120
figdir = "Stuewe1995"
igg = if !(JustRelax.MPI.Initialized())
    IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
else
    igg
end

Myr = 1.0e6 * 3600 * 24 * 365.25
main(igg; nx, ny, figdir, latent = false)
for enthalpy in (false, true), dt in (0.5, 1.0, 2.0) .* Myr
    main(igg; nx, ny, figdir, enthalpy, dt)
end
