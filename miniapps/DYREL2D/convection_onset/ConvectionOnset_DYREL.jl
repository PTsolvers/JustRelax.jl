# Onset of Rayleigh-Benard convection, solved with DYREL.
# A conductive layer heated from below is perturbed by the marginal mode cos(πx/lx)·sin(πy/ly). In a
# free-slip box of aspect ratio a = lx/ly, linear stability (e.g. Turcotte & Schubert, Geodynamics)
# gives the growth rate of the velocity and the critical Rayleigh number; see `growth_rate` and `Ra_critical`.
# Run with `julia --project=miniapps --startup-file=no <this file>`.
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

using JustPIC
const backend_JP = @static if backend_name == "CUDA"
    CUDA.CUDABackend
elseif backend_name == "AMDGPU"
    AMDGPU.ROCBackend
else
    JustPIC.CPU
end

using GeoParams, CairoMakie

# with k = π/a; the growth rate is in units of κ/ly²
Ra_critical(a) = (π^2 / a^2 + π^2)^3 / (π^2 / a^2)
growth_rate(Ra, a) = (Ra / Ra_critical(a) - 1) * (π^2 / a^2 + π^2)

@parallel_indices (i, j) function init_T!(T, x, y, lx, ly, Ttop, ΔT, amplitude)
    T[i + 1, j + 1] = Ttop - ΔT * y[j] / ly + amplitude * ΔT * cos(π * x[i] / lx) * sin(-π * y[j] / ly)
    return nothing
end

# Returns the numerical and the analytical growth rate, in units of κ/ly²
function convection_onset_DYREL(;
        Ra = 1.0e3, aspect = 1.0, ny = 32, nx = round(Int, aspect * ny), amplitude = 1.0e-2,
        dt_nd = 2.5e-4, nt = 40, ϵ = 1.0e-8, init_MPI = true, finalize_MPI = false, figdir = nothing
    )
    ni = nx, ny
    ly = 1.0e6
    li = lx, _ = aspect * ly, ly
    di = @. li / ni
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = init_MPI)...)
    grid = Geometry(ni, li; origin = (0.0, -ly))
    (; xci) = grid

    ρ0, α, Cp, k, g, Ttop, ΔT = 4.0e3, 2.5e-5, 1.25e3, 5.0, 10.0, 273.0, 1.0e3
    κ = k / (ρ0 * Cp)
    dt = dt_nd * ly^2 / κ

    # the Rayleigh number sets the viscosity
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = PT_Density(; ρ0 = ρ0, T0 = Ttop, α = α, β = 0.0),
            HeatCapacity = ConstantHeatCapacity(; Cp = Cp),
            Conductivity = ConstantConductivity(; k = k),
            CompositeRheology = CompositeRheology((LinearViscous(; η = ρ0 * g * α * ΔT * ly^3 / (κ * Ra)),)),
            Gravity = ConstantGravity(; g = g),
        ),
    )
    # Boussinesq: the temperature dependence of the density enters only the buoyancy
    rheology_thermal = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = ρ0),
            HeatCapacity = ConstantHeatCapacity(; Cp = Cp),
            Conductivity = ConstantConductivity(; k = k),
        ),
    )
    # a single phase everywhere
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    foreach(f -> fill!(getfield(phase_ratios, f).data, 1.0), fieldnames(typeof(phase_ratios)))

    thermal = ThermalArrays(backend, ni)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = Ttop, bot = Ttop + ΔT),
    )
    @parallel (@idx ni) init_T!(thermal.T, xci..., lx, ly, Ttop, ΔT, amplitude)
    thermal_bcs!(thermal, thermal_bc)

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    args = (; T = thermal.T, P = stokes.P, dt = Inf)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ = ϵ)
    # the thermal tolerance is an absolute residual in W/m³: scale it with the conductive heat flow
    pt_thermal = PTThermalCoeffs(
        backend, rheology_thermal, phase_ratios, args, dt, ni, di, li; ϵ = ϵ * k * ΔT / ly^2, CFL = 0.5 / √2.1
    )
    weno = WENO5(backend, Val(2), ni .+ 1)
    T_WENO, Vx_c, Vy_c = @zeros(ni...), @zeros(ni...), @zeros(ni...)

    Vrms = Float64[]
    for it in 0:nt
        compute_ρg!(ρg[2], phase_ratios, rheology, args)
        solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 5.0e3 * ny,
                total_iterMax = 5.0e3 * ny,
                linear_viscosity = true,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        @views @. Vx_c = (stokes.V.Vx[1:(end - 1), 2:(end - 1)] + stokes.V.Vx[2:end, 2:(end - 1)]) / 2
        @views @. Vy_c = (stokes.V.Vy[2:(end - 1), 1:(end - 1)] + stokes.V.Vy[2:(end - 1), 2:end]) / 2
        push!(Vrms, sqrt((sum(abs2, Vx_c) + sum(abs2, Vy_c)) / prod(ni)))
        it == nt && break

        heatdiffusion_PT!(
            thermal, pt_thermal, thermal_bc, rheology_thermal, args, dt, grid;
            kwargs = (; igg, phase = phase_ratios, iterMax = 50.0e3, nout = 10, verbose = false),
        )
        T_WENO .= @view(thermal.T[2:(end - 1), 2:(end - 1)])
        WENO_advection!(T_WENO, (Vx_c, Vy_c), weno, di, dt)
        @views thermal.T[2:(end - 1), 2:(end - 1)] .= T_WENO
        thermal_bcs!(thermal, thermal_bc)
    end

    if !isnothing(figdir)
        take(figdir)
        x, y = xci[1] ./ ly, xci[2] ./ ly .+ 1
        T = Array(thermal.T)[2:(end - 1), 2:(end - 1)]
        δT = [(T[i, j] - Ttop) / ΔT - (1 - y[j]) for i in eachindex(x), j in eachindex(y)]
        fig = Figure(size = (800, 500))
        ax = Axis(fig[1, 1]; aspect = DataAspect(), title = "Ra = $(round(Ra; digits = 1)), t = $(nt * dt_nd) h²/κ", xlabel = "x / h", ylabel = "y / h")
        hm = heatmap!(ax, x, y, δT; colormap = :vik)
        Colorbar(fig[1, 2], hm; label = "temperature perturbation / ΔT")
        s = 1:4:nx, 1:4:ny
        arrows2d!(ax, x[s[1]], y[s[2]], Array(Vx_c)[s...], Array(Vy_c)[s...]; lengthscale = 0.1 / maximum(abs, Vy_c), align = :center, color = :black)
        save(joinpath(figdir, "ConvectionOnset_DYREL.png"), fig)
    end
    finalize_global_grid(; finalize_MPI = finalize_MPI)

    # the first half of the run is discarded as the transient
    n = nt ÷ 2
    return log(Vrms[end] / Vrms[end - n]) / (n * dt_nd), growth_rate(Ra, aspect)
end

# Returns the growth rates and the critical Rayleigh number, where the growth rate crosses zero
function convection_onset_sweep(; aspect = 1.0, Ras = Ra_critical(aspect) .* (0.8, 0.9, 1.1, 1.2), kwargs...)
    σ = map(Ras) do Ra
        first(convection_onset_DYREL(; Ra, aspect, init_MPI = !JustRelax.MPI.Initialized(), kwargs...))
    end
    i = findlast(<(0), σ)
    Ra_c = Ras[i] - σ[i] * (Ras[i + 1] - Ras[i]) / (σ[i + 1] - σ[i])
    return Ras, σ, Ra_c
end

# Growth rate against Ra, and critical Ra against the wavelength λ = 2·aspect, for each aspect ratio
function convection_onset_figure(; aspects = (1.0, √2), figdir = "ConvectionOnset_DYREL", kwargs...)
    take(figdir)
    fig = Figure(size = (1000, 450))
    ax1 = Axis(fig[1, 1]; xlabel = "Ra", ylabel = "growth rate [κ/h²]")
    ax2 = Axis(fig[1, 2]; xlabel = "wavelength λ / h", ylabel = "critical Ra")
    λ = range(1, 6; length = 200)
    lines!(ax2, λ, Ra_critical.(λ ./ 2); color = :black, label = "linear stability")
    results = map(enumerate(aspects)) do (n, aspect)
        Ras, σ, Ra_c = convection_onset_sweep(; aspect, kwargs...)
        label = "aspect ratio $(round(aspect; digits = 3))"
        Ra = range(extrema(Ras)...; length = 2)
        lines!(ax1, Ra, growth_rate.(Ra, aspect); color = Cycled(n), label)
        scatter!(ax1, collect(Ras), collect(σ); color = Cycled(n))
        scatter!(ax2, [2aspect], [Ra_c]; color = Cycled(n), label)
        Ras, σ, Ra_c
    end
    hlines!(ax1, 0; color = :gray, linestyle = :dash)
    axislegend(ax1; position = :lt)
    axislegend(ax2; position = :ct)
    save(joinpath(figdir, "ConvectionOnset_DYREL_sweep.png"), fig)
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    convection_onset_DYREL(; Ra = 1.2 * Ra_critical(√2), aspect = √2, figdir = "ConvectionOnset_DYREL")
    for (aspect, (Ras, σ, Ra_c)) in zip((1.0, √2), convection_onset_figure())
        for (Ra, s) in zip(Ras, σ)
            println("aspect = $aspect, Ra = $Ra: growth rate = $s κ/h², analytical = $(growth_rate(Ra, aspect)) κ/h²")
        end
        println("aspect = $aspect: critical Ra = $Ra_c, analytical = $(Ra_critical(aspect))")
    end
end
