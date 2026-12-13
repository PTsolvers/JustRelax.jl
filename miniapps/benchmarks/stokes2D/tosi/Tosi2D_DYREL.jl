# Viscoplastic thermal convection benchmark of Tosi et al. (2015), doi:10.1002/2015GC005807,
# solved with DYREL. Nondimensional unit square, free slip, T = 1 at the bottom and 0 at the top,
# insulating side walls, surface Rayleigh number Ra = 100. The viscosity is
#   case 1: η = η_lin(T, z)
#   case 2: η = 2 / (1/η_lin + 1/η_plast)
# with η_lin = exp(-γ_T T + γ_z z), z = 1 - y the depth, and η_plast = η* + σ_Y / √(ε̇:ε̇).
# The model runs until Nu and Vrms are steady and compares the diagnostics with Table 2 of the paper.
# Run with
#   julia --project=miniapps --startup-file=no miniapps/benchmarks/stokes2D/tosi/Tosi2D_DYREL.jl [n] [cases...]
# where n is the number of cells in each direction (default 64) and cases defaults to 1 2.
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

using GeoParams, CairoMakie, JLD2, Printf

# Table 1 of Tosi et al. (2015); η* = 0 and σ_Y = 0 select the linear law
tosi_parameters(case) = (
    (; γT = log(1.0e5), γz = log(1.0), ηstar = 0.0, σY = 0.0),
    (; γT = log(1.0e5), γz = log(1.0), ηstar = 1.0e-3, σY = 1.0),
)[case]

## Viscosity law. JustRelax passes εII = √(ε̇:ε̇ / 2) and τII = 2η εII.
@inline η_linear(p, T, depth) = exp(-p.γT * T + p.γz * depth)

@inline function tosi_viscosity(p, εII, T, depth)
    ηlin = η_linear(p, T, depth)
    iszero(p.σY) && return ηlin
    ηplast = p.ηstar + p.σY / (√2 * εII)
    return 2 / (inv(ηlin) + inv(ηplast))
end

@inline tosi_τII(a::CustomRheology, εII; T = 0.0, depth = 0.0, kwargs...) =
    2 * tosi_viscosity(a.args, εII, T, depth) * εII

# Inverse of tosi_τII. With s = √(ε̇:ε̇) the plastic law gives A s² + B s - C = 0, whose positive
# root is taken in the form that avoids cancellation.
@inline function tosi_εII(a::CustomRheology, τII; T = 0.0, depth = 0.0, kwargs...)
    p = a.args
    ηlin = η_linear(p, T, depth)
    iszero(p.σY) && return τII / (2 * ηlin)
    A = 2√2 * ηlin * p.ηstar
    B = 2√2 * ηlin * p.σY - τII * (ηlin + p.ηstar)
    C = τII * p.σY
    D = sqrt(B^2 + 4 * A * C)
    s = B ≥ 0 ? 2 * C / (B + D) : (D - B) / (2 * A)
    return s / √2
end

@parallel_indices (i, j) function init_T!(T, x, y, A)
    T[i + 1, j + 1] = 1 - y[j] + A * cos(π * x[i]) * sin(π * y[j])
    return nothing
end

# Bilinear interpolation of a cell-centered field onto the cell centers of an n × n grid
function regrid(T, n)
    m = size(T, 1)
    xd = ((1:n) .- 0.5) ./ n
    function weights(x)
        s = clamp(x * m + 0.5, 1, m)
        i = min(floor(Int, s), m - 1)
        return i, s - i
    end
    out = zeros(n, n)
    for j in 1:n, i in 1:n
        (i0, wx), (j0, wy) = weights(xd[i]), weights(xd[j])
        out[i, j] = (1 - wx) * (1 - wy) * T[i0, j0] + wx * (1 - wy) * T[i0 + 1, j0] +
            (1 - wx) * wy * T[i0, j0 + 1] + wx * wy * T[i0 + 1, j0 + 1]
    end
    return out
end

# Diagnostics of section 3 of Tosi et al. (2015), from host copies of the fields
function tosi_diagnostics(stokes, thermal, Ra, di)
    dx, dy = di
    T = Array(thermal.T)
    Tc = T[2:(end - 1), 2:(end - 1)]
    Vx, Vy = Array(stokes.V.Vx), Array(stokes.V.Vy)
    Vxc = @views (Vx[1:(end - 1), 2:(end - 1)] .+ Vx[2:end, 2:(end - 1)]) ./ 2
    Vyc = @views (Vy[2:(end - 1), 1:(end - 1)] .+ Vy[2:(end - 1), 2:end]) ./ 2
    # second-order one-sided gradient from the wall temperature (0 at the top, 1 at the bottom)
    # and the two nearest cell centers
    dTdy_top = @views (9 .* Tc[:, end] .- Tc[:, end - 1]) ./ (3dy)
    dTdy_bot = @views (9 .* Tc[:, 1] .- Tc[:, 2] .- 8) ./ (3dy)
    # surface velocity: free slip makes the top row of Vx the surface value to second order
    us = Vx[:, end - 1]
    trapz(f) = (sum(f) - (f[1] + f[end]) / 2) * dx
    εxx, εyy = Array(stokes.ε.xx), Array(stokes.ε.yy)
    εxy = Array(stokes.ε.xy)
    εxyc = @views (εxy[1:(end - 1), 1:(end - 1)] .+ εxy[2:end, 1:(end - 1)] .+ εxy[1:(end - 1), 2:end] .+ εxy[2:end, 2:end]) ./ 4
    η, ηv = Array(stokes.viscosity.η), Array(stokes.viscosity.ηv)
    Φ = sum(@. 2η * (εxx^2 + εyy^2 + 2εxyc^2)) * dx * dy
    W = sum(Tc .* Vyc) * dx * dy
    return (;
        T_mean = sum(Tc) * dx * dy,
        Nu_top = sum(dTdy_top) * dx,
        Nu_bot = -sum(dTdy_bot) * dx,
        Vrms = sqrt(sum(@. Vxc^2 + Vyc^2) * dx * dy),
        Vrms_surf = sqrt(trapz(us .^ 2)),
        Vmax_surf = maximum(us),
        η_min = min(minimum(η), minimum(ηv)),
        η_max = max(maximum(η), maximum(ηv)),
        W = W,
        Φ_Ra = Φ / Ra,
        δ = abs(W - Φ / Ra) / max(W, Φ / Ra),
    )
end

"""
    tosi2D(; case, n, kwargs...)

Run case `case` of Tosi et al. (2015) on an `n × n` grid until the relative change of `Nu_top`,
`Nu_bot` and `Vrms` over a time `Δt_steady` falls below `steady_tol`, or until `tmax`. Each Stokes
solve is followed by `n_sub` thermal steps limited by `CFL`. `T0`, a cell-centered temperature field
of any square resolution, replaces the initial condition.
"""
function tosi2D(;
        case = 1, n = 64, Ra = 100.0, tmax = 2.0, Δt_steady = 0.01, steady_tol = 1.0e-4,
        CFL = 0.5, n_sub = 5n ÷ 8, ϵ = 1.0e-6, T0 = nothing, nout = 100, init_MPI = true, finalize_MPI = false, verbose = true,
    )
    ni = n, n
    li = 1.0, 1.0
    igg = IGG(init_global_grid(n, n, 1; init_MPI = init_MPI)...)
    grid = Geometry(ni, li; origin = (0.0, 0.0))
    (; xci) = grid
    di = @. li / ni

    # κ = k / (ρ Cp) = 1; the buoyancy is written directly into ρg
    creep = CustomRheology(tosi_εII, tosi_τII, tosi_parameters(case))
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 1.0),
            HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
            Conductivity = ConstantConductivity(; k = 1.0),
            CompositeRheology = CompositeRheology((creep,)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    foreach(f -> fill!(getfield(phase_ratios, f).data, 1.0), fieldnames(typeof(phase_ratios)))

    thermal = ThermalArrays(backend, ni)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = 0.0, bot = 1.0),
    )
    if isnothing(T0)
        @parallel (@idx ni) init_T!(thermal.T, xci..., 0.01)
    else
        copyto!(@view(thermal.T[2:(end - 1), 2:(end - 1)]), PTArray(backend)(regrid(T0, n)))
    end
    thermal_bcs!(thermal, thermal_bc)

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...)
    depth = PTArray(backend)([1 - y for _ in xci[1], y in xci[2]])
    args = (; T = thermal.T, P = stokes.P, depth)
    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)
    compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, Inf; ϵ)
    dt_diff = min(di...)^2 / 4
    pt_thermal = PTThermalCoeffs(
        backend, rheology, phase_ratios, args, dt_diff, ni, di, li; ϵ = 1.0e-8, CFL = 0.5 / √2.1
    )
    weno = WENO5(backend, Val(2), ni .+ 1)
    T_WENO, Vx_c, Vy_c = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    linear = iszero(tosi_parameters(case).σY)

    history = (; t = Float64[], Nu_top = Float64[], Nu_bot = Float64[], Vrms = Float64[], iterations = Int[])
    t, it, steady = 0.0, 0, false
    t_check, check = 0.0, nothing
    wall0 = time()
    d = nothing
    wall = @elapsed while t ≤ tmax
        @views @. ρg[2] = -Ra * thermal.T[2:(end - 1), 2:(end - 1)]
        compute_viscosity!(stokes, phase_ratios, args, rheology, (-Inf, Inf))
        out = solve_DYREL!(
            stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, Inf, igg;
            kwargs = (;
                verbose_PH = false,
                verbose_DR = false,
                iterMax = 100.0e3,
                total_iterMax = 500.0e3,
                linear_viscosity = linear,
                update_material = false,
                viscosity_cutoff = (-Inf, Inf),
            )
        )
        out.converged || error("DYREL did not converge at step $it, t = $t (error $(out.err))")
        @views @. Vx_c = (stokes.V.Vx[1:(end - 1), 2:(end - 1)] + stokes.V.Vx[2:end, 2:(end - 1)]) / 2
        @views @. Vy_c = (stokes.V.Vy[2:(end - 1), 1:(end - 1)] + stokes.V.Vy[2:(end - 1), 2:end]) / 2

        d = tosi_diagnostics(stokes, thermal, Ra, di)
        push!(history.t, t)
        push!(history.Nu_top, d.Nu_top)
        push!(history.Nu_bot, d.Nu_bot)
        push!(history.Vrms, d.Vrms)
        push!(history.iterations, out.iter)
        if verbose && it % nout == 0
            @printf("case %d, solve %6d, t = %.5f, Nu_top = %.5f, Nu_bot = %.5f, Vrms = %.4f, DYREL iterations = %d, wall time = %.0f s\n", case, it, t, d.Nu_top, d.Nu_bot, d.Vrms, out.iter, time() - wall0)
            flush(stdout)
        end
        if t ≥ t_check + Δt_steady
            x = (d.Nu_top, d.Nu_bot, d.Vrms)
            if !isnothing(check)
                change = maximum(abs.(x .- check) ./ abs.(x))
                verbose && @printf("t = %.4f: relative change over the last %.3f = %.2e\n", t, t - t_check, change)
                steady = change < steady_tol
                steady && break
            end
            t_check, check = t, x
        end

        # The velocity is held fixed over `n_sub` thermal steps, which makes the transient inexact but
        # not the steady state. The default keeps the time between Stokes solves independent of `n`.
        dt = min(CFL * min(di...) / maximum(abs, (maximum(abs, stokes.V.Vx), maximum(abs, stokes.V.Vy))), dt_diff)
        for _ in 1:n_sub
            res = heatdiffusion_PT!(
                thermal, pt_thermal, thermal_bc, rheology, args, dt, grid;
                kwargs = (; igg, phase = phase_ratios, iterMax = 50.0e3, nout = 10, verbose = false),
            )
            last(res.norm_ResT) ≤ pt_thermal.ϵ || error("thermal diffusion did not converge at t = $t")
            T_WENO .= @view(thermal.T[2:(end - 1), 2:(end - 1)])
            WENO_advection!(T_WENO, (Vx_c, Vy_c), weno, di, dt)
            @views thermal.T[2:(end - 1), 2:(end - 1)] .= T_WENO
            thermal_bcs!(thermal, thermal_bc)
            t += dt
        end
        it += 1
    end
    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return (;
        case, n, n_sub, steady, t, solves = it, wall,
        diagnostics = d, history,
        T = Array(thermal.T)[2:(end - 1), 2:(end - 1)], η = Array(stokes.viscosity.η),
        Vx = Array(Vx_c), Vy = Array(Vy_c), xc = Array(xci[1]), yc = Array(xci[2]),
    )
end

# Table 2 of Tosi et al. (2015): YACC, Plaatjes, CHIC, GAIA, StreamV, StagYY, FEniCS, Fluidity,
# ELEFANT and ASPECT (the spectral code MC3D, which averages the viscosity laterally, is left out).
# In case 1 the viscosity range, 1e-5 to 1, is set by the boundary temperatures.
const tosi_reference = (
    (;
        T_mean = [0.7767, 0.7759, 0.7758, 0.7759, 0.776, 0.776, 0.7759, 0.7758, 0.7758, 0.7768],
        Nu_top = [3.4298, 3.4159, 3.426, 3.4213, 3.4091, 3.419, 3.5889, 3.4253, 3.4214, 3.4305],
        Nu_bot = [3.3143, 3.4159, 3.4259, 3.4213, 3.4091, 3.419, 3.4231, 3.3795, 3.313, 3.4142],
        Vrms = [251.7997, 249.54, 249.2985, 250.0738, 252.0906, 249.541, 249.573, 248.9252, 249.134, 251.3069],
        Vrms_surf = [1.8298, 1.878, 1.8999, 1.8836, 1.8823, 1.8723, 1.8698, 1.8474, 1.8642, 1.8695],
        Vmax_surf = [2.5516, 2.618, 2.6477, 2.6254, 2.64, 2.6104, 2.6066, 2.5761, 2.6119, 2.6064],
        W = [2.4583, 2.369, 2.431, 2.4121, 2.4071, 2.4189, 2.4246, 2.4148, 2.4316, 2.4282],
        Φ_Ra = [2.4333, 2.4119, 2.4189, 2.4165, 2.392, 2.4182, 2.4246, 2.4148, 2.4276, 2.4281],
    ),
    (;
        T_mean = [0.6058, 0.6034, 0.6034, 0.6071, 0.6068, 0.6029, 0.603203, 0.6027, 0.6036, 0.6049],
        Nu_top = [8.5278, 8.556, 8.5428, 8.5217, 8.6489, 8.5491, 8.74753, 8.5693, 8.5115, 8.5758],
        Nu_bot = [8.399, 8.5565, 8.5427, 8.5217, 8.6489, 8.5491, 8.64402, 8.5407, 8.4465, 8.5502],
        Vrms = [142.202, 140.6809, 140.4654, 141.1409, 143.8518, 140.339, 140.522, 140.1871, 140.7087, 141.594],
        Vrms_surf = [105.1767, 104.729, 104.5639, 102.85, 105.0283, 104.582, 104.585, 104.4883, 104.1228, 104.9587],
        Vmax_surf = [122.3238, 121.8606, 121.6508, 119.412, 122.9754, 121.668, 121.696, 121.5673, 121.766, 122.1282],
        η_min = 1.0e-5 .* [1.9853, 1.99, 1.9853, 1.985, 2.08, 2.0173, 1.9607, 1.9854, 2.06, 1.9853],
        η_max = [1.6095, 1.9421, 1.6317, 1.7887, 1.04, 1.586, 1.7959, 1.8918, 1.85, 1.8748],
        W = [7.6222, 7.5521, 7.543, 7.5199, 7.64, 7.5484, 7.55153, 7.5431, 7.5665, 7.5879],
        Φ_Ra = [7.6194, 7.5494, 7.535, 7.469, 7.6422, 7.5339, 7.55153, 7.5431, 7.5585, 7.5879],
    ),
)

function print_comparison(r)
    ref = tosi_reference[r.case]
    @printf("\nCase %d, %d × %d, steady = %s, t = %.4f, %d Stokes solves, %.1f s\n", r.case, r.n, r.n, r.steady, r.t, r.solves, r.wall)
    @printf("%-10s %12s %12s %12s %12s %9s\n", "quantity", "JustRelax", "mean", "min", "max", "diff %")
    for k in keys(ref)
        v, m = r.diagnostics[k], sum(ref[k]) / length(ref[k])
        @printf("%-10s %12.5g %12.5g %12.5g %12.5g %+9.2f\n", k, v, m, extrema(ref[k])..., 100 * (v - m) / m)
    end
    @printf("%-10s %12.3g\n", "δ", r.diagnostics.δ)
    return nothing
end

# Fields of the finest run of each case, and the difference of the diagnostics of all runs from the
# mean of the published values
function tosi_figures(results; figdir = "Tosi_DYREL")
    take(figdir)
    cases = sort(unique(r.case for r in results))
    finest = [argmax(r -> r.n, filter(r -> r.case == c, results)) for c in cases]
    fig = Figure(size = (900, 420 * length(cases)))
    for (row, r) in enumerate(finest)
        ax1 = Axis(fig[row, 1]; aspect = DataAspect(), title = "Case $(r.case), $(r.n)²: temperature", xlabel = "x", ylabel = "y")
        hm1 = heatmap!(ax1, r.xc, r.yc, r.T; colormap = :lajolla, colorrange = (0, 1))
        s = 1:max(1, r.n ÷ 16):r.n
        arrows2d!(ax1, r.xc[s], r.yc[s], r.Vx[s, s], r.Vy[s, s]; lengthscale = 0.06 / maximum(hypot.(r.Vx, r.Vy)), align = :center, color = :black)
        Colorbar(fig[row, 2], hm1; label = "T")
        ax2 = Axis(fig[row, 3]; aspect = DataAspect(), title = "Case $(r.case), $(r.n)²: viscosity", xlabel = "x", ylabel = "y")
        hm2 = heatmap!(ax2, r.xc, r.yc, log10.(r.η); colormap = :viridis)
        Colorbar(fig[row, 4], hm2; label = "log₁₀ η")
    end
    save(joinpath(figdir, "Tosi_fields.png"), fig)

    labels = (T_mean = "⟨T⟩", Nu_top = "Nu top", Nu_bot = "Nu bot", Vrms = "Vrms", Vrms_surf = "Vrms surf", Vmax_surf = "Vmax surf", η_min = "η min", W = "⟨W⟩", Φ_Ra = "⟨Φ⟩/Ra")
    fig = Figure(size = (900, 330 * length(cases)))
    for (row, c) in enumerate(cases)
        ref = tosi_reference[c]
        # the published η_max spans 1.04 to 1.94 and would set the scale of the plot
        k = filter(!=(:η_max), collect(keys(ref)))
        m = [sum(ref[q]) / length(ref[q]) for q in k]
        x = 1:length(k)
        ax = Axis(fig[row, 1]; title = "Case $c", xticks = (x, [labels[q] for q in k]), ylabel = "difference from the mean [%]")
        rangebars!(ax, x, [100 * (minimum(ref[q]) / mq - 1) for (q, mq) in zip(k, m)], [100 * (maximum(ref[q]) / mq - 1) for (q, mq) in zip(k, m)]; color = :gray, linewidth = 8, label = "published codes")
        for (j, r) in enumerate(sort(filter(r -> r.case == c, results); by = r -> r.n))
            scatter!(ax, x, [100 * (r.diagnostics[q] / mq - 1) for (q, mq) in zip(k, m)]; color = Cycled(j), markersize = 10, label = "JustRelax $(r.n)²")
        end
        hlines!(ax, 0; color = :black, linewidth = 0.5)
        axislegend(ax; position = :lt)
    end
    save(joinpath(figdir, "Tosi_diagnostics.png"), fig)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    n = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 64
    cases = length(ARGS) ≥ 2 ? parse.(Int, ARGS[2:end]) : [1, 2]
    figdir = "Tosi_DYREL"
    take(figdir)
    # each case reaches steady state on a 32 × 32 grid first, then continues on the n × n grid
    results = []
    for case in cases
        r = nothing
        for m in unique((32, n))
            r = tosi2D(; case, n = m, T0 = isnothing(r) ? nothing : r.T, init_MPI = !JustRelax.MPI.Initialized())
            jldsave(joinpath(figdir, "Tosi_case$(case)_$(m).jld2"); result = r)
            print_comparison(r)
            r.steady || error("case $case did not reach steady state on the $m × $m grid by t = $(r.t)")
            push!(results, r)
        end
    end
    tosi_figures(results; figdir)
end
