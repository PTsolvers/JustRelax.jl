# Resolution and parameter sweeps behind the figures and tables of the 2D benchmark pages whose
# miniapp runs a single model. Run from the repository root with one benchmark name:
#   julia --project=miniapps --startup-file=no docs/figures/makie/stokes_benchmarks.jl channel_flow
# Names: channel_flow, layered_flow, viscosity_grooves, mms, sinking_block, simple_shear,
# rayleigh_taylor_free_surface, and `van_keken <final_*.jld2>...` for the outputs of
# `VanKeken_DYREL.jl <n>`, coarsest first.
using CairoMakie, JLD2, Printf

const name = ARGS[1]
const root = joinpath(@__DIR__, "..", "..", "..")
const miniapps = joinpath(root, "miniapps", "DYREL2D")
const drivers = Dict(
    "channel_flow" => "channel_flow/PowerLawChannel_DYREL.jl",
    "layered_flow" => "variable_viscosity/VariableViscosity_DYREL.jl",
    "viscosity_grooves" => "variable_viscosity/VariableViscosity_DYREL.jl",
    "mms" => "mms/MMS_DYREL.jl",
    "sinking_block" => "sinking_block/SinkingBlock2D.jl",
    "simple_shear" => "shear_band/ShearBand2D_DYREL_SimpleShearPeriodic.jl",
    "rayleigh_taylor_free_surface" => "free_surface_stabilization/RayleighTaylor2D_VariationalDYREL.jl",
)
name == "van_keken" || include(joinpath(miniapps, drivers[name]))

save_png(asset, fig) = save(joinpath(root, "docs", "src", "assets", "benchmark_$asset.png"), fig; px_per_unit = 2)

function with_grid(f, nx, ny)
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = !JustRelax.MPI.Initialized())...)
    result = f(igg)
    finalize_global_grid(; finalize_MPI = false)
    flush(stdout)
    return result
end

# error axis with one tick per resolution
resolution_axis(position, ns, xlabel, ylabel) =
    Axis(position; xscale = log10, yscale = log10, xlabel, ylabel, xticks = (ns, string.(ns)))

second_order!(ax, ns, e0) =
    lines!(ax, ns, e0 .* (ns[1] ./ ns) .^ 2; color = :gray, linestyle = :dash, label = "second order")

function channel_flow()
    fig = Figure(; size = (1000, 420))
    ax1 = Axis(fig[1, 1]; xlabel = "Vx / maximum", ylabel = "y")
    ax2 = resolution_axis(fig[1, 2], [16, 32, 64, 128], "cells across the channel", "relative L2 error of Vx")
    for (m, ns) in ((1, [16, 32, 64]), (3, [16, 32, 64, 128]))
        runs = map(n -> with_grid(igg -> main(igg; nx = 8, ny = n, m), 8, n), ns)
        errors = first.(runs)
        foreach((n, e) -> @printf("channel flow, m = %d, %d cells: %.2e\n", m, n, e), ns, errors)
        _, y, Vx, sol = runs[2]
        lines!(ax1, sol ./ maximum(sol), y; color = :black, linewidth = 2, label = "analytical")
        scatter!(ax1, Vx ./ maximum(sol), y; color = Cycled(m == 1 ? 1 : 2), label = "m = $m, 32 cells")
        scatterlines!(ax2, ns, errors; color = Cycled(m == 1 ? 1 : 2), label = "m = $m")
        m == 3 && second_order!(ax2, ns, errors[1])
    end
    axislegend(ax1; position = :lc, unique = true)
    axislegend(ax2; position = :rt)
    return save_png("channel_flow", fig)
end

function layered()
    ns = [32, 64, 128, 256]
    fig = Figure(; size = (1000, 420))
    ax1 = Axis(fig[1, 1]; xlabel = "Vx", ylabel = "y")
    ax2 = resolution_axis(fig[1, 2], ns, "cells across the layers", "L2 error")
    for β in (0.1, 0.01)
        runs = map(n -> with_grid(igg -> layered_flow(igg; nx = 8, ny = n, β), 8, n), ns)
        errors = [e.vx for (e, _) in runs]
        foreach((n, e) -> @printf("layered flow, β = %.2f, %d cells: %.2e\n", β, n, e), ns, errors)
        s = last(last(runs))
        lines!(ax1, s.Vx[1, :], s.xc[2]; linewidth = 2, label = "β = $β")
        scatterlines!(ax2, ns, errors; label = "β = $β")
        β == 0.1 && second_order!(ax2, ns, errors[1])
    end
    axislegend(ax1; position = :lt)
    axislegend(ax2; position = :rt)
    return save_png("layered_flow", fig)
end

function grooves()
    ns = [16, 32, 64, 128]
    fig = Figure(; size = (1000, 420))
    ax2 = resolution_axis(fig[1, 3], ns, "cells per side", "L2 error")
    for (c, L) in enumerate((1, 2, 3))
        runs = map(n -> with_grid(igg -> viscosity_grooves(igg; nx = n, L = float(L)), n, n), ns)
        for (n, (e, _)) in zip(ns, runs)
            @printf("viscosity grooves, L = %d, %d²: Vx %.2e, Vy %.2e, P %.2e\n", L, n, e.vx, e.vy, e.p)
        end
        scatterlines!(ax2, ns, [e.vx for (e, _) in runs]; color = Cycled(c), label = "Vx, L = $L")
        scatterlines!(ax2, ns, [e.p for (e, _) in runs]; color = Cycled(c), marker = :utriangle, linestyle = :dot, label = "P, L = $L")
        if L == 3
            s = last(last(runs))
            ax1 = Axis(fig[1, 1]; aspect = 1, title = "viscosity, L = 3", xlabel = "x", ylabel = "y")
            Colorbar(fig[1, 2], heatmap!(ax1, s.xc..., s.η; colormap = :batlow))
        end
    end
    Legend(fig[1, 4], ax2)
    return save_png("viscosity_grooves", fig)
end

function mms()
    ns = [16, 32, 64, 128, 256, 512, 1024]
    runs = map(n -> with_grid(igg -> main(igg; nx = n, figdir = mktempdir()), n, n), ns)
    for (n, (e, iters)) in zip(ns, runs)
        @printf("MMS, %d²: Vx %.2e, Vy %.2e, P %.2e, %d iterations\n", n, e.vx, e.vy, e.p, iters.iter)
    end
    save_png("mms_fields", runs[3][3])
    h = 10 ./ ns
    fig = Figure(; size = (600, 500))
    ax = Axis(fig[1, 1]; xscale = log10, yscale = log10, xlabel = "h", ylabel = "relative L2 error")
    for (f, label) in ((:vx, "Vx"), (:vy, "Vy"), (:p, "P"))
        scatterlines!(ax, h, [getfield(e, f) for (e, _) in runs]; label)
    end
    lines!(ax, h, runs[1][1].vx .* (h ./ h[1]) .^ 2; color = :black, linestyle = :dash, label = "h²")
    axislegend(ax; position = :rb)
    return save_png("mms_convergence", fig)
end

function sinking_block()
    ratios = 10.0 .^ (-2:4)
    fig = Figure(; size = (760, 480))
    ax = Axis(fig[1, 1]; xscale = log10, xlabel = "η₂/η₁", ylabel = "|vy| η₁ / δρ")
    for (n, δρ) in ((32, 100), (64, 100), (128, 100), (64, 25))
        v = map(ratios) do ratio
            v_block = with_grid(igg -> sinking_block2D(igg; ar = 1, nx = n, ny = n, δρ, η_block = ratio * 1.0e21, figdir = nothing), n, n)
            scaled = abs(v_block) * 1.0e21 / δρ
            @printf("sinking block, %d², δρ = %d, η₂/η₁ = %.0e: %.4e\n", n, δρ, ratio, scaled)
            scaled
        end
        if δρ == 100
            scatterlines!(ax, ratios, v; label = "$(n)²")
        else
            scatter!(ax, ratios, v; marker = :xcross, color = :black, label = "$(n)², δρ = $δρ")
        end
    end
    axislegend(ax; position = :rt)
    return save_png("sinking_block_velocity", fig)
end

function simple_shear()
    steps = [12, 24, 48, 96]
    run(n, k) = mktempdir() do figdir
        t, τ, sol = with_grid(igg -> main(igg; nx = n, ny = n, Gi = 1.0, figdir, dt = 1 / k, nsteps = round(Int, 2.5k)), n, n)
        e = maximum(abs, τ .- sol)
        @printf("simple shear, %d², Δt = 1/%d: maximum error %.4f, plateau %.8f (analytical %.8f)\n", n, k, e, τ[end], sol[end])
        (; t, τ, sol, e)
    end
    runs = run.(16, steps)
    fine = run(32, 48)
    fig = Figure(; size = (1000, 420))
    ax1 = Axis(fig[1, 1]; xlabel = "time", ylabel = "τxy")
    lines!(ax1, runs[end].t, runs[end].sol; color = :black, linewidth = 3, label = "analytical")
    scatter!(ax1, runs[1].t, runs[1].τ; label = "DYREL, Δt = 1/12")
    axislegend(ax1; position = :rb)
    Δt = 1 ./ steps
    ax2 = Axis(
        fig[1, 2]; xscale = log10, yscale = log10, xlabel = "time step", ylabel = "maximum error in τxy",
        xticks = (Δt, ["1/$k" for k in steps]),
    )
    errors = getproperty.(runs, :e)
    lines!(ax2, Δt, errors[1] .* Δt ./ Δt[1]; color = :gray, linestyle = :dash, label = "first order")
    scatterlines!(ax2, Δt, errors; label = "16²")
    scatter!(ax2, [1 / 48], [fine.e]; marker = :xcross, color = Cycled(2), label = "32²")
    axislegend(ax2; position = :rb)
    return save_png("simple_shear", fig)
end

function free_surface()
    kyr = 1.0e3 * 3600 * 24 * 365.25
    fig = Figure(; size = (1100, 420))
    ax1 = Axis(
        fig[1, 1]; yscale = log10, xlabel = "time [kyr]", ylabel = "highest surface elevation [m]",
        limits = ((0, 500), (10, 1.0e5)),
    )
    ax2 = Axis(fig[1, 2]; yreversed = true, xlabel = "time [Myr]", ylabel = "depth of the dense layer [km]")
    for (free_surface, dt, nsteps) in ((false, 10.0, 50), (false, 2.5, 200), (true, 5.0, 400), (true, 10.0, 500))
        label = "$(free_surface ? "stabilized" : "not stabilized"), $(isinteger(dt) ? Int(dt) : dt) kyr"
        history = Float64[], Float64[], Float64[]
        with_grid(64, 64) do igg
            try
                main(igg, 64, 64; nsteps, dt = dt * kyr, fixed_dt = true, free_surface, figdir = nothing, history)
            catch err
                # the unstabilized run with the long step is expected to diverge
                (free_surface || dt < 10) && rethrow()
                @printf("%s: stopped in step %d: %s\n", label, length(history[1]) + 1, sprint(showerror, err))
            end
        end
        t, h, d = history
        for tk in (90.0, 500.0, 2000.0)
            i = findfirst(≈(tk * 1.0e3), t)
            isnothing(i) || @printf("%s, t = %.0f kyr: elevation %.2f m, depth %.3f km\n", label, tk, h[i], d[i] / 1.0e3)
        end
        lines!(ax1, t ./ 1.0e3, h; linewidth = 2, label)
        free_surface || dt < 10 ? lines!(ax2, t ./ 1.0e6, d ./ 1.0e3; linewidth = 2, color = Cycled(dt == 2.5 ? 2 : dt == 5 ? 3 : 4)) : nothing
    end
    axislegend(ax1; position = :rt)
    return save_png("rayleigh_taylor_free_surface", fig)
end

function van_keken(files)
    fig = Figure(; size = (1000, 440))
    ax1 = Axis(fig[1, 1]; xlabel = "time", ylabel = "Vrms", limits = (nothing, (0, 0.0035)))
    ax2 = Axis(fig[1, 2]; title = "First peak", xlabel = "time", limits = ((170, 280), (0.0022, 0.0034)))
    # range of the first peak of the four codes of van Keken et al. (1997)
    published = Rect(206, 0.00289, 10, 0.00021)
    poly!(ax1, published; color = (:gray, 0.5), strokewidth = 1, label = "published range")
    poly!(ax2, published; color = (:gray, 0.5), strokewidth = 1)
    for file in files
        n = match(r"final_(\d+)x", basename(file))[1]
        t, v = jldopen(f -> (f["trms"], f["Urms"]), file)
        early = t .< 500
        peak, i = findmax(v[early])
        k = findlast(≤(42), t)
        @printf("van Keken, %s²: %d steps, first peak %.6f at t = %.1f, growth rate to t = %.1f: %.4f\n", n, length(t), peak, t[i], t[k], log(v[k] / v[1]) / (t[k] - t[1]))
        lines!(ax1, t, v; linewidth = 2, label = "$(n)²")
        lines!(ax2, t, v; linewidth = 2)
    end
    axislegend(ax1; position = :rt)
    return save_png("van_keken", fig)
end

if name == "van_keken"
    van_keken(ARGS[2:end])
else
    Dict(
        "channel_flow" => channel_flow, "layered_flow" => layered, "viscosity_grooves" => grooves, "mms" => mms,
        "sinking_block" => sinking_block, "simple_shear" => simple_shear,
        "rayleigh_taylor_free_surface" => free_surface,
    )[name]()
end
