# NSinker: n dense, viscous spheres sinking in a unit cube, solved with DYREL.
# Solver robustness test of May, Brown & Le Pourhiet (2015) in the form of the ASPECT
# `benchmarks/nsinker` material model. With χ(x) = Π_s (1 - exp(-δ max(0, |x - c_s| - ω/2)²)),
# δ = 200, ω = 0.1 and c_s the sinker centers, the viscosity and the buoyancy are
#   η = (√R - 1/√R)(1 - χ) + 1/√R,   ρg = 10 (1 - χ) (gravity along -z),
# so η ranges from 1/√R outside to √R inside the sinkers (contrast R).
# No analytical solution: the quantities of interest are the DYREL iteration count and the
# final residual as functions of R, resolution and number of sinkers.
# Run with `julia --project=miniapps --startup-file=no <this file>`.
# Select the backend with ENV["JULIA_JUSTRELAX_BACKEND"] (CPU, CUDA or AMDGPU).

const backend_name = get(ENV, "JULIA_JUSTRELAX_BACKEND", "CPU")
@static if backend_name == "CUDA"
    using CUDA
elseif backend_name == "AMDGPU"
    using AMDGPU
end

using JustRelax, JustRelax.JustRelax3D

const backend = @static if backend_name == "CUDA"
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
elseif backend_name == "AMDGPU"
    JustRelax.AMDGPUBackend
else
    JustRelax.CPUBackend
end

using ParallelStencil

@static if backend_name == "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
elseif backend_name == "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
else
    @init_parallel_stencil(Threads, Float64, 3)
end

using JustPIC
const backend_JP = @static if backend_name == "CUDA"
    CUDA.CUDABackend
elseif backend_name == "AMDGPU"
    AMDGPU.ROCBackend
else
    JustPIC.CPU
end

using GeoParams, CairoMakie, Printf

# sinker centers of the ASPECT NSinker material model; the first `n_sinkers` are used
const sinker_centers = (
    (2.425782989e-1, 1.3469574514e-2, 3.8313885004e-1),
    (4.1465269048e-1, 6.7768972864e-2, 9.9312692973e-1),
    (4.8430804651e-1, 7.6533776604e-1, 3.1833815403e-2),
    (3.0935481671e-2, 9.3264044027e-1, 8.8787953411e-1),
    (5.9132973039e-1, 4.7877868473e-1, 8.333543366e-1),
    (1.8633519681e-1, 7.3565270739e-1, 1.1505317181e-1),
    (6.9865863058e-1, 3.5560411138e-1, 6.3830000658e-1),
    (9.0821050755e-1, 2.940004148e-1, 2.6497158886e-1),
    (3.7749399775e-1, 5.4162011554e-1, 9.281815034e-3),
    (8.5247022139e-1, 4.6701098395e-1, 5.3607231962e-2),
    (9.7674759057e-1, 1.9675474344e-1, 8.5697294067e-1),
    (1.4421375987e-1, 8.0066218823e-1, 7.2939761948e-1),
    (9.8579064709e-1, 1.8340570954e-1, 4.9976021075e-1),
    (4.6986202126e-1, 9.7099129947e-1, 4.5077026191e-1),
    (9.5791877292e-2, 9.7408164664e-1, 3.9023506101e-1),
    (6.8067035576e-1, 2.66693188e-2, 2.312410745e-1),
    (4.6873909443e-1, 9.7960100555e-2, 4.1541002524e-1),
    (7.962941871e-1, 3.1640260216e-1, 7.7853444953e-1),
    (8.2849331472e-1, 4.8714042059e-1, 3.6904878e-1),
    (6.0284549678e-1, 2.4264360789e-2, 8.1111178631e-1),
    (3.5579259291e-1, 8.0610905439e-1, 2.7487712366e-1),
    (8.5981739865e-1, 9.5101905612e-1, 7.7727618477e-1),
    (6.8083745971e-1, 8.3518540665e-1, 9.6112961413e-1),
    (7.0542474869e-1, 7.3751226102e-2, 5.368570944e-1),
    (9.5718558131e-1, 4.1806501915e-1, 4.1877679639e-1),
    (3.816170005e-1, 8.369274744e-1, 2.4006224854e-1),
    (7.2621119848e-1, 4.316128215e-1, 1.1669089744e-1),
    (2.2391322592e-1, 3.0958795748e-1, 2.4480139429e-1),
    (3.7703382754e-1, 8.0753940242e-1, 3.1473643301e-1),
    (7.7522956709e-1, 2.8333410774e-1, 9.9634871585e-1),
    (6.3286731189e-1, 6.0091089904e-1, 5.0948022423e-1),
    (8.3412860373e-1, 1.9944285005e-1, 3.5980841627e-2),
    (7.3000523063e-1, 1.9791117972e-1, 2.9319749786e-1),
    (7.7034656693e-1, 2.1475035521e-1, 3.092200073e-1),
    (6.0662675677e-2, 5.575901063e-1, 4.169165196e-1),
    (1.1594487686e-1, 6.8554530558e-1, 9.5995079957e-1),
    (2.7973348288e-2, 1.4806467395e-1, 5.229750306e-1),
    (6.4133927209e-1, 9.89146078e-1, 5.7813295237e-1),
    (6.8053043246e-1, 6.7497840462e-1, 3.6204645148e-1),
    (9.1470996426e-1, 5.3036934674e-1, 9.1761070439e-1),
    (2.8310876353e-1, 2.0898862472e-1, 4.7181570645e-1),
    (8.0657831198e-1, 1.6168943288e-1, 5.1429839456e-1),
    (8.1311740159e-1, 6.4168478858e-2, 4.7962416312e-1),
    (4.3309508843e-2, 9.0291512474e-1, 2.9450144167e-1),
    (6.8573011443e-1, 6.6033273035e-2, 8.2121989495e-1),
    (2.4277445452e-1, 3.1025718772e-1, 4.9255406554e-1),
    (3.5617944848e-1, 3.0799053857e-1, 3.9698166931e-1),
    (7.0916077621e-2, 8.8651657239e-1, 6.8403214295e-1),
    (5.2822650202e-1, 9.0281945043e-1, 6.8650344e-1),
    (6.331600764e-2, 1.521404037e-1, 2.3765034985e-2),
    (4.1894298765e-1, 1.7479340461e-1, 7.5275125343e-1),
    (4.9031640053e-1, 7.4774375406e-1, 3.2927456281e-1),
    (1.1757708859e-1, 1.1812786251e-1, 3.7498524244e-1),
    (3.7696964032e-1, 7.2874483733e-1, 1.448099083e-2),
    (3.8201288152e-1, 4.9049964756e-1, 8.2757658503e-1),
    (7.9664661586e-2, 9.2396727806e-1, 1.1804237828e-1),
    (9.3825167927e-1, 1.9597347043e-1, 7.2611756191e-1),
    (8.578630117e-1, 1.0363770514e-1, 8.3891028205e-1),
    (5.6511039453e-1, 8.1040084307e-1, 4.0696941614e-1),
    (9.349771449e-1, 1.6087440083e-1, 8.1605472361e-1),
    (4.3173963829e-1, 2.4810082244e-1, 8.3052277138e-1),
    (5.9621858625e-1, 6.457790307e-1, 6.0816894547e-1),
    (4.9546643556e-1, 3.0438243752e-1, 7.5562733447e-1),
    (8.2861043319e-1, 4.5555055302e-1, 4.3814466774e-1),
    (8.9743076959e-1, 1.1894442752e-1, 9.8993320995e-2),
    (6.9884936497e-1, 5.6127713367e-1, 3.8478565932e-1),
    (9.2576270966e-2, 9.2938612771e-1, 1.9264837596e-1),
    (8.4125479722e-1, 9.6937695284e-1, 3.1844636161e-1),
    (1.27999547e-1, 2.8838638276e-1, 9.0993508972e-1),
    (2.7905288352e-1, 4.1813262758e-2, 7.5550716964e-1),
    (8.0900019305e-1, 8.6624463269e-1, 9.7354159503e-1),
    (3.1358765965e-1, 4.6779574243e-1, 2.4304298462e-1),
    (8.2344259034e-1, 5.9961585635e-1, 7.4369772512e-1),
    (3.2766604253e-1, 8.317672046e-2, 9.5114077951e-1),
    (8.2308128282e-1, 5.2712029523e-1, 3.1080186614e-1),
)

# 0 inside a sinker, 1 far from all sinkers
function sinker_indicator(x, y, z, centers; δ = 200.0, ω = 0.1)
    χ = 1.0
    for (cx, cy, cz) in centers
        d = sqrt((x - cx)^2 + (y - cy)^2 + (z - cz)^2)
        χ *= 1 - exp(-δ * max(0.0, d - ω / 2)^2)
    end
    return χ
end

@parallel_indices (i, j, k) function nsinker_fields!(η, ρgz, x, y, z, centers, R)
    χ = sinker_indicator(x[i], y[j], z[k], centers)
    sR = sqrt(R)
    η[i, j, k] = (sR - 1 / sR) * (1 - χ) + 1 / sR
    ρgz[i, j, k] = 10 * (1 - χ)
    return nothing
end

@parallel_indices (I...) function single_phase!(ratios)
    @index ratios[1, I...] = 1.0
    return nothing
end

"""
    nsinker_DYREL(; nx = 32, R = 1.0e4, n_sinkers = 8, kwargs...)

Solve the NSinker model on `nx³` cells with viscosity contrast `R`. Returns the DYREL
iteration count, the final residual, the convergence flag and the solve wall time.
Unless `check_convergence = false`, a solve that does not reach the tolerance `ϵ` within
`max_iter` DYREL iterations throws an error.
"""
function nsinker_DYREL(;
        nx = 32, R = 1.0e4, n_sinkers = 8, ϵ = 1.0e-6, no_slip = true,
        global_penalty = true, anderson_PH = 0, max_iter = 4.0e3 * nx,
        check_convergence = true, verbose = true, init_MPI = true, finalize_MPI = false,
        figdir = nothing,
    )
    ni = nx, nx, nx
    igg = IGG(init_global_grid(nx, nx, nx; init_MPI = init_MPI, select_device = false)...)
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    (; xci) = grid
    dt = Inf
    centers = sinker_centers[1:n_sinkers]

    # viscosity and buoyancy are prescribed below; the single phase only sets incompressibility
    rheology = (
        SetMaterialParams(;
            Phase = 1,
            Density = ConstantDensity(; ρ = 0.0),
            Gravity = ConstantGravity(; g = 0.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0),)),
        ),
    )
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    for ratios in (phase_ratios.center, phase_ratios.vertex, phase_ratios.yz, phase_ratios.xz, phase_ratios.xy)
        @parallel (@idx size(ratios)) single_phase!(ratios)
    end

    stokes = StokesArrays(backend, ni)
    ρg = @zeros(ni...), @zeros(ni...), @zeros(ni...)
    @parallel (@idx ni) nsinker_fields!(stokes.viscosity.η, ρg[3], xci..., centers, R)
    args = (; T = @zeros(ni .+ 1...), P = stokes.P, dt)

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = !no_slip, right = !no_slip, top = !no_slip, bot = !no_slip, front = !no_slip, back = !no_slip),
        no_slip = (left = no_slip, right = no_slip, top = no_slip, bot = no_slip, front = no_slip, back = no_slip),
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    dyrel = DYREL(backend, stokes, rheology, phase_ratios, grid.di, dt; ϵ, global_penalty)
    wtime = @elapsed iters = solve_DYREL!(
        stokes, ρg, dyrel, flow_bcs, phase_ratios, rheology, args, grid, dt, igg;
        kwargs = (;
            verbose_PH = false, verbose_DR = false, anderson_PH,
            iterMax_DR = max_iter, total_iterMax = max_iter,
            linear_viscosity = true, update_material = false,
        ),
    )
    (; iter, err, converged) = iters
    if verbose
        @printf(
            "nx = %d, R = %.0e, %d sinkers, %s, %s penalty, anderson_PH = %d: %s after %d iterations, err = %.2e, %.1f s\n",
            nx, R, n_sinkers, no_slip ? "no slip" : "free slip", global_penalty ? "global" : "local", anderson_PH,
            converged ? "converged" : "NOT converged", iter, err, wtime
        )
        flush(stdout)
    end
    check_convergence && !converged &&
        error("DYREL did not reach ϵ = $ϵ in $iter iterations (err = $err)")

    !isnothing(figdir) && plot_nsinker(figdir, stokes, grid, R)

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return (; iter, err, converged, wtime, stokes, grid)
end

# log10 η and the velocity on the plane y = 0.48, which cuts the fifth sinker
function plot_nsinker(figdir, stokes, grid, R)
    take(figdir)
    xc, yc, zc = grid.xci
    j = argmin(abs.(Array(yc) .- 0.48))
    η = Array(stokes.viscosity.η)[:, j, :]
    Vx = Array(stokes.V.Vx)[:, j + 1, 2:(end - 1)]
    Vz = Array(stokes.V.Vz)[2:(end - 1), j + 1, :]
    Vxc = (Vx[1:(end - 1), :] .+ Vx[2:end, :]) ./ 2
    Vzc = (Vz[:, 1:(end - 1)] .+ Vz[:, 2:end]) ./ 2
    fig = Figure(size = (1100, 500))
    ax1 = Axis(fig[1, 1]; aspect = 1, xlabel = "x", ylabel = "z", title = @sprintf("log₁₀ η, y = %.2f", yc[j]))
    h1 = heatmap!(ax1, xc, zc, log10.(η); colormap = :batlow)
    Colorbar(fig[1, 2], h1)
    ax2 = Axis(fig[1, 3]; aspect = 1, xlabel = "x", ylabel = "z", title = @sprintf("Vz, y = %.2f", yc[j]))
    h2 = heatmap!(ax2, xc, zc, Vzc; colormap = :vik, colorrange = (-1, 1) .* maximum(abs, Vzc))
    s = max(1, length(xc) ÷ 16)
    xs, zs = xc[1:s:end], zc[1:s:end]
    Vxs, Vzs = Vxc[1:s:end, 1:s:end], Vzc[1:s:end, 1:s:end]
    scale = 0.8 * s * (xc[2] - xc[1]) / maximum(hypot.(Vxs, Vzs))
    arrows2d!(ax2, vec([x for x in xs, z in zs]), vec([z for x in xs, z in zs]), vec(Vxs) .* scale, vec(Vzs) .* scale; color = :black)
    Colorbar(fig[1, 4], h2)
    save(joinpath(figdir, @sprintf("NSinker_DYREL_R%.0e.png", R)), fig)
    return nothing
end

const penalty_variants = (
    (; label = "global penalty", global_penalty = true, anderson_PH = 0),
    (; label = "global penalty, anderson_PH = 3", global_penalty = true, anderson_PH = 3),
    (; label = "local penalty", global_penalty = false, anderson_PH = 0),
    (; label = "local penalty, anderson_PH = 3", global_penalty = false, anderson_PH = 3),
)

"""
    nsinker_study(; Rs, nxs, sinkers, variants = penalty_variants, figdir = "NSinker_DYREL")

Solve NSinker at `nx = 32` for each contrast in `Rs` and each penalty variant in
`variants`, then, at `R = 1e4` and with the first and last variant, for each resolution in
`nxs`, each number of sinkers in `sinkers`, and with free-slip walls. Prints one line per
solve and plots the iteration counts against `R`.
"""
function nsinker_study(;
        Rs = (1.0e2, 1.0e4, 1.0e6, 1.0e8), nxs = (16, 24, 48), sinkers = (4, 16, 32),
        variants = penalty_variants, figdir = "NSinker_DYREL",
    )
    take(figdir)
    run(; kw...) = nsinker_DYREL(; check_convergence = false, init_MPI = !JustRelax.MPI.Initialized(), kw...)
    run(; nx = 8, verbose = false) # compile before timing
    results = map(variants) do v
        map(R -> run(; R, v.global_penalty, v.anderson_PH), Rs)
    end
    plot_iterations(figdir, Rs, variants, results)
    for v in (first(variants), last(variants))
        foreach(nx -> run(; nx, v.global_penalty, v.anderson_PH), nxs)
        foreach(n_sinkers -> run(; n_sinkers, v.global_penalty, v.anderson_PH), sinkers)
        run(; no_slip = false, v.global_penalty, v.anderson_PH)
    end
    return results
end

# iterations against contrast; a cross marks a solve that stopped at the iteration cap
function plot_iterations(figdir, Rs, variants, results)
    fig = Figure(size = (700, 500))
    ax = Axis(
        fig[1, 1]; xscale = log10, yscale = log10, xlabel = "viscosity contrast R", ylabel = "DYREL iterations",
        yticks = [2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000], ytickformat = "{:d}",
    )
    for (c, (v, r)) in enumerate(zip(variants, results))
        its = [ri.iter for ri in r]
        conv = [ri.converged for ri in r]
        lines!(ax, collect(Rs), its; color = Cycled(c), label = v.label)
        scatter!(ax, collect(Rs)[conv], its[conv]; color = Cycled(c))
        scatter!(ax, collect(Rs)[.!conv], its[.!conv]; color = Cycled(c), marker = :xcross, markersize = 15)
    end
    axislegend(ax; position = :lt)
    save(joinpath(figdir, "NSinker_DYREL_iterations.png"), fig)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    nsinker_DYREL(; figdir = "NSinker_DYREL")
end
