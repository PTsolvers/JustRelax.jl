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

@static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    @init_parallel_stencil(AMDGPU, Float64, 3)
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    @init_parallel_stencil(CUDA, Float64, 3)
else
    @init_parallel_stencil(Threads, Float64, 3)
end

const backend = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPUBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDABackend
else
    CPUBackend
end

using JustPIC
const backend_JP = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    AMDGPU.ROCBackend
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    CUDA.CUDABackend
else
    JustPIC.CPU
end

const JR3K = @static if ENV["JULIA_JUSTRELAX_BACKEND"] === "AMDGPU"
    Base.get_extension(JustRelax, :JustRelaxAMDGPUExt).JustRelax3D
elseif ENV["JULIA_JUSTRELAX_BACKEND"] === "CUDA"
    Base.get_extension(JustRelax, :JustRelaxCUDAExt).JustRelax3D
else
    JustRelax.JustRelax3D
end

# HELPER FUNCTIONS ---------------------------------------------------------------
@parallel_indices (i, j, k) function init_T!(T, z)
    T[i, j, k + 1] = z[k] * (1900.0 - 1600.0) / minimum(z) + 1600.0
    return nothing
end

function elliptical_perturbation!(T, δT, xc, yc, zc, r, xci)

    @parallel_indices (i, j, k) function _elliptical_perturbation!(T, x, y, z)
        if (((x[i] - xc))^2 + ((y[j] - yc))^2 + ((z[k] - zc))^2) ≤ r^2
            T[(i, j, k) .+ 1...] += δT
        end
        return nothing
    end
    ni = size(T) .- 2
    return @parallel (@idx ni) _elliptical_perturbation!(T, xci...)
end

function diffusion_3D(;
        nx = 32,
        ny = 32,
        nz = 32,
        lx = 100.0e3,
        ly = 100.0e3,
        lz = 100.0e3,
        ρ0 = 3.3e3,
        Cp0 = 1.2e3,
        K0 = 3.0,
        init_MPI = JustRelax.MPI.Initialized() ? false : true,
        finalize_MPI = true,
    )

    kyr = 1.0e3 * 3600 * 24 * 365.25
    Myr = 1.0e6 * 3600 * 24 * 365.25
    ttot = 1 * Myr # total simulation time
    dt = 50 * kyr # physical time step

    # Physical domain
    ni = (nx, ny, nz)
    li = (lx, ly, lz)  # domain length in x- and y-
    di = @. li / ni # grid step in x- and -y
    origin = 0, 0, -lz # nodes at the center and vertices of the cells
    igg = IGG(init_global_grid(nx, ny, nz; init_MPI = init_MPI)...) # init MPI
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid # nodes at the center and vertices of the cells

    # Define the thermal parameters with GeoParams
    rheology = SetMaterialParams(;
        Phase = 1,
        Density = PT_Density(; ρ0 = 3.1e3, β = 0.0, T0 = 0.0, α = 1.5e-5),
        HeatCapacity = ConstantHeatCapacity(; Cp = Cp0),
        Conductivity = ConstantConductivity(; k = K0),
    )

    # fields needed to compute density on the fly
    P = @zeros(ni...)

    ## Allocate arrays needed for every Thermal Diffusion
    # general thermal arrays
    thermal = ThermalArrays(backend, ni)
    thermal.H .= 1.0e-6
    # physical parameters
    ρ = @fill(ρ0, ni...)
    Cp = @fill(Cp0, ni...)
    K = @fill(K0, ni...)
    ρCp = @. Cp * ρ

    # Boundary conditions
    Ttop = 300.0
    Tbot = 3500.0
    pt_thermal = PTThermalCoeffs(backend, K, ρCp, dt, di, li; CFL = 0.95 / √3.1)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false, front = true, back = true),
        constant_value = (left = true, right = true, top = Ttop, bot = Tbot, front = true, back = true),
    )

    @parallel (1:(nx + 2), 1:(ny + 2), 1:nz) init_T!(thermal.T, xci[3])

    # Add thermal perturbation
    δT = 100.0e0 # thermal perturbation
    r = 10.0e3 # thermal perturbation radius
    center_perturbation = lx / 2, ly / 2, -lz / 2
    elliptical_perturbation!(thermal.T, δT, center_perturbation..., r, xci)

    t = 0.0
    it = 0

    # Physical time loop
    while it < 10
        args = (; P = P, T = thermal.T)
        heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            rheology,
            args,
            dt,
            grid;
            kwargs = (;
                igg,
                verbose = false,
            ),
        )

        t += dt
        it += 1
    end

    finalize_global_grid(; finalize_MPI = finalize_MPI)

    return thermal
end

@testset "Prescribed flux enters the residual in 3D" begin
    ni = (3, 3, 3)
    grid = Geometry(ni, (1.0, 1.0, 1.0))
    thermal = ThermalArrays(backend, ni)
    thermal.qTx2 .= NaN
    thermal.qTy2 .= NaN
    thermal.qTz2 .= NaN
    K, θ, ρCp = @ones(ni...), @zeros(ni...), @ones(ni...)
    flux = (left = 1.0, right = -2.0, front = 3.0, back = -4.0, bot = 5.0, top = -6.0)
    @parallel (@idx (ni .+ 1)) JR3K.compute_flux!(
        thermal.qTx, thermal.qTy, thermal.qTz,
        thermal.qTx2, thermal.qTy2, thermal.qTz2,
        thermal.T, K, θ, grid._di, flux, (left = false, right = false, front = false, back = false, top = false, bot = false),
    )
    qx, qy, qz = Array(thermal.qTx2), Array(thermal.qTy2), Array(thermal.qTz2)
    @test all(==(flux.left), qx[1, :, :]) && all(==(flux.right), qx[end, :, :])
    @test all(==(flux.front), qy[:, 1, :]) && all(==(flux.back), qy[:, end, :])
    @test all(==(flux.bot), qz[:, :, 1]) && all(==(flux.top), qz[:, :, end])
    dirichlet = (; mask = nothing)
    @parallel (@idx ni) JR3K.check_res!(
        thermal.ResT, thermal.T, thermal.Told,
        thermal.qTx2, thermal.qTy2, thermal.qTz2,
        thermal.H, thermal.shear_heating, ρCp, dirichlet, 1.0, grid._di.vertex,
    )
    @test Array(thermal.ResT)[1, 1, 1] ≈ flux.left * ni[1] + flux.front * ni[2] + flux.bot * ni[3]
end

@testset "Periodic seam flux on a stretched grid in 3D" begin
    ni = (5, 3, 4)
    # boundary cells of unequal width on every axis; seam distances 0.3, 0.3 and 0.25
    xv = [0.0, 0.1, 0.3, 0.6, 1.0, 1.5]
    yv = [0.0, 0.2, 0.5, 0.9]
    zv = [0.0, 0.4, 0.5, 0.6, 0.7]
    grid = Geometry(typeof(@zeros(1)), xv, yv, zv; distributed = false)
    thermal = ThermalArrays(backend, ni)
    T = zeros((ni .+ 2)...)
    T[2:(end - 1), 2:(end - 1), 2:(end - 1)] .= [Float64(i^2 + 3j - 2k^2) for i in 1:ni[1], j in 1:ni[2], k in 1:ni[3]]
    thermal.T .= PTArray(backend)(T)
    periodic = (left = true, right = true, front = true, back = true, top = true, bot = true)
    n = maximum(size(thermal.T))
    @parallel (@idx (n, n)) JR3K.periodic_boundary!(thermal.T, periodic)
    K = [1.0 + i + 2j + 3k for i in 1:ni[1], j in 1:ni[2], k in 1:ni[3]]
    @parallel (@idx (ni .+ 1)) JR3K.compute_flux!(
        thermal.qTx, thermal.qTy, thermal.qTz, thermal.qTx2, thermal.qTy2, thermal.qTz2,
        thermal.T, PTArray(backend)(K), @zeros(ni...), grid._di,
        (left = false, right = false, front = false, back = false, top = false, bot = false), periodic,
    )
    T = Array(thermal.T)[2:(end - 1), 2:(end - 1), 2:(end - 1)]
    # Both copies of each seam face carry the flux between the two boundary cells.
    qx = -(K[1, :, :] + K[end, :, :]) / 2 .* (T[1, :, :] - T[end, :, :]) / 0.3
    qy = -(K[:, 1, :] + K[:, end, :]) / 2 .* (T[:, 1, :] - T[:, end, :]) / 0.3
    qz = -(K[:, :, 1] + K[:, :, end]) / 2 .* (T[:, :, 1] - T[:, :, end]) / 0.25
    for (q, seam, d) in ((thermal.qTx2, qx, 1), (thermal.qTy2, qy, 2), (thermal.qTz2, qz, 3))
        q = Array(q)
        @test selectdim(q, d, 1) ≈ seam
        @test selectdim(q, d, size(q, d)) ≈ seam
    end
end

@testset "heatdiffusion_PT! runs on a non-uniform grid" begin
    # src/thermal_diffusion/DiffusionPT_solver.jl: update_T!/check_res! must divide the
    # flux divergence by the thermal cell width, `grid._di.vertex` (one entry per cell).
    # `grid._di.center` is one entry shorter (the gaps between interior cell centers)
    # and throws a BoundsError as soon as the grid spacing is a genuine vector instead
    # of a repeated scalar.
    xv = [0.0, 0.2, 0.5, 0.6, 1.0, 1.3] .* 1.0e3
    yv = [0.0, 0.1, 0.35, 0.45, 0.7] .* 1.0e3
    zv = [0.0, 0.3, 0.4, 0.8] .* 1.0e3
    nx, ny, nz = length(xv) - 1, length(yv) - 1, length(zv) - 1
    ni = (nx, ny, nz)
    li = (xv[end] - xv[1], yv[end] - yv[1], zv[end] - zv[1])
    di = (minimum(diff(xv)), minimum(diff(yv)), minimum(diff(zv)))
    init_mpi = JustRelax.MPI.Initialized() ? false : true
    igg = IGG(init_global_grid(nx, ny, nz; init_MPI = init_mpi)...)
    grid = Geometry(PTArray(backend), xv, yv, zv)

    thermal = ThermalArrays(backend, ni)
    thermal.T .= 1000.0
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = true, bot = true, front = true, back = true),
    )
    K = @fill(3.0, ni...)
    ρCp = @fill(3.1e3 * 1.2e3, ni...)
    dt = 1.0e3
    pt_thermal = PTThermalCoeffs(backend, K, ρCp, dt, di, li; CFL = 0.95 / √3.1)

    try
        @suppress begin
            result = heatdiffusion_PT!(
                thermal,
                pt_thermal,
                thermal_bc,
                K,
                ρCp,
                dt,
                grid;
                kwargs = (; igg = igg, nout = 1, iterMax = 20, verbose = false),
            )
            @test !isempty(result.iter_count)
        end
    finally
        finalize_global_grid(; finalize_MPI = false)
    end
end

const flux_faces = (:left, :right, :front, :back, :bot, :top)

# Boundary conditions with the given fluxes, and zero gradient on the other faces.
function flux_bcs(flux)
    no_flux = NamedTuple{flux_faces}(map(f -> !haskey(flux, f), flux_faces))
    return TemperatureBoundaryConditions(; no_flux, constant_flux = flux)
end

# One time step of a nondimensional box with ρ = Cp = k = 1, whose energy gain is the integral
# of ΔT. `prior_bc` selects boundary conditions of a preceding solve on the same thermal arrays.
function solve_flux_box(path, flux; prior_bc = nothing, ni = (6, 7, 8), li = (1.0, 1.2, 1.4), dt = 1.0e-2, ϵ = 1.0e-9)
    igg = IGG(init_global_grid(ni...; init_MPI = !JustRelax.MPI.Initialized(), quiet = true)...)
    di = li ./ ni
    grid = Geometry(ni, li)
    thermal = ThermalArrays(backend, ni)
    thermal.T .= 1.0
    CFL = 0.95 / √3.1

    K, ρCp = @ones(ni...), @ones(ni...)
    args = (; P = @zeros(ni...), T = thermal.T)
    rheology = SetMaterialParams(;
        Phase = 1,
        Density = ConstantDensity(; ρ = 1.0),
        HeatCapacity = ConstantHeatCapacity(; Cp = 1.0),
        Conductivity = ConstantConductivity(; k = 1.0),
    )
    phase = nothing
    properties, pt = if path === :precomputed
        (K, ρCp), PTThermalCoeffs(backend, K, ρCp, dt, di, li; ϵ, CFL)
    elseif path === :single_material
        (rheology, args), PTThermalCoeffs(backend, rheology, args, dt, ni, di, li; ϵ, CFL)
    else
        phase_ratios = phase = PhaseRatios(backend_JP, 1, ni)
        for r in (phase_ratios.center, phase_ratios.Vx, phase_ratios.Vy, phase_ratios.Vz)
            fill!(r.data, 1.0)
        end
        ((rheology,), args), PTThermalCoeffs(backend, (rheology,), phase, args, dt, ni, di, li; ϵ, CFL)
    end
    solver_kwargs = (; igg, iterMax = 5.0e3, nout = 10, verbose = false)
    solver_kwargs = path === :precomputed ? solver_kwargs : (; solver_kwargs..., phase)
    step!(bc) = heatdiffusion_PT!(thermal, pt, bc, properties..., dt, grid; kwargs = solver_kwargs)

    isnothing(prior_bc) || step!(prior_bc)
    T0 = Array(thermal.T)[2:(end - 1), 2:(end - 1), 2:(end - 1)]
    out = step!(flux_bcs(flux))
    gain = sum(Array(thermal.T)[2:(end - 1), 2:(end - 1), 2:(end - 1)] .- T0) * prod(di)
    finalize_global_grid(; finalize_MPI = false)

    # outward normal fluxes leave through the faces on the positive side of each axis
    inflow_area = (
        left = li[2] * li[3], right = -li[2] * li[3],
        front = li[1] * li[3], back = -li[1] * li[3],
        bot = li[1] * li[2], top = -li[1] * li[2],
    )
    inflow = dt * sum(flux[f] * inflow_area[f] for f in keys(flux))
    return (; converged = out.norm_ResT[end] ≤ ϵ, gain, inflow)
end

@testset "heatdiffusion_PT! converges with a prescribed boundary flux" begin
    @suppress for path in (:precomputed, :single_material, :phase_ratios)
        fluxes = (
            map(f -> NamedTuple{(f,)}((0.1,)), flux_faces)...,
            (left = 0.3, right = -0.2, front = 0.1, back = 0.35, bot = 0.15, top = 0.25),
        )
        @testset "$path, $flux" for flux in fluxes
            (; converged, gain, inflow) = solve_flux_box(path, flux)
            @test converged
            @test gain ≈ inflow rtol = 1.0e-6
        end

        # the prior solve leaves a nonzero undamped flux on the face
        prior_bc = TemperatureBoundaryConditions(;
            no_flux = merge(NamedTuple{flux_faces}(map(_ -> true, flux_faces)), (; left = false)),
            constant_value = (; left = 2.0),
        )
        @testset "$path, arrays reused with left = $left" for left in (0.0, 0.1)
            (; converged, gain, inflow) = solve_flux_box(path, (; left); prior_bc)
            @test converged
            @test gain ≈ inflow rtol = 1.0e-6 atol = 1.0e-9
        end
    end
end

# @testset "Diffusion_3D" begin
#     @suppress begin
#         nx = 32
#         ny = 32
#         nz = 32
#         thermal = diffusion_3D(; nx = nx, ny = ny, nz = nz)
#         if backend == CPUBackend
#             @test thermal.T[Int(ceil(nx / 2)), Int(ceil(ny / 2)), Int(ceil(nz / 2))] ≈ 1813.2470160788096 rtol = 1.0e-3
#             @test (@view thermal.T[2:(end - 1), 2:(end - 1), 2:(end - 1)])[Int(ceil(nx / 2)), Int(ceil(ny / 2)), Int(ceil(nz / 2))] ≈ 1831.2568044653274 rtol = 1.0e-3
#         else
#             @test true == true
#         end
#     end
# end
