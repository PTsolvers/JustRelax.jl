const isCUDA = false
# const isCUDA = true

@static if isCUDA
    using CUDA
end

using JustRelax, JustRelax.JustRelax2D, JustRelax.DataIO
using Pkg; Pkg.activate("miniapps")

const backend = @static if isCUDA
    JustRelax.CUDABackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
else
    JustRelax.CPUBackend # Options: CPUBackend, CUDABackend, AMDGPUBackend
end

using ParallelStencil, ParallelStencil.FiniteDifferences2D

@static if isCUDA
    @init_parallel_stencil(CUDA, Float64, 2)
else
    @init_parallel_stencil(Threads, Float64, 2)
end

using JustPIC
const backend_JP = @static if isCUDA
    CUDA.CUDABackend # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
else
    JustPIC.CPU # Options: JustPIC.CPU, CUDA.CUDABackend, AMDGPU.ROCBackend
end

# Load script dependencies
using Printf, Statistics, LinearAlgebra, GeoParams, GLMakie

# -----------------------------------------------------------------------------------------
## SET OF HELPER FUNCTIONS PARTICULAR FOR THIS SCRIPT --------------------------------
function copyinn_x!(A, B)
    @parallel function f_x(A, B)
        @all(A) = @inn_x(B)
        return nothing
    end

    return @parallel f_x(A, B)
end

function init_phases!(phases, particles, xc_anomaly, yc_anomaly, r_anomaly, sticky_air, top, bottom)
    ni = size(phases)

    @parallel_indices (i, j) function init_phases!(
            phases, px, py, index, xc_anomaly, yc_anomaly, r_anomaly, sticky_air, top, bottom
        )
        @inbounds for ip in cellaxes(phases)
            # quick escape
            @index(index[ip, i, j]) == 0 && continue

            x = @index px[ip, i, j]
            y = -(@index py[ip, i, j]) #- sticky_air
            if top ≤ y ≤ bottom
                @index phases[ip, i, j] = 1.0 # crust
            end

            # thermal anomaly - circular
            if ((x - xc_anomaly)^2 + (y + yc_anomaly)^2 ≤ r_anomaly^2)
                @index phases[ip, i, j] = 2.0
            end

            if y < top
                @index phases[ip, i, j] = 3.0
            end
        end
        return nothing
    end

    return @parallel (@idx ni) init_phases!(
        phases,
        particles.coords...,
        particles.index,
        xc_anomaly,
        yc_anomaly,
        r_anomaly,
        sticky_air,
        top,
        bottom,
    )
end

function heat_chamber_particles!(pT, phases, particles, T_chamber)
    ni = size(phases)

    @parallel_indices (i, j) function _heat_chamber_particles!(
            pT, phases, index, T_chamber
        )
        @inbounds for ip in cellaxes(phases)
            # quick escape
            @index(index[ip, i, j]) == 0 && continue

            # thermal anomaly
            if @index(phases[ip, i, j]) == 2.0
                @index pT[ip, i, j] = T_chamber
            end
        end
        return nothing
    end

    @parallel (@idx ni) _heat_chamber_particles!(pT, phases, particles.index, T_chamber)

    return nothing
end

# Initial thermal profile
@parallel_indices (i, j) function init_T!(T, y, sticky_air, top, bottom, dTdz, offset)
    depth = y[j]

    if depth ≥ 0.0e0
        T[i + 1, j + 1] = offset

    else # if top ≤ (depth) < bottom
        dTdZ = dTdz
        offset = offset
        T[i + 1, j + 1] = abs(depth) * dTdZ + offset

    end

    return nothing
end

function circular_perturbation!(T, δT, xc_anomaly, yc_anomaly, r_anomaly, xvi, sticky_air)
    @parallel_indices (i, j) function _circular_perturbation!(
            T, δT, xc_anomaly, yc_anomaly, r_anomaly, x, y, sticky_air
        )
        depth = -y[j] #- sticky_air
        if ((x[i] - xc_anomaly)^2 + (depth[j] + yc_anomaly)^2 ≤ r_anomaly^2)
            T[i + 1, j + 1] = δT
        end
        return nothing
    end

    ni = size(T) .- 2

    return @parallel (@idx ni) _circular_perturbation!(
        T, δT, xc_anomaly, yc_anomaly, r_anomaly, xvi..., sticky_air
    )
end


function linear_creep_models()
    creep_rock = LinearViscous(; η = 1.0e23 * Pa * s)
    creep_magma = LinearViscous(; η = 1.0e18 * Pa * s)
    creep_air = LinearViscous(; η = 1.0e18 * Pa * s)
    return creep_rock, creep_magma, creep_air
end

function nonlinear_creep_models()
    creep_rock = DislocationCreep(; A = 1.67e-24Pa^(-(35 // 10)) / s, n = 3.5, E = 1.87e5J / mol, V = 0 * 6.0e-6m^3 / mol, r = 0.0, R = 8.3145J / mol / K)
    creep_magma = DislocationCreep(; A = 1.67e-24Pa^(-(35 // 10)) / s, n = 3.5, E = 1.87e5J / mol, V = 0 * 6.0e-6m^3 / mol, r = 0.0, R = 8.3145J / mol / K)
    creep_air = LinearViscous(; η = 1.0e18 * Pa * s)
    return creep_rock, creep_magma, creep_air
end

function init_rheology(creep_rock, creep_magma, creep_air, CharDim; is_compressible = false, steady_state = true)
    # plasticity setup
    do_DP = true          # do_DP=false: Von Mises, do_DP=true: Drucker-Prager (friction angle)
    η_reg = 1.0e20Pa * s  # regularisation "viscosity" for Drucker-Prager
    Coh = 10.0MPa         # yield stress. If do_DP=true, τ_y stand for the cohesion: c*cos(ϕ)
    ϕ = 30.0 * do_DP      # friction angle
    G0 = 6.0e11Pa         # elastic shear modulus
    G_magma = 6.0e11Pa    # elastic shear modulus perturbation

    soft_C = NonLinearSoftening(; ξ₀ = Coh, Δ = Coh / 2) # softening law

    pl = DruckerPrager_regularised(; C = Coh, ϕ = ϕ, η_vp = η_reg, Ψ = 0.0, softening_C = soft_C)  # plasticity

    if is_compressible == true
        el = SetConstantElasticity(; G = G0, ν = 0.25)           # elastic spring
        el_magma = SetConstantElasticity(; G = G_magma, ν = 0.25) # elastic spring
        β_rock = 6.0e-11
        β_magma = 6.0e-11
    else
        el = SetConstantElasticity(; G = G0, ν = 0.5)            # elastic spring
        el_magma = SetConstantElasticity(; G = G_magma, ν = 0.5) # elastic spring
        β_rock = inv(get_Kb(el))
        β_magma = inv(get_Kb(el_magma))
    end
    g = 9.81m / s^2
    return rheology = (
        #Name="UpperCrust"
        SetMaterialParams(;
            Phase = 1,
            Density = PT_Density(; ρ0 = 2650kg / m^3, α = 3.0e-5 / K, T0 = 0.0C, β = β_rock / Pa),
            HeatCapacity = ConstantHeatCapacity(; Cp = 1050J / kg / K),
            Conductivity = ConstantConductivity(; k = 3.0Watt / K / m),
            # LatentHeat = ConstantLatentHeat(; Q_L = 350.0e3J / kg),
            RadioactiveHeat = ConstantRadioactiveHeat(; H_r = 1.0e-6Watt / m^3),
            ShearHeat = ConstantShearheating(1.0NoUnits),
            CompositeRheology = CompositeRheology((creep_rock, el, pl)),
            Melting = MeltingParam_Caricchi(),
            Gravity = ConstantGravity(; g = g),
            Elasticity = el,
            CharDim = CharDim,
        ),

        #Name="Magma"
        SetMaterialParams(;
            Phase = 2,
            Density = PT_Density(; ρ0 = 2650kg / m^3, T0 = 0.0C, β = β_magma / Pa),
            HeatCapacity = ConstantHeatCapacity(; Cp = 1050J / kg / K),
            Conductivity = ConstantConductivity(; k = 1.5Watt / K / m),
            # LatentHeat = ConstantLatentHeat(; Q_L = 350.0e3J / kg),
            RadioactiveHeat = ConstantRadioactiveHeat(; H_r = 1.0e-6Watt / m^3),
            ShearHeat = ConstantShearheating(0.0NoUnits),
            CompositeRheology = CompositeRheology((creep_magma, el_magma)),
            Melting = MeltingParam_Caricchi(),
            Gravity = ConstantGravity(; g = g),
            Elasticity = el_magma,
            CharDim = CharDim,
        ),

        #Name="Sticky Air"
        SetMaterialParams(;
            Phase = 3,
            Density = ConstantDensity(ρ = 1kg / m^3),
            HeatCapacity = ConstantHeatCapacity(; Cp = 1000J / kg / K),
            Conductivity = ConstantConductivity(; k = 15Watt / K / m),
            LatentHeat = ConstantLatentHeat(; Q_L = 0.0J / kg),
            ShearHeat = ConstantShearheating(0.0NoUnits),
            CompositeRheology = CompositeRheology((creep_air,)),
            Gravity = ConstantGravity(; g = g),
            CharDim = CharDim,
        ),
    )

end

# function main2D(igg; figdir = figdir, nx = nx, ny = ny, do_vtk = false)
function main2D(igg; εbg_0 = 0.0e0, linear_rheology = true, figdir = figdir, nx = nx, ny = ny, do_vtk = false)
    # Characteristic lengths
    CharDim = GEO_units(; length = 14km, viscosity = 1.0e21Pa * s, temperature = 450C)

    #-------JustRelax parameters-------------------------------------------------------------
    # Domain setup for JustRelax
    sticky_air = nondimensionalize(1.5km, CharDim)       # thickness of the sticky air layer
    L = nondimensionalize(12.5km, CharDim) + sticky_air
    lx = L                                                        # domain length in x-direction
    ly = L                                                        # domain length in y-direction
    li = lx, ly                                                   # domain length in x- and y-direction
    ni = nx, ny                                                   # number of grid points in x- and y-direction
    di = @. li / ni                                               # grid step in x- and y-direction
    origin = 0.0e0, -ly + sticky_air  # origin coordinates of the domain
    grid = Geometry(ni, li; origin = origin)
    (; xci, xvi) = grid                                           # nodes at the center and vertices of the cells
    εbg = nondimensionalize(εbg_0 / s, CharDim)                     # background strain rate
    #---------------------------------------------------------------------------------------

    # Physical Parameters
    # rheology = init_rheology(CharDim; is_compressible = true, steady_state = false)
    # creep_rock, creep_magma, creep_air = linear_creep_models()
    creep_rock, creep_magma, creep_air = nonlinear_creep_models()
    rheology = init_rheology(creep_rock, creep_magma, creep_air, CharDim; is_compressible = true)
    rheology_inc = init_rheology(creep_rock, creep_magma, creep_air, CharDim; is_compressible = false)
    viscosity_cutoff = nondimensionalize((1.0e16Pa * s, 1.0e24Pa * s), CharDim)
    dt = dt_max = nondimensionalize(1.0e3 * yr, CharDim)         # diffusive CFL timestep limiter

    # Initialize particles -------------------------------
    nxcell, max_xcell, min_xcell = 50, 100, 15
    particles = init_particles(backend_JP, nxcell, max_xcell, min_xcell, grid.xi_vel...)
    subgrid_arrays = SubgridDiffusionCellArrays(particles; loc = :center)
    grid_vxi = grid_vx, grid_vy = velocity_grids(xci, xvi, di)
    # temperature
    pT, pPhases = init_cell_arrays(particles, Val(2))
    # particle fields for the stress rotation
    pτ = StressParticles(particles)
    particle_args = (pT, pPhases, unwrap(pτ)...)
    particle_args_reduced = (pT, unwrap(pτ)...)

    # Circular temperature anomaly -----------------------
    x_anomaly = lx * 0.5
    y_anomaly = nondimensionalize(-5km, CharDim)          # origin of the small thermal anomaly
    r_anomaly = nondimensionalize(1.5km, CharDim)        # radius of perturbation
    anomaly = nondimensionalize((750 + 273)K, CharDim) # thermal perturbation (in K)
    init_phases!(pPhases, particles, x_anomaly, y_anomaly, r_anomaly, sticky_air, nondimensionalize(0.0km, CharDim), nondimensionalize(20km, CharDim))
    phase_ratios = PhaseRatios(backend_JP, length(rheology), ni)
    update_phase_ratios!(phase_ratios, particles, pPhases)

    # marker chain
    nxcell, min_xcell, max_xcell = 100, 75, 125
    initial_elevation = 0.0e0
    chain = init_markerchain(backend_JP, nxcell, min_xcell, max_xcell, xvi[1], initial_elevation)

    # RockRatios
    air_phase = 3
    ϕ_R = RockRatio(backend, ni)
    compute_rock_fraction!(ϕ_R, chain, xvi, di)

    # Initialisation of thermal profile
    thermal = ThermalArrays(backend, ni) # initialise thermal arrays and boundary conditions
    Ttop = nondimensionalize((20 + 273)K, CharDim)
    Tbot = nondimensionalize(438.5625C, CharDim)
    thermal_bc = TemperatureBoundaryConditions(;
        no_flux = (left = true, right = true, top = false, bot = false),
        constant_value = (left = false, right = false, top = Ttop, bot = Tbot),
    )
    ∇Tz = (Ttop - Tbot) / (L - sticky_air)
    # dTdz = nondimensionalize((450-20+273)K, CharDim) / (nondimensionalize(12.5km, CharDim))
    T1D = @. (∇Tz * (xci[2]) + Ttop) * (xci[2] < 0.0e0)
    T1D[xci[2] .≥ 0.0e0] .= Ttop
    thermal.T[:, 2:(end - 1)] .+= PTArray(backend)(T1D')

    circular_perturbation!(
        thermal.T, anomaly, x_anomaly, y_anomaly, r_anomaly, xvi, sticky_air
    )
    thermal_bcs!(thermal, thermal_bc)

    # STOKES ---------------------------------------------
    # Allocate arrays needed for every Stokes problem
    stokes = StokesArrays(backend, ni) # initialise stokes arrays with the defined regime
    pt_stokes = PTStokesCoeffs(li, di; ϵ_abs = 1.0e-3, ϵ_rel = 1.0e-2, CFL = 1 / √2.1)
    # ----------------------------------------------------

    args = (; T = thermal.T, P = stokes.P, dt = dt)
    pt_thermal = PTThermalCoeffs(
        backend, rheology, phase_ratios, args, dt, ni, di, li; ϵ = 1.0e-5, CFL = 0.8 / √2.1
    )

    # Pure shear far-field boundary conditions
    stokes.V.Vx .= PTArray(backend)(
        [
            εbg * (x - lx * 0.5) for x in xvi[1], _ in 1:(ny + 2)
        ]
    )
    stokes.V.Vy .= PTArray(backend)(
        [
            (abs(y) - sticky_air) * εbg * (abs(y) > sticky_air) for _ in 1:(nx + 2), y in xvi[2]
        ]
    )

    flow_bcs = VelocityBoundaryConditions(;
        free_slip = (left = true, right = true, top = true, bot = true),
        free_surface = false,
    )
    flow_bcs!(stokes, flow_bcs)
    update_halo!(@velocity(stokes)...)

    # Buoyancy force
    ρg = @zeros(ni...), @zeros(ni...) # ρg[1] is the buoyancy force in the x direction, ρg[2] is the buoyancy force in the y direction
    for _ in 1:5
        compute_ρg!(ρg[2], phase_ratios, rheology, (T = thermal.T, P = stokes.P))
        compute_lithostatic_pressure!(stokes.P, ρg[2], di[2], igg)
    end

    # Arguments for functions
    args = (; T = thermal.T, P = stokes.P, dt = dt, ΔT = thermal.ΔT)
    @copy thermal.Told thermal.T
    stokes.ε.xx .= nondimensionalize(1.0e-20 / s, CharDim)
    compute_viscosity!(stokes, phase_ratios, args, rheology, viscosity_cutoff; air_phase = air_phase)

    # IO ------------------------------------------------
    # if it does not exist, make folder where figures are stored
    if do_vtk
        vtk_dir = joinpath(figdir, "vtk")
        take(vtk_dir)
    end
    take(figdir)
    # ----------------------------------------------------

    # Plot initial T and η profiles
    let
        Yv = [y for x in xvi[1], y in xvi[2]][:]
        Y = [y for x in xci[1], y in xci[2]][:]
        fig = Figure(; size = (1200, 900))
        ax1 = Axis(fig[1, 1]; aspect = 2 / 3, title = "T")
        ax2 = Axis(fig[1, 2]; aspect = 2 / 3, title = "Pressure")
        scatter!(
            ax1,
            ustrip.(dimensionalize((Array(thermal.T[2:(end - 1), 2:(end - 1)])), C, CharDim))[:],
            ustrip.(dimensionalize(Y, km, CharDim)),
        )
        scatter!(
            ax2,
            # Array(ρg[2][:]),
            Array(ustrip.(dimensionalize(stokes.P[:], MPa, CharDim))),
            ustrip.(dimensionalize(Y, km, CharDim)),
        )
        hideydecorations!(ax2)
        save(joinpath(figdir, "initial_profile.png"), fig)
        fig
    end

    dt₀ = similar(thermal.T)

    # Time loop
    t, it = 0.0, 0
    local Vx_v, Vy_v
    if do_vtk
        Vx_v = @zeros(ni .+ 1...)
        Vy_v = @zeros(ni .+ 1...)
    end

    centroid2particle!(pT, thermal.T, particles)
    @copy stokes.P0 stokes.P
    thermal.Told .= thermal.T
    P_init = deepcopy(stokes.P)
    # Ttop = thermal.T[1, end]
    # Tbot = thermal.T[1, 1]

    pulse_recurrence_time = nondimensionalize(25.0e3 * yr, CharDim)
    pulse_timer = 0.0e0

    # Stokes solver -----------------
    args = (; T = thermal.T, P = stokes.P, dt = Inf, ΔT = thermal.ΔT)
    solve_VariationalStokes!(
        stokes,
        pt_stokes,
        grid,
        flow_bcs,
        ρg,
        phase_ratios,
        ϕ_R,
        rheology,
        args,
        dt,
        igg;
        kwargs = (;
            air_phase = air_phase,
            iterMax = 100.0e3,
            free_surface = true,
            nout = 2.5e3,
            viscosity_cutoff = viscosity_cutoff,
            viscosity_fn = compute_viscosity_τII,
            relaxation = 1.0e-3,
            λ_relaxation = 1.0e0,
        )
    )

    while it < 500

        # Update buoyancy and viscosity -
        args = (; T = thermal.T, P = stokes.P, dt = Inf, ΔT = thermal.ΔT)

        solve_VariationalStokes!(
            stokes,
            pt_stokes,
            grid,
            flow_bcs,
            ρg,
            phase_ratios,
            ϕ_R,
            rheology,
            args,
            dt,
            igg;
            kwargs = (;
                air_phase = air_phase,
                iterMax = 100.0e3,
                free_surface = true,
                nout = 2.5e3,
                viscosity_cutoff = viscosity_cutoff,
                viscosity_fn = compute_viscosity_τII,
                relaxation = 1.0e-3,
                λ_relaxation = 1.0e0,
            )
        )
        tensor_invariant!(stokes.ε)
        tensor_invariant!(stokes.ε_pl)
        dt = compute_dt(stokes, di, dt_max, igg) * 0.95

        # rotate stresses
        rotate_stress!(pτ, stokes, particles, dt)
        # --------------------------------

        compute_shear_heating!(
            thermal,
            stokes,
            phase_ratios,
            rheology, # needs to be a tuple
            dt,
        )

        # Thermal solver ---------------
        heatdiffusion_PT!(
            thermal,
            pt_thermal,
            thermal_bc,
            rheology,
            args,
            dt,
            grid;
            kwargs = (;
                igg = igg,
                phase = phase_ratios,
                iterMax = 10.0e3,
                nout = 1.0e2,
                verbose = true,
            )
        )
        subgrid_characteristic_time!(
            subgrid_arrays, particles, dt₀, phase_ratios, rheology, thermal, stokes
        )
        # Populate the ghost cells before interpolating to particles.
        @views dt₀[1, :] .= dt₀[2, :]
        @views dt₀[end, :] .= dt₀[end - 1, :]
        @views dt₀[:, 1] .= dt₀[:, 2]
        @views dt₀[:, end] .= dt₀[:, end - 1]
        centroid2particle!(subgrid_arrays.dt₀, dt₀, particles)
        subgrid_diffusion_centroid!(
            pT, thermal.T, thermal.ΔT, subgrid_arrays, particles, dt
        )
        # ------------------------------

        # Advection --------------------
        # advect particles in space
        advection_MQS!(particles, RungeKutta2(), @velocity(stokes), dt)
        # advect particles in memory
        move_particles!(particles, particle_args)

        # Enforce the new marker-chain surface before replenishing particles.
        semilagrangian_advection_markerchain!(chain, RungeKutta2(), @velocity(stokes), grid_vxi, xvi, dt)
        update_phases_given_markerchain!(pPhases, chain, particles, origin, di, air_phase, (pT,))

        # check if we need to inject particles
        # inject_particles_phase!(particles, pPhases, (), ())
        # vertex normal stresses for the injection (this solver does not update them)
        center2vertex!(stokes.τ.xx_v, stokes.τ.xx)
        center2vertex!(stokes.τ.yy_v, stokes.τ.yy)
        inject_particles_phase!(
            particles,
            pPhases,
            particle_args_reduced,
            (thermal.T, stress_fields(stokes, pτ)...),
        )

        # update phase ratios
        update_phase_ratios!(phase_ratios, particles, pPhases)

        # interpolate stress back to the grid
        stress2grid!(stokes, pτ, particles)
        compute_rock_fraction!(ϕ_R, chain, xvi, di)

        # Add thermal perturbation at regular intervals
        if pulse_timer > pulse_recurrence_time
            # add thermal perturbation
            heat_chamber_particles!(pT, pPhases, particles, anomaly)
            pulse_timer = 0.0e0
            println("Kaboom! Thermal pulse added at t = $(dimensionalize(t, yr, CharDim).val) yrs")
        end
        particle2centroid!(thermal.T, pT, particles)
        thermal_bcs!(thermal, thermal_bc)
        thermal.ΔT .= thermal.T .- thermal.Told


        @show it += 1
        t += dt
        pulse_timer += dt

        #  # # Plotting -------------------------------------------------------
        if it == 1 || rem(it, 1) == 0
            checkpointing_hdf5(figdir, stokes, thermal.T, t, dt)
            t_dim = dimensionalize(t, yr, CharDim).val
            t_Kyrs = t_dim / 1.0e3
            if igg.me == 0
                velocity2vertex!(Vx_v, Vy_v, @velocity(stokes)...)
                if do_vtk
                    data_v = (;
                        τxy = Array(ustrip.(dimensionalize(stokes.τ.xy, MPa, CharDim))),
                        εxy = Array(ustrip.(dimensionalize(stokes.ε.xy, s^-1, CharDim))),
                        Vx = Array(ustrip.(dimensionalize(Vx_v, cm / yr, CharDim))),
                        Vy = Array(ustrip.(dimensionalize(Vy_v, cm / yr, CharDim))),
                    )
                    data_c = (;
                        P = Array(ustrip.(dimensionalize(stokes.P, MPa, CharDim))),
                        T = Array(ustrip.(dimensionalize(thermal.T[2:(end - 1), 2:(end - 1)], C, CharDim))),
                        τxx = Array(ustrip.(dimensionalize(stokes.τ.xx, MPa, CharDim))),
                        τyy = Array(ustrip.(dimensionalize(stokes.τ.yy, MPa, CharDim))),
                        τII = Array(ustrip.(dimensionalize(stokes.τ.II, MPa, CharDim))),
                        εxx = Array(ustrip.(dimensionalize(stokes.ε.xx, s^-1, CharDim))),
                        εyy = Array(ustrip.(dimensionalize(stokes.ε.yy, s^-1, CharDim))),
                        εII = Array(ustrip.(dimensionalize(stokes.ε.II, s^-1, CharDim))),
                        εII_pl = Array(ustrip.(dimensionalize(stokes.ε_pl.II, s^-1, CharDim))),
                        η = Array(ustrip.(dimensionalize(stokes.viscosity.η_vep, Pa * s, CharDim))),
                        η_vep = Array(ustrip.(dimensionalize(stokes.viscosity.η, Pa * s, CharDim))),
                    )
                    velocity_v = (
                        Array(ustrip.(dimensionalize(Vx_v, cm / yr, CharDim))),
                        Array(ustrip.(dimensionalize(Vy_v, cm / yr, CharDim))),
                    )
                    save_vtk(
                        joinpath(vtk_dir, "vtk_" * lpad("$it", 6, "0")),
                        xvi,
                        xci,
                        data_v,
                        data_c,
                        velocity_v,
                        t = t_Kyrs
                    )
                    save_marker_chain(joinpath(vtk_dir, "chain_" * lpad("$it", 6, "0")), xvi[1], Array(chain.h_vertices))
                end

                # Make Makie figure
                fig = Figure(; size = (2000, 1800), createmissing = true)
                ar = li[1] / li[2]

                ax0 = Axis(
                    fig[1, 1:2];
                    aspect = ar,
                    title = "t = $(round(ustrip.(t_Kyrs); digits = 3)) Kyrs",
                    titlesize = 50,
                    height = 0.0,
                )
                ax0.ylabelvisible = false
                ax0.xlabelvisible = false
                ax0.xgridvisible = false
                ax0.ygridvisible = false
                ax0.xticksvisible = false
                ax0.yticksvisible = false
                ax0.yminorticksvisible = false
                ax0.xminorticksvisible = false
                ax0.xgridcolor = :white
                ax0.ygridcolor = :white
                ax0.ytickcolor = :white
                ax0.xtickcolor = :white
                ax0.yticklabelcolor = :white
                ax0.xticklabelcolor = :white
                ax0.yticklabelsize = 0
                ax0.xticklabelsize = 0
                ax0.xlabelcolor = :white
                ax0.ylabelcolor = :white

                ax1 = Axis(
                    fig[2, 1][1, 1];
                    aspect = ar,
                    title = L"T [\mathrm{C}]",
                    titlesize = 40,
                    yticklabelsize = 25,
                    xticklabelsize = 25,
                    xlabelsize = 25,
                )
                ax2 = Axis(
                    fig[2, 2][1, 1];
                    aspect = ar,
                    title = L"Viscosity [\mathrm{Pa s}]",
                    xlabel = "Width [km]",
                    titlesize = 40,
                    yticklabelsize = 25,
                    xticklabelsize = 25,
                    xlabelsize = 25,
                )
                ax3 = Axis(
                    fig[3, 1][1, 1];
                    aspect = ar,
                    title = L"ΔP [MPa]",
                    titlesize = 40,
                    yticklabelsize = 25,
                    xticklabelsize = 25,
                    xlabelsize = 25,
                )
                ax4 = Axis(
                    fig[3, 2][1, 1];
                    aspect = ar,
                    title = L"ΔT [C]",
                    # title = L"P [MPa]",
                    titlesize = 40,
                    yticklabelsize = 25,
                    xticklabelsize = 25,
                    xlabelsize = 25,
                )
                ax5 = Axis(
                    fig[4, 1][1, 1];
                    aspect = ar,
                    title = L"\log_{10}(\dot{\varepsilon}_{\textrm{II}}) [\mathrm{s}^{-1}]",
                    xlabel = "Width [km]",
                    titlesize = 40,
                    yticklabelsize = 25,
                    xticklabelsize = 25,
                    xlabelsize = 25,
                )
                ax6 = Axis(
                    fig[4, 2][1, 1];
                    aspect = ar,
                    title = L"\tau_{\textrm{II}} [MPa]",
                    xlabel = "Width [km]",
                    titlesize = 40,
                    yticklabelsize = 25,
                    xticklabelsize = 25,
                    xlabelsize = 25,
                )
                # Plot temperature
                p1 = heatmap!(
                    ax1,
                    ustrip.(dimensionalize(xvi[1], km, CharDim)),
                    ustrip.(dimensionalize(xvi[2], km, CharDim)),
                    ustrip.(dimensionalize((Array(thermal.T[2:(end - 1), 2:(end - 1)])), C, CharDim));
                    colormap = :batlow,
                )
                # Plot effective viscosity
                p2 = heatmap!(
                    ax2,
                    ustrip.(dimensionalize(xci[1], km, CharDim)),
                    ustrip.(dimensionalize(xci[2], km, CharDim)),
                    log10.(@dimstrip Array(stokes.viscosity.η_vep) Pa * s CharDim);
                    colormap = :glasgow,
                    colorrange = (log10(1.0e16), log10(1.0e24)),
                )
                arrows2d!(
                    ax2,
                    ustrip.(dimensionalize(xvi[1], km, CharDim))[1:5:(end - 1)],
                    ustrip.(dimensionalize(xvi[2], km, CharDim))[1:5:(end - 1)],
                    Array.(
                        (
                            ustrip.(dimensionalize(Vx_v, cm / yr, CharDim))[1:5:(end - 1), 1:5:(end - 1)],
                            ustrip.(dimensionalize(Vy_v, cm / yr, CharDim))[1:5:(end - 1), 1:5:(end - 1)],
                        )
                    )...,
                    lengthscale = 1 / max(
                        maximum(ustrip.(dimensionalize(Vx_v, cm / yr, CharDim))),
                        maximum(ustrip.(dimensionalize(Vy_v, cm / yr, CharDim)))
                    ),
                    color = :red,
                )
                # Plot Pressure difference
                p3 = heatmap!(
                    ax3,
                    ustrip.(dimensionalize(xci[1], km, CharDim)),
                    ustrip.(dimensionalize(xci[2], km, CharDim)),
                    ustrip.(dimensionalize((Array((stokes.P .- P_init))), MPa, CharDim));
                    colormap = :roma,
                )
                # Plot Pressure difference

                p4 = heatmap!(
                    ax4,
                    ustrip.(dimensionalize(xci[1], km, CharDim)),
                    ustrip.(dimensionalize(xci[2], km, CharDim)),
                    (@dimstrip(Array(thermal.T), C, CharDim) .- @dimstrip(Array(thermal.Told), C, CharDim))[2:(end - 1), 2:(end - 1)],
                    colormap = :roma,
                )
                # Plot 2nd invariant of strain rate
                p5 = heatmap!(
                    ax5,
                    ustrip.(dimensionalize(xci[1], km, CharDim)),
                    ustrip.(dimensionalize(xci[2], km, CharDim)),
                    log10.(ustrip.(dimensionalize(Array((stokes.ε.II)), s^-1, CharDim)));
                    colormap = :roma,
                )
                # Plot 2nd invariant of stress
                p6 = heatmap!(
                    ax6,
                    ustrip.(dimensionalize(xci[1], km, CharDim)),
                    ustrip.(dimensionalize(xci[2], km, CharDim)),
                    ustrip.(dimensionalize(Array((stokes.τ.II)), MPa, CharDim));
                    colormap = :batlow,
                )
                hidexdecorations!(ax1)
                hidexdecorations!(ax2)
                hidexdecorations!(ax3)
                Colorbar(
                    fig[2, 1][1, 2], p1; height = Relative(0.7), ticklabelsize = 25, ticksize = 15
                )
                Colorbar(
                    fig[2, 2][1, 2], p2; height = Relative(0.7), ticklabelsize = 25, ticksize = 15
                )
                Colorbar(
                    fig[3, 1][1, 2], p3; height = Relative(0.7), ticklabelsize = 25, ticksize = 15
                )
                Colorbar(
                    fig[3, 2][1, 2], p4; height = Relative(0.7), ticklabelsize = 25, ticksize = 15
                )
                Colorbar(
                    fig[4, 1][1, 2], p5; height = Relative(0.7), ticklabelsize = 25, ticksize = 15
                )
                Colorbar(
                    fig[4, 2][1, 2], p6; height = Relative(0.7), ticklabelsize = 25, ticksize = 15
                )
                rowgap!(fig.layout, 1)
                colgap!(fig.layout, 1)
                colgap!(fig.layout, 1)
                colgap!(fig.layout, 1)
                figsave = joinpath(figdir, @sprintf("%06d.png", it))
                save(figsave, fig)
                fig

                let
                    Yv = [y for x in ustrip.(dimensionalize(xvi[1], km, CharDim)), y in ustrip.(dimensionalize(xvi[2], km, CharDim))][:]
                    Y = [y for x in ustrip.(dimensionalize(xci[1], km, CharDim)), y in ustrip.(dimensionalize(xci[2], km, CharDim))][:]
                    fig = Figure(; size = (1200, 900))
                    ax1 = Axis(fig[1, 1]; aspect = 2 / 3, title = "T")
                    ax2 = Axis(fig[1, 2]; aspect = 2 / 3, title = "Pressure")
                    a3 = Axis(fig[2, 1]; aspect = 2 / 3, title = "τII")

                    scatter!(
                        ax1, ustrip.(dimensionalize((Array(thermal.T[2:(end - 1), 2:(end - 1)])), C, CharDim))[:],
                        ustrip.(dimensionalize(Y, km, CharDim))
                    )
                    lines!(
                        ax2, ustrip.(dimensionalize((Array((stokes.P))), MPa, CharDim))[:],
                        ustrip.(dimensionalize(Y, km, CharDim))
                    )
                    scatter!(
                        a3, ustrip.(dimensionalize(Array((stokes.τ.II)), MPa, CharDim))[:],
                        ustrip.(dimensionalize(Y, km, CharDim))
                    )

                    hideydecorations!(ax2)
                    save(joinpath(figdir, "pressure_profile_$it.png"), fig)
                    fig
                end
            end
        end
    end

    # finalize_global_grid()

    return nothing
end


εbg_0 = 0.0e0
linear_rheology = false
n = 100
ar = 1
nx = n * ar
ny = n
# figdir = "Thermal_stresses_cooling_magma_linear_viscosity_Nx_$(nx)_Ny_$(ny)_εbg_$(εbg_0)"
figdir = "VS_ThermalStresses_LinearViscosity__εbg_$(εbg_0)"
local igg
if !(JustRelax.MPI.Initialized()) # initialize (or not) MPI grid
    igg = IGG(init_global_grid(nx, ny, 1; init_MPI = true)...)
end
# run main script
main2D(igg; εbg_0 = εbg_0, linear_rheology = linear_rheology, figdir = figdir, nx = nx, ny = ny, do_vtk = true);
