using GeoParams.Dislocation

"""
    init_rheologies(layers, oxd_wt, fric_angle; incompressible = true, plastic = true,
                    softening_C = true, disl_law = Dislocation.granite_Carter_1987)

Material parameters for the phases built by `setup2D`. The crust deforms by
dislocation creep, elasticity and regularised Drucker-Prager plasticity; the
edifice layers have a cohesion of 30 %, 40 %, … of the crustal value. The magma
uses the Giordano et al. (2008) melt viscosity of the composition `oxd_wt`, with the
crystal correction of Costa et al. (2009), and a bubble-bearing melt density.

`incompressible = true` sets ν close to 0.5 and is used for the first time steps;
`plastic = false` removes the yield strength.
"""
function init_rheologies(
        layers, oxd_wt, fric_angle;
        incompressible = true, plastic = true, softening_C = true,
        disl_law = Dislocation.granite_Carter_1987,
    )
    η_reg = 1.0e18
    C = plastic ? 10.0e6 : Inf
    Ψ = 0.0
    soft_C = softening_C ? LinearSoftening(C / 2, C, 0.0, 0.5) : NoSoftening()
    pl = DruckerPrager_regularised(; C, ϕ = fric_angle, η_vp = η_reg, Ψ, softening_C = soft_C)
    pl_bot = DruckerPrager_regularised(; C, ϕ = fric_angle, η_vp = η_reg, Ψ)
    pl_edifice(i) = DruckerPrager_regularised(;
        C = C * (0.2 + 0.1 * i), ϕ = fric_angle, η_vp = η_reg, Ψ, softening_C = soft_C
    )

    G0 = 25.0e9Pa      # shear modulus of the crust
    G_magma = 6.0e9Pa  # shear modulus of the magma
    el = ConstantElasticity(; G = G0, ν = incompressible ? 0.45 : 0.25)
    el_magma = ConstantElasticity(; G = G_magma, ν = incompressible ? 0.49 : 0.25)
    β = 1 / el.Kb.val
    β_magma = 1 / el_magma.Kb.val
    Cp = 1050.0

    disl = SetDislocationCreep(disl_law)
    magma_visc = ViscosityPartialMelt_Costa_etal_2009(η = GiordanoMeltViscosity(oxd_wt = oxd_wt, η0 = 1.0Pas))
    melting = SmoothMelting(;
        p = MeltingParam_5thOrder(a = 2.08326e-12 / K^5, b = -1.239504e-8 / K^4, T_s = 983K, T_l = 1351K),
        k_sol = 0.3 / K, k_liq = 0.031 / K,
    )

    rock(phase, plasticity) = SetMaterialParams(;
        Phase = phase,
        Density = PT_Density(; ρ0 = 2.7e3, T0 = 273.15, β = β),
        HeatCapacity = ConstantHeatCapacity(; Cp = Cp),
        Conductivity = ConstantConductivity(; k = 3.0),
        ShearHeat = ConstantShearheating(Χ = 1.0NoUnits),
        CompositeRheology = CompositeRheology((disl, el, plasticity)),
        Melting = melting,
        Gravity = ConstantGravity(; g = 9.81),
    )

    magma(phase) = SetMaterialParams(;
        Phase = phase,
        Density = MeltDependent_Density(
            ρsolid = PT_Density(ρ0 = 2.65e3, T0 = 273.15, β = β_magma),
            ρmelt = BubbleFlow_Density(ρgas = ConstantDensity(ρ = 10.0), ρmelt = Melt_DensityX(oxd_wt = oxd_wt), c0 = 3.0e-2),
        ),
        Conductivity = ConstantConductivity(; k = 3.0),
        ShearHeat = ConstantShearheating(Χ = 0.0NoUnits),
        HeatCapacity = Latent_HeatCapacity(Cp = ConstantHeatCapacity(), Q_L = 350.0e3J / kg),
        LatentHeat = ConstantLatentHeat(Q_L = 350.0e3J / kg),
        CompositeRheology = CompositeRheology((magma_visc, el_magma)),
        Melting = melting,
    )

    air = SetMaterialParams(;
        Phase = layers + 6,
        Density = ConstantDensity(; ρ = 1.0e0),
        HeatCapacity = ConstantHeatCapacity(; Cp = Cp),
        Conductivity = ConstantConductivity(; k = 3.0),
        ShearHeat = ConstantShearheating(Χ = 1.0NoUnits),
        CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e22), el, pl)),
        Gravity = ConstantGravity(; g = 9.81),
    )

    return (
        rock(1, pl),                                   # upper crust
        rock(2, pl_bot),                               # lower crust
        magma(3),                                      # magma chamber
        magma(4),                                      # hot top of the chamber
        ntuple(i -> rock(i + 4, pl_edifice(i)), layers)..., # edifice layers
        rock(layers + 5, pl),                          # passive stripes
        air,                                           # sticky air
    )
end

# Particle cells carry one ghost layer on each side; each particle in an interior
# cell takes the phase of the nearest grid vertex.
function init_phases!(phases, phase_grid, particles, xvi)
    ni = size(phase_grid) .- 1
    return @parallel (@idx ni) _init_phases!(phases, phase_grid, particles.coords, particles.index, xvi)
end

@parallel_indices (I...) function _init_phases!(phases, phase_grid, pcoords::NTuple{N, T}, index, xvi) where {N, T}
    particle_I = I .+ 1
    ni = size(phase_grid)

    for ip in cellaxes(phases)
        @index(index[ip, particle_I...]) == 0 && continue

        pᵢ = ntuple(Val(N)) do i
            @index pcoords[i][ip, particle_I...]
        end

        d = Inf
        particle_phase = -1
        for offi in 0:1, offj in 0:1
            ii = I[1] + offi
            jj = I[2] + offj

            !(ii ≤ ni[1]) && continue
            !(jj ≤ ni[2]) && continue

            xvᵢ = (xvi[1][ii], xvi[2][jj])
            d_ijk = √(sum((pᵢ[i] - xvᵢ[i])^2 for i in 1:N))
            if d_ijk < d
                d = d_ijk
                particle_phase = phase_grid[ii, jj]
            end
        end
        @index phases[ip, particle_I...] = Float64(particle_phase)
    end

    return nothing
end
