# from "A benchmark comparison for mantle convection codes"; Blankenbach et al., 1989

function init_rheologies()

    # Define rheolgy struct
    return rheology = (
        # Name              = "UpperCrust",
        SetMaterialParams(;
            Phase = 1,
            Density = PT_Density(; ρ0 = 4000.0, T0 = 273, α = 2.5e-5, β = 0.0),
            HeatCapacity = ConstantHeatCapacity(; Cp = 1250.0),
            Conductivity = ConstantConductivity(; k = 5.0),
            CompositeRheology = CompositeRheology((LinearViscous(; η = 1.0e23),)),
            RadioactiveHeat = ConstantRadioactiveHeat(0.0),
            Gravity = ConstantGravity(; g = 10.0),
        ),
    )
end

# Boussinesq approximation: buoyancy uses the temperature-dependent density of
# `rheology`, while the heat equation uses the constant reference density `ρ0`.
function init_thermal_rheologies(rheology = init_rheologies())
    return map(rheology) do r
        SetMaterialParams(;
            Phase = r.Phase,
            Density = ConstantDensity(; ρ = r.Density[1].ρ0),
            HeatCapacity = r.HeatCapacity,
            Conductivity = r.Conductivity,
            CompositeRheology = r.CompositeRheology,
            RadioactiveHeat = r.RadioactiveHeat,
            Gravity = r.Gravity,
        )
    end
end

function init_phases!(phases, particles)
    ni = size(phases)

    @parallel_indices (i, j) function init_phases!(phases, index)
        @inbounds for ip in cellaxes(phases)
            # quick escape
            @index(index[ip, i, j]) == 0 && continue
            @index phases[ip, i, j] = 1.0
        end
        return nothing
    end

    @parallel (@idx ni) init_phases!(phases, particles.index)
    return nothing
end
