## Model setup for Caldera2D_Aellig2026.jl
using GeophysicalModelGenerator

"""
    setup2D(nx, nz; kwargs...)

Build the initial phase and temperature fields of a volcanic edifice above an
elliptical magma chamber, on a grid of `nx × nz` vertices. Lengths are in km and
temperatures in °C on input; the returned temperatures are in K.

Phases: 1 upper crust, 2 lower crust, 3 magma chamber, 4 hot top of the chamber,
`5:(layers + 4)` edifice layers, `layers + 5` passive stripes in the upper crust,
and `layers + 6` sticky air.

Returns `li, origin, phases, T, T_bg, V_chamber, roof_ratio, air_phase`, where
`T_bg` is the temperature field without the chamber and `V_chamber` is the
chamber volume in m³, taking the chamber as an ellipsoid of revolution.
"""
function setup2D(
        nx, nz;
        sticky_air = 5.0e0,
        dimensions = (30.0e0, 20.0e0), # extent in x and z
        flat = true,
        layers = 1,
        volcano_size = (3.0e0, 5.0e0), # height, radius
        chamber_T = 1.0e3,
        chamber_depth = 5.0e0,
        chamber_radius = 1.75e0,
        aspect_x = 2.5,
        thermal_age = 20,
    )

    Lx = Ly = dimensions[1]
    x = range(0.0, Lx, nx)
    y = range(0.0, Ly, 2)
    z = range(-dimensions[2], sticky_air, nz)
    Grid = CartData(xyz_grid(x, y, z))

    air_phase = layers + 6
    Phases = fill(air_phase, nx, 2, nz)
    Temp = fill(0.0, nx, 2, nz)

    add_box!(
        Phases, Temp, Grid;
        xlim = (minimum(Grid.x.val), maximum(Grid.x.val)),
        ylim = (minimum(Grid.y.val), maximum(Grid.y.val)),
        zlim = (minimum(Grid.z.val), 0.0),
        phase = LithosphericPhases(Layers = [chamber_depth], Phases = [1, 2]),
        T = HalfspaceCoolingTemp(Age = thermal_age),
    )

    add_stripes!(
        Phases, Grid;
        stripAxes = (0, 0, 1),
        phase = ConstantPhase(1),
        stripePhase = ConstantPhase(layers + 5),
        stripeSpacing = 0.5,
    )

    if !flat
        # layers stack downwards from the summit, each one a smaller cone
        heights = [volcano_size[1] * (1 - i / layers) for i in 0:(layers - 1)]
        for (i, height) in enumerate(heights)
            add_volcano!(
                Phases, Temp, Grid;
                volcanic_phase = i + 4,
                center = (mean(Grid.x.val), 0.0),
                height = height,
                radius = volcano_size[2],
                crater = 0.5,
                base = 0.0,
                background = nothing,
                T = i == 1 ? HalfspaceCoolingTemp(Age = thermal_age) : nothing,
            )
        end
    end

    Temp_bg = copy(Temp)

    add_ellipsoid!(
        Phases, Temp, Grid;
        cen = (mean(Grid.x.val), 0, -chamber_depth),
        axes = (chamber_radius * aspect_x, 2.5, chamber_radius),
        phase = ConstantPhase(3),
        T = ConstantTemp(T = chamber_T - 100.0e0),
    )

    add_ellipsoid!(
        Phases, Temp, Grid;
        cen = (mean(Grid.x.val), 0, -(chamber_depth - (chamber_radius / 2))),
        axes = ((chamber_radius / 1.25) * aspect_x, 2.5, (chamber_radius / 2)),
        phase = ConstantPhase(4),
        T = ConstantTemp(T = chamber_T),
    )

    li = (abs(last(x) - first(x)), abs(last(z) - first(z))) .* 1.0e3
    origin = (x[1], z[1]) .* 1.0e3

    ph = Phases[:, 1, :]
    T = Temp[:, 1, :] .+ 273
    T_bg = Temp_bg[:, 1, :] .+ 273

    a = chamber_radius * aspect_x # horizontal semi-axis
    V_chamber = 4 / 3 * π * a * chamber_radius * a * 1.0e9
    # roof thickness (from 0.2 km below the summit) over chamber diameter
    roof_ratio = ((chamber_depth - chamber_radius) + volcano_size[1] - 0.2) / (2 * a)

    printstyled("Chamber volume:   $(round(V_chamber / 1.0e9; digits = 3)) km³\n"; bold = true, color = :red)
    printstyled("Chamber diameter: $(round(2 * a; digits = 3)) km\n"; bold = true, color = :light_yellow)
    printstyled("Roof ratio:       $(round(roof_ratio; digits = 3))\n"; bold = true, color = :cyan)

    return li, origin, ph, T, T_bg, V_chamber, roof_ratio, air_phase
end
