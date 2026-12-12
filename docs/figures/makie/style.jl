# Shared CairoMakie theme for the JustRelax.jl documentation figures.
# Colors match tikz/jrstyle.tex; the transparent background and gray text
# keep figures readable on both the light and the dark Vitepress theme.
using CairoMakie

const JR_COLORS = (
    green = colorant"#40A52F",
    blue = colorant"#4063D8",
    red = colorant"#CB3C33",
    purple = colorant"#9558B2",
    text = colorant"#7A7A7A",
)

const JR_THEME = Theme(
    backgroundcolor = :transparent,
    textcolor = JR_COLORS.text,
    palette = (color = [JR_COLORS.blue, JR_COLORS.red, JR_COLORS.green, JR_COLORS.purple],),
    Axis = (
        backgroundcolor = :transparent,
        xgridvisible = false, ygridvisible = false,
        topspinevisible = false, rightspinevisible = false,
        leftspinecolor = JR_COLORS.text, bottomspinecolor = JR_COLORS.text,
        xtickcolor = JR_COLORS.text, ytickcolor = JR_COLORS.text,
    ),
    Legend = (framevisible = false, backgroundcolor = :transparent),
    Lines = (linewidth = 2,),
)

"""
    save_asset(name, fig)

Save `fig` as `docs/src/assets/<name>.svg`.
"""
save_asset(name, fig) = save(joinpath(@__DIR__, "..", "..", "src", "assets", "$name.svg"), fig)
