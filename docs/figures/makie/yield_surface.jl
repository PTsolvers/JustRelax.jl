# Drucker-Prager yield surface with the tensile cap of `DruckerPragerCap` in (P, τII) space.
include("style.jl")
using GeoParams

ϕ, C, pT = 30.0, 10.0, -4.0   # friction angle [°], cohesion and tensile strength [MPa]
cap = GeoParams.compute_tensile_cap(sind(ϕ), cosd(ϕ), 0.0, C, pT)
(; k, c, py, Ry, pd, τd) = cap

P_shear = range(pd, 40; length = 50)
θ = range(atan(τd, pd - py), π; length = 100)
P_cap, τ_cap = py .+ Ry .* cos.(θ), Ry .* sin.(θ)
P_cone = range(-c / k, pd; length = 2)

set_theme!(JR_THEME)
fig = Figure(size = (560, 290))
ax = Axis(fig[1, 1]; xlabel = L"P \; [\mathrm{MPa}]", ylabel = L"\tau_{II} \; [\mathrm{MPa}]", aspect = DataAspect())
lines!(
    ax, P_cone, k .* P_cone .+ c; color = JR_COLORS.text, linestyle = :dash, linewidth = 1.5,
    label = "Drucker-Prager cone"
)
lines!(ax, P_shear, k .* P_shear .+ c; color = JR_COLORS.blue, label = "shear branch")
lines!(ax, P_cap, τ_cap; color = JR_COLORS.red, label = "tensile cap")
scatter!(ax, [pd, pT], [τd, 0.0]; color = JR_COLORS.text, markersize = 8)
text!(ax, pd, τd; text = L"(p_d, \tau_d)", align = (:left, :top), offset = (6, -2))
text!(ax, pT, 0.0; text = L"p_T", align = (:right, :bottom), offset = (-4, 2))
text!(ax, 22, 6; text = L"F < 0", align = (:center, :center))
axislegend(ax; position = :lt)
ylims!(ax, 0, nothing)
save_asset("yield_surface", fig)
