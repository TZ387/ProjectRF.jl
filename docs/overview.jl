# Makes overview.png, the figure at the start of the README.
# Run from the repository root: julia --project=. docs/overview.jl
using ProjectRF, GLMakie
GLMakie.activate!(visible = false)

use_gpu = true   # Solve on an NVIDIA GPU (needs CUDA)

# ── Simulation: a round electrode on skin, fat and muscle ──
gp = GridParams(0.05, 0.05, 0.03, 101, 101, 120)   # odd nx and ny put a row of cells on x = 0 and y = 0
X, Y, Z = create_coordinate_grids(gp)
M = ones(Int, gp.nx, gp.ny, gp.nz)   # skin
M[Z .> 0.002] .= 2                   # fat below 2 mm
M[Z .> 0.012] .= 3                   # muscle below 12 mm

materials = Dict{Int, NamedTuple}(   # as in the examples
    1 => (name = "Skin",   sigma = 0.22,  epsilon_re = 1833, epsilon_im = 0, VHC = 4.56e6, k = 0.53),
    2 => (name = "Fat",    sigma = 0.025, epsilon_re = 27.2, epsilon_im = 0, VHC = 1.96e6, k = 0.16),
    3 => (name = "Muscle", sigma = 0.5,   epsilon_re = 1836, epsilon_im = 0, VHC = 4.83e6, k = 0.53))
sigma, epsilon_re, epsilon_im, VHC, k = setup_material_properties(M, materials)
ω = 2π * 1e6

V0, R, t_heat = 50.0, 0.01, 20.0   # electrode potential [V] and radius [m], heating time [s]
boundary_conditions = Dict(
    "top"    => (x, t) -> hypot(x[1], x[2]) <= R ? V0 : nothing,   # insulating around the electrode
    "bottom" => (x, t) -> 0.0)

_, _, Qel, _, E_vec, _ = run_simulation(gp, RFParams(sigma, epsilon_re, epsilon_im, ω), boundary_conditions; use_gpu)
heat_params = HeatParams([HeatPhase(duration = t_heat, rf_factor = 1.0)], 1, fill(37.0, size(M)), VHC, k)
T = run_heat_simulation(Qel, gp, heat_params; use_gpu)

# ── Cross-section at y = 0 ──
j0 = (gp.ny + 1) ÷ 2
xc, zc = X[:, 1, 1], Z[1, 1, :]
mm = 1e3
xs, zs = xc .* mm, zc .* mm
W, H = gp.lx / 2 * mm, gp.lz * mm
z_fat, z_muscle = 2.0, 12.0

# Current paths: streamlines of the current density J = κE in the slice at the instant the electrode peaks
κ = sigma[:, j0, :] .+ ω * 8.854e-12 .* (epsilon_im[:, j0, :] .- im .* epsilon_re[:, j0, :])
Jx, Jz = real.(κ .* E_vec[1, :, j0, :]), real.(κ .* E_vec[3, :, j0, :])
function interp(A, x, z)
    fx = clamp((x - xc[1]) / (xc[2] - xc[1]) + 1, 1, gp.nx - 1e-9); i = floor(Int, fx); a = fx - i
    fz = clamp((z - zc[1]) / (zc[2] - zc[1]) + 1, 1, gp.nz - 1e-9); j = floor(Int, fz); b = fz - j
    return (1 - a) * (1 - b) * A[i, j] + a * (1 - b) * A[i+1, j] + (1 - a) * b * A[i, j+1] + a * b * A[i+1, j+1]
end
dir(p) = (v = [interp(Jx, p...), interp(Jz, p...)]; v / hypot(v...))
function trace(x0; h = 2e-5)
    p = [x0, zc[1]]; pts = [Point2f(x0 * mm, 0)]
    for _ in 1:20_000
        p = p .+ h .* dir(p .+ h / 2 .* dir(p))   # midpoint step
        push!(pts, Point2f(p .* mm))
        (p[2] >= gp.lz || abs(p[1]) >= gp.lx / 2) && break
    end
    return pts
end
# Seeds under the electrode, equally spaced in the current through the slice
under = findall(abs.(xc) .< R)
flux = cumsum(abs.(Jz[under, 1])); flux ./= flux[end]
n_lines = 14
paths = [trace(xc[under][findfirst(>=((i - 0.5) / n_lines), flux)]) for i in 1:n_lines]

# ── Figure ──
ink, ink2, rule, metal = colorant"#191919", colorant"#666666", colorant"#c2c2c2", colorant"#4a4a4a"
tissue = [colorant"#e0868a", colorant"#dcae32", colorant"#9c3236"]   # skin, fat, muscle; checked for colour blindness
s = 5.0                         # px per mm, the same in x and z
top, label_w = -5.0, 13.0       # air above the tissue for the electrode label; room right of panel (a) for layer names
fs = 14                         # text size; titles 16
fig = Figure(fontsize = fs, backgroundcolor = :white, figure_padding = (4, 8, 4, 4))
function panel(pos, title, subtitle; xmax = W)
    Axis(fig[1, pos]; title, subtitle, titlealign = :left, titlesize = 16, subtitlesize = fs, titlecolor = ink,
        subtitlecolor = ink2, titlegap = 2, yreversed = true, limits = (-W, xmax, top, H),
        width = (xmax + W) * s, height = (H - top) * s,
        yticks = [0, 10, 20, 30], xticks = [-20, -10, 0, 10, 20], xlabel = "x [mm]",
        ylabel = pos == 1 ? "depth [mm]" : "", yticklabelsvisible = pos == 1, yticksvisible = pos == 1,
        xgridvisible = false, ygridvisible = false, leftspinevisible = false, rightspinevisible = false,
        topspinevisible = false, bottomspinevisible = false, xticksize = 3, yticksize = 3,
        xtickcolor = rule, ytickcolor = rule, xticklabelcolor = ink2, yticklabelcolor = ink2,
        xlabelcolor = ink2, ylabelcolor = ink2)
end
function frame!(ax; boundaries = true)
    boundaries && hlines!(ax, [z_fat, z_muscle]; xmin = 0, xmax = 2W / (ax.finallimits[].widths[1]), color = (ink, 0.4), linewidth = 0.75)
    lines!(ax, [-W, W, W, -W, -W], [0, 0, H, H, 0]; color = rule, linewidth = 0.75)
    poly!(ax, Rect2f(-R * mm, -1.2, 2R * mm, 1.2); color = metal)   # electrode
    lines!(ax, [-W, W], [H, H]; color = metal, linewidth = 3)       # return electrode
end
scalebar(pos, hm, label, ticks) = Colorbar(fig[1, pos], hm; label, ticks, width = 8, height = H * s, valign = :bottom,
    ticksize = 3, tickcolor = rule, spinewidth = 0, labelcolor = ink2, ticklabelcolor = ink2)

# (a) Set-up
ax1 = panel(1, "Set-up", "electrode, tissue layers and RF current paths"; xmax = W + label_w)
heatmap!(ax1, xs, zs, M[:, j0, :]; colormap = cgrad(tissue, categorical = true), colorrange = (0.5, 3.5))
lines!.(ax1, paths; color = (ink, 0.7), linewidth = 0.9)
frame!(ax1; boundaries = false)
text!(ax1, 0, -1.2; text = "electrode, $(round(Int, V0)) V at 1 MHz", align = (:center, :bottom), color = ink, offset = (0, 3))
text!(ax1, -W + 1, H - 0.9; text = "return electrode, 0 V", align = (:left, :bottom), color = :white)
for (z, name) in ((z_fat / 2, "skin"), ((z_fat + z_muscle) / 2, "fat"), ((z_muscle + H) / 2, "muscle"))
    text!(ax1, W + 1, z; text = name, align = (:left, :center), color = ink)
end

# (b) Heat source, clipped above q_max: the electrode edge reaches far higher
q_max = 500
ax2 = panel(2, "Step 1: RF simulation", "heat deposited by the RF current")
hm2 = heatmap!(ax2, xs, zs, Qel[:, j0, :] ./ 1e3; colormap = :Purples, colorrange = (0, q_max), highclip = to_colormap(:Purples)[end])
frame!(ax2)
scalebar(3, hm2, rich("Q", subscript("el"), " [kW/m³]"), 0:100:q_max)

# (c) Temperature
ax3 = panel(4, "Step 2: heat simulation", "temperature after $(round(Int, t_heat)) s of heating")
hm3 = heatmap!(ax3, xs, zs, T[:, j0, :]; colormap = :Reds, colorrange = (37, 45))
frame!(ax3)
scalebar(5, hm3, "T [°C]", 37:2:45)

colgap!(fig.layout, 1, 26); colgap!(fig.layout, 2, 6); colgap!(fig.layout, 3, 26); colgap!(fig.layout, 4, 6)
resize_to_layout!(fig)
save(joinpath(@__DIR__, "overview.png"), fig; px_per_unit = 2)
