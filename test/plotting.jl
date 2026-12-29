using GLMakie: GLMakie

GLMakie.activate!(visible = false)

@testset "plot_graphs saves all plots" begin
    gp = GridParams(0.09, 0.09, 0.05, 9, 9, 5)
    material_indices = [1 + (l > 2) for i in 1:9, j in 1:9, l in 1:5]
    sigma = [0.2, 0.5][material_indices]
    rf = RFParams(sigma, fill(1e4, size(sigma)), zeros(size(sigma)), 1e6)  # complex V and E
    bc = Dict("top" => (x, t) -> abs(x[1]) <= 0.02 ? 100.0 : nothing, "bottom" => (x, t) -> 0.0)
    _, Qel, E_mag, E_vec, V = @test_logs min_level = Logging.Warn run_simulation(gp, rf, bc)
    mktempdir() do dir
        plot_graphs(material_indices, gp, Qel, E_mag, E_vec, V, joinpath(dir, "plot"))
        @test all(isfile(joinpath(dir, "plot_$c.png")) for c in 'a':'e')
    end
end

@testset "slice plot of data with NaN cells" begin
    data = [i == 1 ? NaN : Float64(i) for i in 1:4, j in 1:4, l in 1:4]
    @test plot_slices(data, GridParams(0.01, 0.01, 0.01, 4, 4, 4)) isa GLMakie.Figure
end

@testset "value under the mouse, $dims points" for dims in ((6, 5, 4), (7, 6, 5))  # cell and nodal data
    gp = GridParams(0.3, 0.2, 0.01, 6, 5, 4)
    data = [100i + 10j + k for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
    ax = only(filter(b -> b isa GLMakie.LScene, plot_slices(data, gp).content))
    plt = only(filter(p -> p isa GLMakie.VolumeSlices, ax.scene.plots))
    first_point = dims == (6, 5, 4) ? (-0.125, -0.08, 0.00125) : (-0.15, -0.1, 0.0)  # x, y and depth
    for steps in ((0, 0, 0), (1, 2, 3), (4, 3, 1))
        x, y, z = first_point .+ steps .* (0.05, 0.04, 0.0025)
        p = plt.model[] * GLMakie.Point4(x, y, gp.lz - z, 1)  # on the screen, z runs up and the axes are scaled
        position = split(plt.inspector_label[](plt, 1, p[GLMakie.Vec(1, 2, 3)]), r" mm\n|\n")
        numbers = [parse(Float64, last(split(part))) for part in position]
        @test numbers ≈ [1000x, 1000y, 1000z, data[(steps .+ 1)...]]
    end
end

@testset "log colour scale" begin
    gp = GridParams(0.3, 0.2, 0.01, 6, 5, 4)
    switches(fig) = filter(b -> b isa GLMakie.Toggle, GLMakie.contents(only(GLMakie.contents(fig[3, 1]))))
    data = [k == 1 ? 0.0 : 10.0^(i + k) for i in 1:6, j in 1:5, k in 1:4]  # 0 and 10³ to 10¹⁰
    fig = plot_slices(data, gp)
    plt = only(filter(p -> p isa GLMakie.VolumeSlices, only(filter(b -> b isa GLMakie.LScene, fig.content)).scene.plots))
    for (is_log, range, scale) in ((true, [1e6, 1e10], log10), (false, [0, 1e10], identity))
        switches(fig)[2].active[] = is_log
        @test collect(plt.colorrange[]) ≈ range && plt.colorscale[] == scale
    end
    # Only "Value under mouse" for material numbers, a constant field and negative values
    @test all(d -> length(switches(plot_slices(d, gp))) == 1, (ones(Int, size(data)), ones(size(data)), -data))
end

@testset "live heat plot" begin
    gp = GridParams(0.01, 0.01, 0.01, 4, 4, 4)
    Qel = [1e5 * l for i in 1:4, j in 1:4, l in 1:4]
    heat_params(phase) = HeatParams([phase, HeatPhase(duration = 5.0)], 2, fill(37.0, 4, 4, 4), fill(1e6, 4, 4, 4), fill(0.5, 4, 4, 4))
    hp = heat_params(HeatPhase(duration = 10.0, rf_factor = 1.0))
    T = @test_logs min_level = Logging.Warn run_heat_simulation(Qel, gp, hp; create_timelapse = true)
    @test T == run_heat_simulation(Qel, gp, hp)
    # A solver error reaches the caller instead of leaving the plot waiting
    @test_throws TaskFailedException run_heat_simulation(Qel, gp, heat_params(HeatPhase(duration = 10.0, rf_factor = ones(3, 3, 3))); create_timelapse = true)
end
