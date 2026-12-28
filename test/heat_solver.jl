@testset "Heat solver" begin
    gp = GridParams(0.01, 0.02, 0.005, 4, 5, 6)
    dims = (gp.nx, gp.ny, gp.nz)

    @testset "stable time step" begin
        VHC, k = 2e6, 0.5
        hp = HeatParams([HeatPhase(duration = 1.0)], 0, fill(37.0, dims), fill(VHC, dims), fill(k, dims))
        dx, dy, dz = gp.lx / gp.nx, gp.ly / gp.ny, gp.lz / gp.nz
        # Interior cells have six neighbours and set the limit
        @test compute_stable_dt(hp, gp) ≈ 0.9 * VHC / (2k * (1 / dx^2 + 1 / dy^2 + 1 / dz^2))
    end

    @testset "uniform source heats uniformly, only while on" begin
        Q, VHC = 3e5, 2e6
        hp = HeatParams([HeatPhase(duration = 2.0, rf_factor = 0.5, Q_extra = 1e5), HeatPhase(duration = 3.0)],
                        0, fill(37.0, dims), fill(VHC, dims), fill(0.5, dims))
        T = @test_logs min_level = Logging.Warn run_heat_simulation(fill(Q, dims), gp, hp)
        @test T ≈ fill(37.0 + (0.5Q + 1e5) * 2.0 / VHC, dims)
    end

    @testset "a source heats tissue without conduction" begin
        hp = HeatParams([HeatPhase(duration = 2.0, rf_factor = 1.0)], 0, fill(37.0, dims), fill(2e6, dims), zeros(dims))
        @test run_heat_simulation(fill(1e5, dims), gp, hp) ≈ fill(37.1, dims)
    end

    @testset "a negative or infinite phase duration is an error" begin
        @test_throws ArgumentError HeatPhase(duration = -1.0)
        @test_throws ArgumentError HeatPhase(duration = Inf)
    end

    @testset "a cell without heat capacity is an error, one with infinite heat capacity keeps its temperature" begin
        solve(VHC) = run_heat_simulation(fill(1e5, dims), gp, HeatParams([HeatPhase(duration = 1.0, rf_factor = 1.0)], 0,
                                         fill(37.0, dims), [n == 1 ? VHC : 2e6 for n in LinearIndices(dims)], fill(0.5, dims)))
        @test_throws "VHC must be above 0" solve(0.0)
        T = solve(Inf)
        @test T[1] == 37 && all(>(37), T[2:end])
    end

    @testset "Qel from another grid is an error" begin
        hp = HeatParams([HeatPhase(duration = 1.0, rf_factor = 1.0)], 0, fill(37.0, dims), fill(2e6, dims), fill(0.5, dims))
        @test_throws DimensionMismatch run_heat_simulation(ones(4, 5, 7), gp, hp)
        @test_throws DimensionMismatch run_heat_simulation(ones(3, 5, 6), gp, hp)
    end

    @testset "insulated boundaries conserve energy, whichever way the problem is turned" begin
        VHC = [1e6 * (1 + (i + 2j + 3l) % 4) for i in 1:4, j in 1:5, l in 1:6]
        k = [0.2 + 0.1 * ((2i + j + l) % 5) for i in 1:4, j in 1:5, l in 1:6]
        Q = [1e5 * ((i * j + l) % 3) for i in 1:4, j in 1:5, l in 1:6]
        no_left_edge = [i > 1 for i in 1:4, j in 1:5, l in 1:6]
        Q_extra = [5e4 * ((i + l) % 2) for i in 1:4, j in 1:5, l in 1:6]
        function solve(p)  # axis m of the turned problem is axis p[m] of the original
            turn(A) = permutedims(A, p)
            hp = HeatParams([HeatPhase(duration = 1.5, rf_factor = 1.0), HeatPhase(duration = 1000.0),
                             HeatPhase(duration = 0.5, rf_factor = turn(no_left_edge), Q_extra = turn(Q_extra))],
                            0, fill(20.0, dims[p]), turn(VHC), turn(k))
            gp_turned = GridParams((gp.lx, gp.ly, gp.lz)[p]..., dims[p]...)
            return @test_logs min_level = Logging.Warn run_heat_simulation(turn(Q), gp_turned, hp)
        end
        T = solve([1, 2, 3])
        @test sum(VHC .* (T .- 20.0)) ≈ sum(Q) * 1.5 + (sum(Q[2:end, :, :]) + sum(Q_extra)) * 0.5 rtol = 1e-10
        for p in ([3, 1, 2], [2, 3, 1])
            @test solve(p) .- 20.0 ≈ permutedims(T, p) .- 20.0
        end
    end

    @testset "cosine mode follows the exact explicit-Euler solution" begin
        # φ is an eigenvector of the insulated difference operator with eigenvalue -Λ, so with Q = S·φ the
        # rise stays a·φ, where a takes explicit Euler steps of VHC·da/dt = S - kΛa
        X, Y, Z = create_coordinate_grids(gp)
        φ = cos.(π .* (X ./ gp.lx .+ 0.5)) .* cos.(π .* (Y ./ gp.ly .+ 0.5)) .* cos.(π .* Z ./ gp.lz)
        Λ = sum(4 / (l / n)^2 * sin(π / (2n))^2 for (l, n) in ((gp.lx, gp.nx), (gp.ly, gp.ny), (gp.lz, gp.nz)))
        S, VHC, k, t = 1e5, 2e6, 0.5, 3.0
        hp = HeatParams([HeatPhase(duration = t, rf_factor = φ)], 0, fill(37.0, dims), fill(VHC, dims), fill(k, dims))
        n = max(20, ceil(Int, t / compute_stable_dt(hp, gp)))
        a = 0.0
        for _ in 1:n
            a += t / n / VHC * (S - k * Λ * a)
        end
        T = @test_logs min_level = Logging.Warn run_heat_simulation(fill(S, dims), gp, hp)
        @test T .- 37.0 ≈ a .* φ
    end

    @testset "super time stepping follows the exact solution in a long phase" begin
        # As above on a finer grid, where t takes about 430 Euler steps; exact in time, a = S/(kΛ)·(1 - exp(-kΛt/VHC))
        gp = GridParams(0.01, 0.02, 0.005, 8, 10, 40)
        X, Y, Z = create_coordinate_grids(gp)
        φ = cos.(π .* (X ./ gp.lx .+ 0.5)) .* cos.(π .* (Y ./ gp.ly .+ 0.5)) .* cos.(π .* Z ./ gp.lz)
        Λ = sum(4 / (l / n)^2 * sin(π / (2n))^2 for (l, n) in ((gp.lx, gp.nx), (gp.ly, gp.ny), (gp.lz, gp.nz)))
        S, VHC, k, t = 1e5, 2e6, 0.5, 12.0  # kΛt/VHC ≈ 1.6, where the error is largest
        hp = HeatParams([HeatPhase(duration = t, rf_factor = φ)], 0, fill(37.0, size(φ)), fill(VHC, size(φ)), fill(k, size(φ)))
        @test t > 400 * compute_stable_dt(hp, gp)  # long enough for several stages per step
        T = run_heat_simulation(fill(S, size(φ)), gp, hp)
        @test T .- 37.0 ≈ S / (k * Λ) * (1 - exp(-k * Λ * t / VHC)) .* φ rtol = 5e-3
    end
end
