module ProjectRF

using GLMakie
using PrecompileTools: @compile_workload

include("Config.jl")
include("GridSetup.jl")
include("RFSolver.jl")
include("HeatSolver.jl")
include("Plotting.jl")
include("Timelapse.jl")
include("RunSimulation.jl")
include("SimulationIO.jl")

using .Config
using .GridSetup
using .RFSolver
using .HeatSolver
using .Timelapse
using .Plotting
using .RunSimulation
using .SimulationIO

export GridParams, RFParams, HeatPhase, HeatParams, setup_material_properties, create_coordinate_grids
export setup_grid
export solve_rf, calculate_fields
export compute_stable_dt
export run_heat_timelapse
export plot_slices, plot_field_directions, plot_graphs
export run_simulation, run_heat_simulation
export save_simulation, load_simulation

# Runs a small simulation with its plots while the package is precompiled, so that they do not have
# to be compiled in every Julia session
@compile_workload Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
    GLMakie.activate!(visible = false)
    n = (4, 4, 4)
    gp = GridParams(0.01, 0.01, 0.01, n...)
    rf = RFParams(fill(0.3, n), fill(80.0, n), zeros(n), 1e6)
    bc = Dict("top" => (x, t) -> x[1] >= 0 ? 10.0 : nothing, "bottom" => (x, t) -> 0.0)
    _, Qel, E_mag, E_vec, V = run_simulation(gp, rf, bc)
    plot_graphs(ones(Int, n), gp, Qel, E_mag, E_vec, V)
    fig = plot_slices(Qel, gp)
    display(GLMakie.Screen(), fig)
    first(contents(fig[3, 1][1, 1])).active[] = true  # the switch "Value under mouse"
    events(fig).mouseposition[] = (300, 420)
    sleep(1)  # lets the tooltip appear
    hp = HeatParams([HeatPhase(duration = 1.0, rf_factor = 1.0)], 1, fill(37.0, n), fill(4e6, n), fill(0.5, n))
    run_heat_simulation(Qel, gp, hp; create_timelapse = true)
    GLMakie.closeall()
end

end