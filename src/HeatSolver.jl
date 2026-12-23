# HeatSolver.jl
#
# Explicit finite-difference solver for VHC · ∂T/∂t = ∇·(k∇T) + Q with insulated boundaries
# (README, Section 1.2).
#
# During the live plot the solver runs inside a Threads.@spawn task, where Threads.@threads
# deadlocks, so heat_step! spawns one task per chunk of z-slices instead. With use_gpu = true
# the arrays move to the GPU and every cell is updated in its own GPU thread.

module HeatSolver

using CUDA
using ..Config

export compute_stable_dt

# ── Helpers ───────────────────────────────────────────────────────────────────

@inline function harmonic_mean(a::Float64, b::Float64)
    s = a + b
    s == 0.0 && return 0.0
    return 2.0 * a * b / s
end

# Conductivity of the faces between neighbouring cells along x, y and z
# (harmonic mean of the two cells), divided by the squared grid spacing.
function face_conductances(k, grid_params)
    dx = grid_params.lx / grid_params.nx
    dy = grid_params.ly / grid_params.ny
    dz = grid_params.lz / grid_params.nz
    @views return harmonic_mean.(k[1:end-1, :, :], k[2:end, :, :]) ./ dx^2,
                  harmonic_mean.(k[:, 1:end-1, :], k[:, 2:end, :]) ./ dy^2,
                  harmonic_mean.(k[:, :, 1:end-1], k[:, :, 2:end]) ./ dz^2
end

# Temperature of cell (i, j, l) after one explicit Euler step:  T + c·(∇·(k∇T) + Q),  c = Δt/VHC.
# Shared by the CPU loop and the GPU kernel.
Base.@propagate_inbounds function stepped_temperature(T, Q, c, kx, ky, kz, i, j, l)
    nx, ny, nz = size(T)
    Tc   = T[i, j, l]
    flux = Q[i, j, l]
    i < nx && (flux += kx[i, j, l]   * (T[i+1, j, l] - Tc))
    i > 1  && (flux += kx[i-1, j, l] * (T[i-1, j, l] - Tc))
    j < ny && (flux += ky[i, j, l]   * (T[i, j+1, l] - Tc))
    j > 1  && (flux += ky[i, j-1, l] * (T[i, j-1, l] - Tc))
    l < nz && (flux += kz[i, j, l]   * (T[i, j, l+1] - Tc))
    l > 1  && (flux += kz[i, j, l-1] * (T[i, j, l-1] - Tc))
    return Tc + c[i, j, l] * flux
end

# One step on the z-slices ls. Extracted so it can be called from any task without nesting @threads.
function _step_slices!(Tn, T, Q, c, kx, ky, kz, ls)
    nx, ny, _ = size(T)
    @inbounds for l in ls, j in 1:ny, i in 1:nx
        Tn[i, j, l] = stepped_temperature(T, Q, c, kx, ky, kz, i, j, l)
    end
end

function heat_kernel!(Tn, T, Q, c, kx, ky, kz)
    n = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if n <= length(T)
        i, j, l = Tuple(CartesianIndices(T)[n])
        @inbounds Tn[i, j, l] = stepped_temperature(T, Q, c, kx, ky, kz, i, j, l)
    end
    return
end

# ── Stability ─────────────────────────────────────────────────────────────────

"""
    compute_stable_dt(heat_params, grid_params; safety=0.9) -> Float64

Return `safety` times the largest explicit-Euler Δt that cannot overshoot: the
minimum over all cells of VHC divided by the sum of the cell's face conductances.
"""
compute_stable_dt(heat_params::Config.HeatParams, grid_params::Config.GridParams; safety::Float64 = 0.9) =
    compute_stable_dt(heat_params.VHC, face_conductances(heat_params.k, grid_params)...; safety)

function compute_stable_dt(VHC, kx, ky, kz; safety::Float64 = 0.9)
    S = zeros(size(VHC))
    @views begin
        S[1:end-1, :, :] .+= kx;  S[2:end, :, :] .+= kx
        S[:, 1:end-1, :] .+= ky;  S[:, 2:end, :] .+= ky
        S[:, :, 1:end-1] .+= kz;  S[:, :, 2:end] .+= kz
    end
    return safety * minimum(VHC ./ S)
end

# ── Parallel kernel (CPU) ─────────────────────────────────────────────────────
# One task per chunk of z-slices; each writes its own slices of Tn, so no locks are needed.

function heat_step!(Tn, T, Q, c, kx, ky, kz)
    nz = size(T, 3)
    @sync for ls in Iterators.partition(1:nz, cld(nz, Threads.nthreads()))
        Threads.@spawn _step_slices!(Tn, T, Q, c, kx, ky, kz, ls)
    end
end

heat_step!(Tn::CuArray, T, Q, c, kx, ky, kz) =
    @cuda threads = 256 blocks = cld(length(T), 256) heat_kernel!(Tn, T, Q, c, kx, ky, kz)

# ── Schedule solver ───────────────────────────────────────────────────────────

# Runs every phase of the schedule in turn, with rf_factor·Qel + Q_extra as the source, and returns
# the final temperature as a CPU array. update_cb(T, t, label), if given, is called n_update times
# per phase, with T on the device it was computed on.
function solve_heat_schedule(Qel, heat_params, grid_params; update_cb = nothing, use_gpu = false)
    (; schedule, n_update, T_initial, VHC, k) = heat_params
    dims = (grid_params.nx, grid_params.ny, grid_params.nz)
    all(A -> size(A) == dims, (Qel, T_initial, VHC, k)) ||
        throw(DimensionMismatch("Qel, T_initial, VHC and k must have the size of the grid, $dims"))

    to_device(A) = use_gpu ? CuArray(A) : A
    kx, ky, kz = face_conductances(k, grid_params)
    Δt_max     = compute_stable_dt(VHC, kx, ky, kz)
    kx, ky, kz = to_device.((kx, ky, kz))
    T  = to_device(copy(T_initial))
    Tn = similar(T)
    t_start = 0.0

    for (phase_idx, phase) in enumerate(schedule)
        Q         = phase.rf_factor .* Qel .+ phase.Q_extra
        label     = iszero(Q) ? "cooling" : "heating"
        num_steps = max(1, ceil(Int, phase.duration / Δt_max))  # Δt_max is infinite without conduction
        Δt        = phase.duration / num_steps
        @info "Phase $phase_idx/$(length(schedule)): $label for $(phase.duration) s in $num_steps steps " *
              "of $(round(Δt; sigdigits=4)) s on $(use_gpu ? "the GPU" : "$(Threads.nthreads()) CPU threads")"

        Q, c = to_device.((Q, Δt ./ VHC))
        update_steps = Set(round(Int, i * num_steps / n_update) for i in 1:n_update)
        for step in 1:num_steps
            heat_step!(Tn, T, Q, c, kx, ky, kz)
            T, Tn = Tn, T
            update_cb !== nothing && step in update_steps && update_cb(T, t_start + step * Δt, label)
        end

        t_start += phase.duration
        @info "Phase $phase_idx complete.  Peak T = $(round(maximum(T); digits=2)) °C"
    end

    return Array(T)
end

end # module HeatSolver
