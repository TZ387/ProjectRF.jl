module RFSolver

using CUDA
using Ferrite
using LinearAlgebra
using StaticArrays
using ..Config

export solve_rf, calculate_fields

# Contribution κ·Ke·v of cell (i, j, k), with κ its conductivity, and the cell's nodes, x fastest.
# Shared by the CPU and GPU matvec. The closures need their own @inbounds.
@inline function cell_product(v, nodes, κ, Ke, i, j, k)
    ns = ntuple(m -> @inbounds(nodes[i + ((m - 1) & 1), j + ((m - 1) >> 1 & 1), k + ((m - 1) >> 2)]), Val(8))
    return ns, @inbounds(κ[i, j, k]) * (Ke * SVector(map(n -> @inbounds(v[n]), ns)))
end

# Adds every cell's contribution to y. On the CPU, z-layers of equal parity share no nodes,
# so each half runs in parallel; on the GPU, each cell is a thread and adds atomically, to the
# real and imaginary parts separately, as CUDA has no complex atomics.
function add_cells!(y, v, nodes, κ, Ke)
    for parity in 1:2
        Threads.@threads for k in parity:2:size(κ, 3)
            @inbounds for j in axes(κ, 2), i in axes(κ, 1)
                ns, yc = cell_product(v, nodes, κ, Ke, i, j, k)
                for m in 1:8
                    y[ns[m]] += yc[m]
                end
            end
        end
    end
end

add_cells!(y::CuArray, v, nodes, κ, Ke) =
    @cuda threads = 256 blocks = cld(length(κ), 256) add_cells_kernel!(reinterpret(Float64, y), v, nodes, κ, Ke)

# y holds the real and imaginary part of each entry in turn
function add_cells_kernel!(y, v, nodes, κ, Ke)
    c = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if c <= length(κ)
        i, j, k = Tuple(CartesianIndices(κ)[c])
        ns, yc = cell_product(v, nodes, κ, Ke, i, j, k)
        for m in 1:8
            @inbounds CUDA.@atomic y[2ns[m] - 1] += real(yc[m])
            @inbounds CUDA.@atomic y[2ns[m]] += imag(yc[m])
        end
    end
    return
end

# ── Line preconditioner ───────────────────────────────────────────────────────
# Where cells are much thinner along one axis, the coupling along it dominates K. Its tridiagonal
# part along the grid lines of that axis is factored as L·D·Lᵀ, and COCG solves the system of
# L⁻¹·K·L⁻ᵀ for Lᵀ·V, with D as the diagonal preconditioner.

# Overwrites d, the diagonal of K, with D and returns the off-diagonal of L, stored at the first
# node of each pair, with the lines along its second dimension
function factor_lines!(d, κ, fixed, Ke, axis)
    l, step = zero(d), CartesianIndex(ntuple(==(axis), 3))
    for corner in CartesianIndices((0:1, 0:1, 0:1))
        corner[axis] == 0 && (view(l, CartesianIndices(κ) .+ corner) .+= Ke[1, 1 + 2^(axis - 1)] .* κ)
    end
    for I in CartesianIndices(d)[fixed]  # nodes with a given potential are not coupled
        l[I] = 0
        I[axis] > 1 && (l[I - step] = 0)
    end
    for I in CartesianIndices(d)
        iszero(l[I]) && continue
        coupling = l[I]
        l[I] /= d[I]
        d[I + step] -= coupling * l[I]
    end
    return reshape(l, prod(size(d)[1:axis-1]), size(d, axis), :)
end

# v = L⁻¹v (forward) or L⁻ᵀv, on the lines (s, :, q) of v, one for each s. Shared by the CPU and GPU.
@inline function sweep_lines!(v, l, lines, q, forward)
    n = size(l, 2)
    @inbounds for m in 2:n
        i, prev = forward ? (m, m - 1) : (n + 1 - m, n + 2 - m)
        @simd ivdep for s in lines
            v[s, i, q] -= l[s, min(i, prev), q] * v[s, prev, q]
        end
    end
end

function sweep!(v, l, forward)
    v3 = reshape(v, size(l))
    Threads.@threads for (lines, q) in collect(Iterators.product(Iterators.partition(axes(l, 1), 128), axes(l, 3)))
        sweep_lines!(v3, l, lines, q, forward)
    end
    return v
end

function sweep!(v::CuArray, l, forward)
    @cuda threads = 256 blocks = cld(length(l), 256size(l, 2)) sweep_kernel!(reshape(v, size(l)), l, forward)
    return v
end

function sweep_kernel!(v, l, forward)
    c = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if c <= size(l, 1) * size(l, 3)
        s, q = Tuple(CartesianIndices((size(l, 1), size(l, 3)))[c])
        sweep_lines!(v, l, s:s, q, forward)
    end
    return
end

# ── Jacobi-preconditioned COCG ────────────────────────────────────────────────
# COCG is CG for complex symmetric systems: the products uᵀv are not conjugated (van der Vorst
# and Melissen 1990). Stops when ‖r‖ ≤ reltol·‖r₀‖, as IterativeSolvers.cg! did. The vector work
# takes three passes per iteration: threaded loops on the CPU, broadcasts on the GPU.

# Runs f on one chunk of 1:n per thread and returns the chunk results
on_chunks(f, n) = fetch.([Threads.@spawn f(c) for c in Iterators.partition(1:n, cld(n, Threads.nthreads()))])

# u = d_inv .* r .+ β .* u
function cg_direction!(u, r, d_inv, β)
    on_chunks(length(u)) do chunk
        @inbounds for i in chunk
            u[i] = d_inv[i] * r[i] + β * u[i]
        end
    end
end
cg_direction!(u::CuArray, r, d_inv, β) = (u .= d_inv .* r .+ β .* u)

# x += α u and r -= α c; returns ‖r‖² and rᵀ(d_inv .* r)
function cg_step!(x, r, u, c, d_inv, α)
    sums = on_chunks(length(x)) do chunk
        rr, rz = 0.0, zero(eltype(r))
        @inbounds for i in chunk
            x[i] += α * u[i]
            r[i] -= α * c[i]
            rr += abs2(r[i])
            rz += d_inv[i] * r[i]^2
        end
        rr, rz
    end
    return sum(first, sums), sum(last, sums)
end
function cg_step!(x::CuArray, r, u, c, d_inv, α)
    x .+= α .* u
    r .-= α .* c
    return sum(abs2, r), mapreduce((ri, di) -> di * ri^2, +, r, d_inv)
end

# Solves A x = b from the given x, with A applied by matvec!(y, v) and preconditioned by d_inv.
# Overwrites b with the residual r. Returns the number of iterations, the final ‖r‖ and whether
# it converged.
function cocg!(x, matvec!, b, d_inv; reltol, maxiter)
    c = matvec!(similar(x), x)
    r = b .-= c
    u = zero(x)
    rr, ρ = cg_step!(x, r, u, c, d_inv, 0.0)  # sums of the initial residual; x and r unchanged
    tol, ρ_prev, iterations = reltol * sqrt(rr), one(ρ), 0
    while iterations < maxiter && sqrt(rr) > tol
        cg_direction!(u, r, d_inv, ρ / ρ_prev)
        matvec!(c, u)
        α = ρ / (transpose(u) * c)
        ρ_prev = ρ
        rr, ρ = cg_step!(x, r, u, c, d_inv, α)
        iterations += 1
    end
    return iterations, sqrt(rr), sqrt(rr) <= tol
end

# Solves ∇·[(σ + ωε'' − iωε')∇V] = 0 for the complex amplitude V at the nodes, (nx+1, ny+1, nz+1),
# with COCG, preconditioned by the diagonal of K, or along the lines of one axis if the cells are
# much thinner along it. K is never assembled: on the uniform grid each cell's stiffness matrix is
# its complex conductivity κ times one reference matrix.
# With use_gpu = true the COCG iterations run on the GPU; set-up and result stay on the CPU.
function solve_rf(grid, rf_params::Config.RFParams, grid_params::Config.GridParams, boundary_conditions;
                  use_gpu::Bool = false)
    (; lx, ly, lz, nx, ny, nz) = grid_params
    ωε0 = rf_params.ω * Config.epsilon_0
    κ   = complex.(rf_params.sigma .+ ωε0 .* rf_params.epsilon_im, .-ωε0 .* rf_params.epsilon_re)
    size(κ) == (nx, ny, nz) || throw(DimensionMismatch("The RFParams arrays must have the size of the grid, $((nx, ny, nz))"))

    # ── Boundary conditions ─────────────────────────────────────────────────
    V     = zeros(ComplexF64, (nx + 1) * (ny + 1) * (nz + 1))
    fixed = Int[]  # nodes with a given potential
    # Sorted, so that on a node shared by two faces the later name wins
    for (boundary_name, condition) in sort(collect(boundary_conditions); by = first)
        value   = hasmethod(condition, Tuple{Vec{3, Float64}, Float64}) ? x -> condition(x, 0.0) : condition
        n_fixed = length(fixed)
        for (cell, facet) in getfacetset(grid, boundary_name)
            ns     = Ferrite.facets(getcells(grid, cell))[facet]
            values = map(n -> value(get_node_coordinate(grid, n)), ns)
            any(isnothing, values) && continue  # facets where the condition returns nothing stay insulating
            V[collect(ns)] .= values
            append!(fixed, ns)
        end
        length(fixed) > n_fixed || error("The condition on \"$boundary_name\" covers no whole cell face")
    end
    unique!(fixed)

    # ── Ke: stiffness matrix of a cell with unit conductivity ───────────────
    # Tensor products of the 1D stiffness and mass matrices of linear elements, nodes x fastest
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    S, M = [1 -1; -1 1], [2 1; 1 2] / 6
    Ke = SMatrix{8,8}(kron(M, M, S) * dy * dz / dx + kron(M, S, M) * dx * dz / dy + kron(S, M, M) * dx * dy / dz)

    # ── Preconditioner ──────────────────────────────────────────────────────
    d = zeros(ComplexF64, nx + 1, ny + 1, nz + 1)
    for c in 0:1, b in 0:1, a in 0:1  # the diagonal entries of Ke are all equal
        view(d, 1+a:nx+a, 1+b:ny+b, 1+c:nz+c) .+= Ke[1, 1] .* κ
    end
    d[fixed] .= 1
    to_device(A) = use_gpu ? CuArray(A) : A
    h = (dx, dy, dz)
    use_lines = count(<(2minimum(h)), h) == 1  # cells at least twice as thin along one axis as along the others
    l, w = use_lines ? to_device.((factor_lines!(d, κ, fixed, Ke, argmin(h)), similar(V))) : (nothing, nothing)
    d_inv = map!(x -> iszero(x) ? x : 1 / x, d, d)  # nodes inside a perfect insulator (κ = 0) stay at 0 V

    # ── Matrix-free matvec y = K v, or y = L⁻¹·K·L⁻ᵀ v with lines ───────────
    nodes = LinearIndices(d)
    κ_dev, fixed_dev = to_device(κ), to_device(fixed)

    function matvec!(y, v)
        use_lines && (v = sweep!(copyto!(w, v), l, false))
        fill!(y, 0.0)
        add_cells!(y, v, nodes, κ_dev, Ke)
        view(y, fixed_dev) .= view(v, fixed_dev)  # identity rows
        use_lines && sweep!(y, l, true)
        return y
    end

    # ── Solve, from V = 0 at the free nodes ─────────────────────────────────
    V = to_device(V)
    iterations, residual, converged = cocg!(V, matvec!, copy(V), to_device(vec(d_inv));
                                            reltol = 1e-8, maxiter = 10_000)
    use_lines && sweep!(V, l, false)  # from Lᵀ·V to V
    if converged
        @info "COCG converged in $iterations iterations"
    else
        @warn "COCG did not converge after $iterations iterations (residual=$residual)"
    end

    return reshape(Array(V), nx + 1, ny + 1, nz + 1)
end

# E = -∇V [V/m] in every cell from the nodal potential V (nx+1, ny+1, nz+1). Returns Q_el, E_mag
# and E_vec. E_vec, with shape (3, nx, ny, nz), is the cell's mean field: for trilinear elements,
# the mean difference along its four parallel edges. E_mag is the root mean square of |E| over the
# cell, with |E|² = |Ex|² + |Ey|² + |Ez|² as E is complex, so Q_el = ½(σ + ωε'')E_mag² [W/m³] is
# the cell's mean power density and adds up to the power the electrodes deliver. The displacement
# current ωε' deposits no heat.
function calculate_fields(V, rf_params::Config.RFParams, grid_params)
    nx, ny, nz = size(V) .- 1
    dx, dy, dz = grid_params.lx / nx, grid_params.ly / ny, grid_params.lz / nz
    E_vec, E_mag = similar(V, 3, nx, ny, nz), zeros(nx, ny, nz)
    Threads.@threads for k in 1:nz
        for j in 1:ny, i in 1:nx
            v = SArray{Tuple{2,2,2}}(@view V[i:i+1, j:j+1, k:k+1])
            # Potential drops along the four parallel edges in each direction
            Dx, Dy, Dz = v[1, :, :] - v[2, :, :], v[:, 1, :] - v[:, 2, :], v[:, :, 1] - v[:, :, 2]
            E_vec[:, i, j, k] = SVector(sum(Dx) / 4dx, sum(Dy) / 4dy, sum(Dz) / 4dz)
            E_mag[i, j, k] = sqrt(mean_abs2(Dx) / dx^2 + mean_abs2(Dy) / dy^2 + mean_abs2(Dz) / dz^2)
        end
    end
    Q_el = 0.5 .* (rf_params.sigma .+ rf_params.ω * Config.epsilon_0 .* rf_params.epsilon_im) .* E_mag .^ 2
    return Q_el, E_mag, E_vec
end

# Mean of |f|² over a rectangle on which f is bilinear, from its corner values d, a 2×2 matrix:
# |mean of f|² plus its variance
mean_abs2(d) = abs2(sum(d)) / 16 + abs2(d[1] - d[2] - d[3] + d[4]) / 144 +
               (abs2(d[1] - d[2] + d[3] - d[4]) + abs2(d[1] + d[2] - d[3] - d[4])) / 48

end # module RFSolver
