# ProjectRF

ProjectRF simulates radiofrequency (RF) heating of biological tissue in 3D.

In RF treatments, for example for skin tightening or for reducing subcutaneous fat [5], an electrode on the skin applies an alternating voltage of around 1 MHz. The current flows through the tissue to a return electrode and heats it on the way. Skin, fat and muscle conduct the current differently, so they do not heat equally. ProjectRF computes where the heat is deposited and how the temperature of the tissue changes during a treatment.

![Three cross-sections of the same tissue: the set-up with the current paths, the heat deposited by the RF current, and the temperature after 20 s](docs/overview.png)

*A round electrode, 20 mm across, at 50 V on 2 mm of skin, 10 mm of fat and muscle, with a return electrode under the muscle at 30 mm depth and the material properties of the examples; a cross-section through the centre of the electrode. The current spreads from the electrode to the return electrode (left). Fat conducts poorly, so the same current deposits about ten times more heat in it than in the skin above (middle). After 20 s the fat under the electrode is the warmest layer, apart from hot spots in the skin at the edge of the electrode (right).*

## What it does

You describe the problem in a short Julia script, such as those in `Examples/`:

- **Tissue**: a box divided into a uniform 3D grid of cells, each assigned a material with its electrical conductivity, permittivity, volumetric heat capacity and thermal conductivity.
- **Electrodes**: the potential on the faces of the box, as a function of position; the rest of the faces is insulating.
- **Treatment**: a schedule of heating and cooling phases.

ProjectRF then works in two steps:

1. **RF simulation** (`run_simulation`): solves for the electric potential in the tissue, and from it the electric field and the heat it deposits, `Qel` [W/m³].
2. **Heat simulation** (`run_heat_simulation`): uses `Qel` as the heat source and computes the temperature over time, optionally with a live plot.

The results can be shown as interactive 3D slice plots and saved to HDF5 files. Both steps run on the CPU, in parallel when Julia is started with several threads, or on an NVIDIA GPU.

The model has no blood perfusion, the tissue properties do not change with temperature, and the outer faces of the box are thermally insulated (Section 1.2).

## Requirements

- [Julia](https://julialang.org/) ≥ 1.12
- Optional: an NVIDIA GPU with a current driver, for `use_gpu = true`

## Installation

1. Download the code and enter its folder:

   ```
   git clone https://github.com/TZ387/ProjectRF.jl.git
   cd ProjectRF.jl
   ```

2. Start Julia in this folder, either normally with `julia`, or with `julia --threads auto` to use all CPU threads ([Enabling multiple threads](#enabling-multiple-threads)).

3. Install the dependencies listed in `Project.toml`; the first time, this takes several minutes:

   ```julia
   using Pkg
   Pkg.activate(".")
   Pkg.instantiate()
   ```

Now you can run the examples in `Examples/` and modify them:

```julia
include("Examples/Example1.jl")
```

In later sessions `Pkg.instantiate()` is not needed: start Julia in this folder, run `using Pkg` and `Pkg.activate(".")`, and then an example. The Julia extension for VS Code activates the folder by itself when you open it.

## 1. Theoretical basis

### 1.1 RF electric field

The RF heating procedure uses two or more electrodes to apply alternating electrical current to tissue — one electrode applies an alternating electrical potential, while the other acts as an electrical ground.

At typical RF heating frequencies of around 1 MHz the field in the tissue can be treated as quasi-static [1], and the governing equation for the electric potential is:

$$\nabla \cdot [(\sigma - i\omega\epsilon)\nabla V]=0$$

With $\epsilon = \epsilon' + i\epsilon''$ this is:

$$\nabla \cdot [(\sigma + \omega\epsilon'' - i\omega\epsilon')\nabla V]=0$$

where $\sigma + \omega\epsilon''$ carries the conduction current and dielectric loss, and $\omega\epsilon'$ the displacement current. The displacement current is not neglected: in tissue at MHz frequencies it is a fraction of the conduction current, and in insulators, such as a dielectric layer between electrode and skin (`Example7_PVC.jl`, `Example8_teflon.jl`), it dominates and makes the layer act as a capacitor. Reference [2] shows that the quasi-static approximation holds up to the MHz range, and that neglecting $\epsilon'$ would be the larger source of error.

Here, $\sigma$ [S/m] is electrical conductivity, $\omega = 2\pi f$ [rad/s] is the angular frequency, $V$ [V] is the electric potential, and $\epsilon$ [F/m] is the electrical permittivity of the material.

$V$ is therefore a complex amplitude (phasor): the potential at time $t$ is $\mathrm{Re}[V e^{-i\omega t}]$, so $|V|$ is its amplitude and $\arg V$ its phase. The same holds for $\mathbf{E}$.

Note that $\epsilon$ is the product of the vacuum permittivity $\epsilon_0 \approx 8.85 \times 10^{-12}$ F/m and the relative permittivity $\epsilon_r$:

$$D = \epsilon E = \epsilon_0 \epsilon_r E$$

The code takes relative permittivities: `epsilon_re` is $\epsilon'/\epsilon_0$ and `epsilon_im` is $\epsilon''/\epsilon_0$.

Tissue conductivities and relative permittivities at a given frequency can be looked up in [3]. The conductivity listed there already includes the dielectric loss $\omega\epsilon''$, so use it as `sigma` with `epsilon_im = 0`, and the listed relative permittivity as `epsilon_re`, as the examples do.

Once $V$ is known, the electric field is $\mathbf{E} = -\nabla V$ [V/m], and the power density (volumetric heat source) deposited in the tissue by conduction and dielectric losses is:

$$Q_{el} = \frac{1}{2} (\sigma + \omega\epsilon'') |\mathbf{E}|^2 \quad \text{[W/m}^3\text{]}, \qquad |\mathbf{E}|^2 = |E_x|^2 + |E_y|^2 + |E_z|^2$$

The displacement current deposits no heat; $\epsilon'$ only changes how the field is distributed. $V$ and $\mathbf{E}$ are peak amplitudes, so $|\mathbf{E}|$ is $\sqrt{2}$ times the RMS field; with RMS values the factor $\frac{1}{2}$ drops out.

The potential is computed with linear finite elements on a uniform hexahedral grid, using a matrix-free COCG solver [6], the variant of the conjugate gradient method for complex symmetric systems. When the cells are at least twice as thin along one axis (x, y or z) as along both others, the solver is preconditioned along the grid lines of that axis and needs far fewer iterations; otherwise it is preconditioned by the diagonal of the matrix. $Q_{el}$ of a cell is the mean of the power density over the cell, which is exact for these elements, so the $Q_{el}$ of all cells adds up to the power the electrodes deliver.

### 1.2 Heat equation

The temperature field $T$ is evolved using the classic heat equation, with $Q_{el}$ and any additional heating as the volumetric source $Q$. This is the bioheat equation used in [4] without the blood-perfusion term:

$$\text{VHC}(\mathbf{x})\, \frac{\partial T}{\partial t} = \nabla \cdot [k(\mathbf{x})\, \nabla T] + Q(\mathbf{x},t)$$

where VHC $= \rho c$ [J/(m³·K)] is the volumetric heat capacity and $k$ [W/(m·K)] is the thermal conductivity, both spatially varying according to the tissue geometry. The examples take the thermal properties of the tissues from [5] and of the coupling gel from [7]. All outer boundaries are insulated (zero heat flux).

The simulation follows an arbitrary **heating schedule** — an ordered list of phases, for example:

```julia
schedule = [
    HeatPhase(duration = 30.0, rf_factor = 0.5),                 # half RF power
    HeatPhase(duration = 60.0),                                  # cooling
    HeatPhase(duration = 15.0, rf_factor = 1.0, Q_extra = 2e4),  # full RF power plus 20 kW/m³
]
```

During each phase $Q$ = `rf_factor` · $Q_{el}$ + `Q_extra`. Both are numbers or `(nx, ny, nz)` arrays with one value per cell, and are 0 when left out; `Q_extra` is in W/m³. As $Q_{el} \propto |V|^2$, an `rf_factor` of 0.5 is the heating with all electrode voltages scaled by $1/\sqrt{2}$. A per-cell `rf_factor` has no physical counterpart, as the electrodes set the field everywhere, but it can, for example, switch off the heating near one edge.

The equation is solved with finite differences and explicit time stepping. An explicit Euler step $\Delta t$ must satisfy the stability criterion:

$$\Delta t \leq \frac{\text{VHC}}{\sum_{f} k_f / \Delta_f^2}$$

evaluated over all cells, with a safety factor of 0.9. The sum runs over the faces of a cell, $k_f$ is the harmonic mean of the conductivities of the two cells sharing face $f$, and $\Delta_f$ is the grid spacing across it.

To need fewer steps, the solver uses super time stepping (RKL1 [8]): a step of $s$ stages, each as costly as an Euler step, covers $s(s+1)/2$ Euler steps. Each phase starts with Euler steps, and the steps then grow with the time since its start, to at most 1/20 of it. Each phase takes at least 20 Euler steps, however short it is. At the end of a phase, the error of the time stepping is below about 0.5 % of the temperature change, or 2 % in phases of fewer than 60 Euler steps.

### 1.3 Parallelisation

The heat update kernel is parallelised (when Julia runs with several threads, see [Enabling multiple threads](#enabling-multiple-threads)) by partitioning the grid's z-dimension into chunks, one per Julia thread. The thread count is printed at the start of each phase.

The RF solver's matrix-vector product is parallelised over alternating z-layers, the preconditioner over the grid lines, and the COCG vector updates over chunks of the vectors; all three use all Julia threads.

With `use_gpu = true` (see Usage) the heat update and the COCG iterations of the RF solve run on an NVIDIA GPU through [CUDA.jl](https://cuda.juliagpu.org/), in double precision like the CPU code, with one GPU thread per cell in the heat update and the matrix-vector product, and one per grid line in the preconditioner. On an RTX 2060 SUPER compared with eight CPU threads, the heat simulation on Example 1's grid is about ten times faster, and `run_simulation` on Example 6's grid about six times. The first GPU run in a Julia session takes about 15 s longer, while CUDA starts and compiles the kernels.

## 2. Usage

The scripts in `Examples/` are complete set-ups meant to be copied and changed; `Example1.jl` runs the whole workflow, and `Example6_Franco.jl` uses the electrode potential of [5]. Each example has a `use_gpu` flag at the start of `main` (Section 1.3).

The workflow consists of two steps that can be run independently.

### Step 1 — RF simulation

Run `run_simulation` to obtain the electric field results and the heat source `Qel`:

```julia
grid, Qel, E_mag, E_vec, V = run_simulation(grid_params, rf_params, boundary_conditions)
```

`boundary_conditions` assigns a potential to faces of the domain (`"top"`, `"bottom"`, `"left"`, `"right"`, `"front"`, `"back"`); faces that are not listed, and parts of a face where the function returns `nothing`, are insulating. A cell face on the boundary takes the potential only if the function gives a value at all four of its corners, so an electrode must cover at least one whole cell face. A node shared by two faces takes the potential of the face whose name comes later alphabetically, so `"top"` takes precedence over all other faces. Each entry is a function of the position `x`, which is centred in x and y and runs in z, the depth into the tissue, from 0 at the `"top"` face to `lz` at the `"bottom"` face:

```julia
boundary_conditions = Dict(
    "top"    => (x, t) -> 10.0,   # electrode at 10 V
    "bottom" => (x, t) -> 0.0,    # ground
)
```

The second argument `t` is always 0 and can be left out: the potentials are amplitudes of an alternating voltage, not its values over time. To shift the phase of an electrode, return a complex number, such as `10 * cis(π/2)` for 10 V a quarter of a period later.

`Qel` and `E_mag` are cell arrays of size `(nx, ny, nz)`, `E_vec` is `(3, nx, ny, nz)`, and `V` is the potential at the grid nodes, `(nx+1, ny+1, nz+1)`. `E_mag` is the root mean square of $|\mathbf{E}|$ over each cell, so that `Qel` = ½(σ + ωε'')`E_mag`², and `E_vec` is the mean field of each cell. `V` and `E_vec` are complex amplitudes (Section 1.1): `abs.(V)` is the amplitude of the potential and `angle.(V)` its phase. `plot_graphs` shows $|V|$, and in each cell the direction of the field at the instant it is strongest there. In the slice plots, the mouse over a slice shows the position and value of the data point under it, unless "Value under mouse" is switched off. "Log scale" switches to a log colour scale, which shows the weak field far from the electrodes; it spans at most four orders of magnitude below the maximum, and smaller values get the lowest colour. The live heat plot has neither switch.

Pass `use_gpu = true` to solve on an NVIDIA GPU (Section 1.3); the results are returned as ordinary arrays either way.

If the solver has not converged after 10,000 iterations, it stops with the warning `COCG did not converge` and still returns its last result, which should not be trusted. This can happen when the cells are much thinner along two axes than along the third; choose the numbers of cells so that the cells are less elongated.

### Step 2 — Heat simulation

Pass `Qel` to `run_heat_simulation` to evolve the temperature field:

```julia
T_final = run_heat_simulation(Qel, grid_params, heat_params)
```

`heat_params = HeatParams(schedule, n_update, T_initial, VHC, k)` holds the schedule (Section 1.2), the number of live-plot refreshes per phase, the initial temperature, and the volumetric heat capacity and thermal conductivity of each cell; `Example1.jl` sets each of them.

Set `create_timelapse = true` to display a live-updating cross-section plot of the temperature field as the simulation runs:

```julia
T_final = run_heat_simulation(Qel, grid_params, heat_params; create_timelapse = true)
```

The plot refreshes `n_update` times per schedule phase. The colour scale is updated automatically to the current field range at each refresh, unless `T_plot_min` and `T_plot_max` are set in `HeatParams`.

Set `use_gpu = true` to run the time stepping on an NVIDIA GPU (Section 1.3); it works with or without the live plot.

### Saving plots

To save the plots, pass a path prefix to `plot_graphs`; this writes `Images/Example6_Franco_a.png` to `Images/Example6_Franco_e.png`:

```julia
plot_graphs(material_indices, grid_params, Qel, E_mag, E_vec, V, "Images/Example6_Franco")
```

### HDF5 Data Handling

Simulation results can be stored in `.h5` files with `save_simulation` and read back with `load_simulation`, for example to run the heat simulation later without repeating the RF solve:

```julia
save_simulation("Example1.h5", grid_params, material_indices; Qel=Qel, E_mag=E_mag, V=V)
grid_params, material_indices, data = load_simulation("Example1.h5")   # data.Qel, data.E_mag, data.V
```

Complex arrays such as `V` are stored as their real and imaginary parts. The files can be inspected with [HDFView](https://www.hdfgroup.org/download-hdfview/).

### Enabling multiple threads

By default Julia starts with a single thread, so the parallel kernels described in Section 1.3 have no effect. To enable them, Julia must be launched with multiple threads.

**VS Code** — nothing to do: the repository's `.vscode/settings.json` starts the Julia extension's REPL with `--threads auto`.

**Command line / other environments** — to use all threads in one session, start Julia with the flag:

```bash
julia --threads auto
```

To use them in every session, set the environment variable once for your user account. It takes effect in newly opened terminals:

```text
echo 'export JULIA_NUM_THREADS=auto' >> ~/.bashrc                            # Linux; ~/.zshrc on macOS
[Environment]::SetEnvironmentVariable("JULIA_NUM_THREADS", "auto", "User")   # Windows PowerShell
```

You can confirm the thread count inside Julia with `Threads.nthreads()`.

## 3. Literature

[1] D. Andreuccetti and N. Zoppetti, "Quasi-Static Electromagnetic Dosimetry: From Basic Principles to Examples of Applications", *Int. J. Occup. Saf. Ergon.* 12(2), 201–215 (2006). [doi:10.1080/10803548.2006.11076682](https://doi.org/10.1080/10803548.2006.11076682)

[2] G. Gaugain, L. Quéguiner, M. Bikson, R. Sauleau, M. Zhadobov, J. Modolo and D. Nikolayev, "Quasi-static approximation error of electric field analysis for transcranial current stimulation", *J. Neural Eng.* 20, 016027 (2023). [doi:10.1088/1741-2552/acb14d](https://doi.org/10.1088/1741-2552/acb14d)

[3] D. Andreuccetti, R. Fossi and C. Petrucci, "An Internet resource for the calculation of the dielectric properties of body tissues in the frequency range 10 Hz – 100 GHz", IFAC-CNR, Florence (1997). Based on data published by C. Gabriel et al. in 1996. <http://niremf.ifac.cnr.it/tissprop/>

[4] M. Milanic, B. Tasic Muc, N. Lukac and M. Lukac, "Numerical Study of Hyper‐Thermic Laser Lipolysis With 1,064 nm Nd:YAG Laser in Human Subjects", *Lasers Surg. Med.* 51(10), 897–909 (2019). [doi:10.1002/lsm.23124](https://doi.org/10.1002/lsm.23124)

[5] W. Franco, A. Kothare, S. J. Ronan, R. C. Grekin and T. H. McCalmont, "Hyperthermic Injury to Adipocyte Cells by Selective Heating of Subcutaneous Fat With a Novel Radiofrequency Device: Feasibility Studies", *Lasers Surg. Med.* 42, 361–370 (2010). [doi:10.1002/lsm.20925](https://doi.org/10.1002/lsm.20925)

[6] H. A. van der Vorst and J. B. M. Melissen, "A Petrov–Galerkin type method for solving $Ax = b$, where $A$ is symmetric complex", *IEEE Trans. Magn.* 26(2), 706–708 (1990). [doi:10.1109/20.106415](https://doi.org/10.1109/20.106415)

[7] Y. Ma, N. Wang, K. Li, H. Liang, J. Bai and X. Ji, "Effect of geometric parameters of electrodes on skin heating for the design of non-ablative radiofrequency device", *Skin Res. Technol.* 29, e13472 (2023). [doi:10.1111/srt.13472](https://doi.org/10.1111/srt.13472)

[8] C. D. Meyer, D. S. Balsara and T. D. Aslam, "A stabilized Runge–Kutta–Legendre method for explicit super-time-stepping of parabolic and mixed equations", *J. Comput. Phys.* 257, 594–626 (2014). [doi:10.1016/j.jcp.2013.08.021](https://doi.org/10.1016/j.jcp.2013.08.021)
