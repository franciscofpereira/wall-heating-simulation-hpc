<div align="center">

# Wall Heating Simulation: Python & HPC

**Simulating steady-state heat in 4,571 real floor plans, and taking it from an 8.5-hour NumPy baseline to about an hour with multiprocessing, Numba JIT, CuPy and custom CUDA kernels.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Numba](https://img.shields.io/badge/Numba-00A3E0?style=for-the-badge&logo=numba&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![CuPy](https://img.shields.io/badge/CuPy-4B8BBE?style=for-the-badge)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![LSF](https://img.shields.io/badge/HPC-LSF%20Batch-555555?style=for-the-badge)

*Mini-project for **02613 Python and High-Performance Computing** at the Technical University of Denmark (DTU), spring 2026.*

</div>

---

## The problem

Given the floor plans of thousands of Swiss apartments (from the *Modified Swiss Dwellings* dataset), we want to know how well each one is heated when:

- **inside walls** are kept at **25 °C** (wall heating), and
- **load-bearing walls** are kept at **5 °C** (cold exterior).

Each floor plan is a 512 × 512 grid. The steady-state room temperature is found by solving the **Laplace equation** with the **Jacobi method**: every interior cell is repeatedly replaced by the average of its four neighbours until the largest change falls below a tolerance (`atol = 1e-4`, up to 20,000 iterations):

$$
u^{(k+1)}_{i,j} = \tfrac{1}{4}\left(u^{(k)}_{i-1,j} + u^{(k)}_{i+1,j} + u^{(k)}_{i,j-1} + u^{(k)}_{i,j+1}\right)
$$

For each building we report the mean temperature, its standard deviation, and the percentage of floor area above 18 °C and below 15 °C.

The reference implementation takes about **6.7 s per floor plan**, so the full dataset would need **about 8.5 hours**. The project is about bringing that down.

---

## Results at a glance

| Implementation | Where | Time / floor plan | Est. full dataset (4,571) |
|---|---|---:|---:|
| NumPy reference ([`task2`](task2/)) | CPU, 1 core | ~6.7 s | ~8.5 h |
| CuPy port of the reference ([`task9`](task9/)) | GPU | ~2.4 s | ~3.0 h |
| Numba `@njit` Jacobi ([`task7`](task7/)) | CPU, 1 core | ~2.1 s | ~2.7 h |
| Custom CUDA kernel, Numba ([`task8`](task8/)) | GPU | ~1.1 s | ~1.4 h (**measured: 1 h 16 min** on an A40) |
| Numba + multiprocessing, 4 workers ([`task11`](task11/)) | CPU, 4 cores | ~1.0 s | ~1.3 h |

> Times come from LSF batch jobs on the DTU HPC cluster (10–20 floor plans per run, extrapolated to the full set). Jobs ran on different nodes, so treat the numbers as rough comparisons. In a head-to-head run on the same node, the Numba version was **5.06× faster** than the reference and gave **identical results** (max abs. difference `0.0`).

### Parallel scaling over floor plans (100 buildings)

| Workers | Static scheduling | Speed-up | Dynamic scheduling | Speed-up |
|---:|---:|---:|---:|---:|
| 1  | 1537 s | 1.00× | 1604 s | 1.00× |
| 2  | 843 s  | 1.82× | 776 s  | 2.07× |
| 4  | 417 s  | 3.69× | 406 s  | 3.95× |
| 8  | 380 s  | 4.04× | 249 s  | 6.43× |
| 16 | 210 s  | 7.32× | 241 s  | 6.66× |

```mermaid
xychart-beta
    title "Speed-up vs. number of workers (static scheduling)"
    x-axis "Workers" [1, 2, 4, 8, 16]
    y-axis "Speed-up" 0 --> 16
    line [1, 1.82, 3.69, 4.04, 7.32]
    line [1, 2, 4, 8, 16]
```
<sub>The upper line is ideal linear speed-up.</sub>

Because the number of iterations to converge varies a lot between floor plans, **dynamic scheduling** (`imap_unordered`, one building per task) balances the load better than fixed chunks, especially at 8 workers.

### Profiling insight

Line profiling with `kernprof` ([`task4`](task4/)) showed where the reference spends its time:

| Line | Share of runtime |
|---|---:|
| 4-neighbour stencil average | **54.5 %** |
| Convergence check (`abs().max()` on masked cells) | 20.5 % |
| Masked write-back | 13.1 % |
| Masked gather | 11.7 % |

Nearly half the time goes to boolean-mask indexing, which allocates temporary arrays on every iteration. The Numba and CUDA versions avoid this with a single fused, row-major loop over the grid using two swapped buffers. GPU behaviour was profiled with **NVIDIA Nsight Systems** ([`task10`](task10/)).

---

## What did we find?

All **4,571 buildings** were processed with the CUDA-kernel implementation ([`task12`](task12/)):

<div align="center">
<img src="assets/mean_temperature_histogram.png" alt="Histogram of mean building temperatures" width="600">
</div>

| Statistic | Value |
|---|---:|
| Average mean temperature | **14.71 °C** |
| Average temperature standard deviation | **6.80 °C** |
| Buildings with ≥ 50 % of area above 18 °C | **813** (17.8 %) |
| Buildings with ≥ 50 % of area below 15 °C | **2,460** (53.8 %) |

In short, with this wall-heating setup more than half of the apartments end up mostly cold.

---

## Repository structure

```
.
├── simulate.py            # Reference NumPy Jacobi solver (course-provided baseline)
├── task1/   explore.py    # Load and visualise the raw floor-plan inputs
├── task2/                 # Time the reference solution as a batch job
├── task3/                 # Visualise simulation results for a few buildings
├── task4/                 # Line-by-line profiling with kernprof / line_profiler
├── task5/                 # multiprocessing with static scheduling + Amdahl's-law analysis
├── task6/                 # multiprocessing with dynamic scheduling
├── task7/                 # Jacobi rewritten with Numba @njit (CPU)
├── task8/                 # Custom CUDA kernel with numba.cuda
├── task9/                 # Reference ported to the GPU with CuPy
├── task10/                # GPU profiling with NVIDIA Nsight Systems (nsys)
├── task11/                # Numba JIT + multiprocessing (fastest CPU version)
├── task12/                # Full 4,571-building run + analysis notebook (pandas)
└── assets/                # Figures used in this README
```

Each `taskN/` folder holds its Python scripts, the LSF job script(s) used to run them (`*.sh`), and the raw cluster output in `batch_output/`.

---

## Running it

The code targets the **DTU HPC cluster** (LSF scheduler) and reads the dataset from
`/dtu/projects/02613_2025/data/modified_swiss_dwellings/`, so you need cluster access to run it as is.

```bash
# Activate the course environment
source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

# Run the reference solver interactively on N floor plans
python simulate.py 10

# Or submit one of the batch jobs
cd task7 && bsub < job_numba_timing.sh
```

Every simulation script takes the number of floor plans as its first argument. The parallel versions take the number of workers as the second, e.g. `python task6/simulate_dynamic_scheduling.py 100 8`. Results are printed as CSV:

```
building_id, mean_temp, std_temp, pct_above_18, pct_below_15
10000, 14.0167, 6.3676, 30.9663, 55.4754
```

---

## Key takeaways

- **Profile first.** The bottleneck was memory traffic from masked indexing, not arithmetic.
- **JIT compilation pays off on stencil codes.** A plain double loop in Numba beats vectorised NumPy by 5× because it touches memory once per sweep, in cache-friendly row-major order.
- **Scheduling matters when tasks are uneven.** Dynamic scheduling smooths out the large spread in convergence time between buildings.
- **The GPU isn't automatically faster.** A direct CuPy port is limited by masked-indexing overhead and the per-iteration convergence check, which syncs host and device. A hand-written kernel with a fixed iteration count does much better.

---

<div align="center">

*Group project for DTU course 02613, Python and High-Performance Computing.*

</div>
