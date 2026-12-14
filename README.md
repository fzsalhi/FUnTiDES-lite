# FUnTiDES: Fast Unstructured Time Dynamic Equation Solver

**FUnTiDES** is a collection of simplified codes that represent real scientific applications. It serves as a standard tool for evaluating and comparing the performance of various high-performance computing (HPC) systems, particularly those used for scientific simulations.

## Travaux pratiques

- [TP1 : sorties et analyses ad-hoc](tp1/README.md).
- [TP2 : analyses in situ et comparaison des workflows](tp2/README.md).
- [TP3 : visualisation et cartes cumulées](tp3/benchmarks/README.md).
- [Protocole de quantification et sorties pilotées](tp3/MESURES_P2.md).
- [Rapport](rapport.pdf), [source LaTeX](rapport/rapport.tex).

---

## Included Applications

The current implementation includes two proxy applications for solving the 2nd-order acoustic wave equation in 2D and 3D:

- **SEM (Spectral Element Method)**
  A benchmark designed to simulate wave propagation using SEM, a Galerkin-based finite element method for solving partial differential equations (PDEs).

- **FD (Finite Difference Method)**
  A benchmark that uses finite-difference stencil operators to simulate wave propagation and solve PDEs.

A key feature of these proxy applications is their adaptability to different programming models and HPC architectures. They are also easy to build and run, making them accessible to both researchers and developers.

---

## Supported Programming Models

The SEM proxy currently supports:

- [Kokkos](https://kokkos.github.io/kokkos-core-wiki/) — for performance portability

> **Note**: Kokkos is included as a Git submodule and will be compiled automatically when enabled.

---

## Supported Data Containers

The current SEM proxy supports the following data container:

- `Kokkos::View` for the CPU and CUDA configurations used in the TPs.

---

## Quick Start: Build and Run

### Step 1: Compile and Install

```sh
cmake -S . -B build-openmp -DCMAKE_BUILD_TYPE=Release \
  -DUSE_KOKKOS=ON -DUSE_VECTOR=OFF -DENABLE_CUDA=OFF \
  -DCOMPILE_FD=OFF -DSEMPROXY_ENABLE_CUFFT=OFF
cmake --build build-openmp --target semproxy -j 4
```

This command builds SEM with the Kokkos OpenMP backend used in the experiments.
CUDA configuration and benchmark commands are documented in the TP directories.

### Step 2: Run Examples

```sh
# Run SEM simulation with 50 x 50 x 50 elements
./build-openmp/bin/semproxy \
    --order 3 \
    --ex 50 --ey 50 --ez 50 \
    --lx 2000 --ly 2000 --lz 2000 \
    --implem makutu --mesh cartesian --method sem \
    --auto-dt --timemax 1.0 \
    --is-snapshots \
    --snap-time-interval 10 \
    --snap-folder results/snapshots_bin \
    --snap-format bin
```

---

## CMake Options

The following options can be used to configure your build:

| Option                 | Description                                                                 |
|------------------------|-----------------------------------------------------------------------------|
| `COMPILE_FD`           | Enable compilation of the FD proxy (default: ON)                            |
| `COMPILE_SEM`          | Enable compilation of the SEM proxy (default: ON)                           |
| `ENABLE_CUDA`          | Enable CUDA backend (used by Kokkos)                                        |
| `ENABLE_PYWRAP`        | Enable Python bindings via pybind11 (experimental)                          |
| `USE_KOKKOS`           | Enable the Kokkos CPU/OpenMP or CUDA configuration           |
| `USE_VECTOR`           | Legacy vector containers; disabled in the TP configurations|

---

