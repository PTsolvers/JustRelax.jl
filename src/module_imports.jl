# `using` and `import` statements shared by the CPU and GPU `JustRelax2D`/`JustRelax3D` modules
using JustPIC
using CellArraysIndexing: @index
using StaticArrays
using CellArrays
using ImplicitGlobalGrid
using GeoParams, LinearAlgebra, Printf
using Statistics
using MPI

import JustRelax: IGG, BackendTrait, CPUBackendTrait, backend, CPUBackend, Geometry
import JustRelax:
    AbstractBoundaryConditions,
    TemperatureBoundaryConditions,
    AbstractFlowBoundaryConditions,
    DisplacementBoundaryConditions,
    VelocityBoundaryConditions,
    apply_dirichlet,
    apply_dirichlet!,
    isdirichlet,
    periodic_dims,
    flow_bcs_of,
    check_periodic_bcs,
    check_velocity_dirichlet,
    velocity_dirichlet,
    reject_periodic_bcs

import JustRelax: normal_stress, shear_stress, shear_vorticity, grid_stress, unwrap
import JustRelax: Jacobi, FSAI, BPX, FSAIState, BPXState, BPXLevel, AcceleratedIteration
import JustRelax: @dxi, @dx, @dy, @dz
import JustRelax: @timed_section, solve_begin!, solve_end!, reject_timer
import JustRelax: GlobalPenalty, LocalPenalty, BoundedPenalty

import JustPIC: numphases, nphases, PhaseRatios, update_phase_ratios!, cell_index
