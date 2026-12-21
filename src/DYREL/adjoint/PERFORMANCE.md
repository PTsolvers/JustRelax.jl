# Adjoint DYREL solver: speed-up options

Profiled 2026-10-23 on branch `cs-adjoint2026` (CPU, macOS arm64). Ordered by priority. Status:
✅ done · ⬜ open. See also [`TODO.md`](TODO.md), item 11.

## Efficiency baseline (2026-12-08)

The default of that date (FGMRES, 300-sweep BiCGStab passes on the Gershgorin diagonal, local
penalty factor 20); the inner solver has since changed, see the next section. Sweep ratio = adjoint sweeps / forward iterations; efficiency = (forward +
adjoint wall time) / forward wall time (Ghelichkhan et al., 2024). Medians over the measured
steps, without the first, compiling adjoint step. Decades: orders of magnitude each solve
reduced its error.

| Case | Backend | Steps | Sweep ratio | Efficiency | Decades fwd / adj | Target (sweep ratio) |
|---|---|---|---|---|---|---|
| linear sinking block 64² | CPU, 1 thread | 3 | 0.90 | 3.12 | 6.5 / 7.3 | ≤ 1.0 ✅ |
| Drucker–Prager shear band 64² | CPU, 1 thread | 3 | 0.54 | 2.56 | 5.9 / 6.5 | < 1.0 ✅ |
| associated Drucker–Prager 64² | CPU, 1 thread | 3 | 0.33 | 1.93 | 5.7 / 6.8 | < 1.0 ✅ |
| non-associated plasticity 16² | CPU, 1 thread | 3 ¹ | 0.51 | 2.81 | 15.4 / 8.6 | < 1.0 ✅ |
| Dora Maira 64×128 | CUDA, TITAN X | 3 | 0.08 | 1.31 | 3.4 / 3.8 | < 1.0 ✅ |
| Andes 4 km (880×264) | CUDA, TITAN X | 3 | 3.93 | 8.01 | 6.0 / 4.3 | < 1.0 ❌ |

¹ one step from a fixed stress history, repeated on fresh state: a second step does not
converge in the forward.

- The in-repo cases come from `miniapps/Adjoint2D/benchmark/AdjointEfficiency2D.jl`; Dora
  Maira and Andes from copies of the `JustRelaxAdjointExamples` scripts that print the same
  statistics (node04, `/work2/cschuler/adjoint_gpu_validation/eff_2026-12-08`).
- Andes misses through the convergence rate, not the tolerance: about 17,000 adjoint sweeps
  per decade against 3,100 forward iterations per decade. Its sweep count doubles from the
  compiling step (36,668) to the later steps (~75,000) as the model evolves. A sweep costs
  1.8× a forward iteration there, 2.4× on the CPU cases and about 4× on Dora Maira.
- Frozen local stress tangent (option 2), Dora Maira 128×256, one step, TITAN X, CUDA 6.6,
  Enzyme 0.13.222 (2026-12-14, node20, `dora_eval_2026-12-14`). Same code with the tangent
  recorded once per solve or the return map reversed in every sweep (scratch-only switch at
  `solver_adjoint.jl`'s `stress_law`); two measured runs each after a compiling run:

  | | frozen tangent | reversed every sweep |
  |---|---|---|
  | forward | 0.84 ms / iteration | 0.83–0.84 ms / iteration |
  | adjoint | 1.82 ms / sweep | 35.1 ms / sweep |
  | sweep / forward iteration | 2.2× | 42× |
  | adjoint wall time (9,092–9,395 sweeps) | 16.5–17.3 s | 319–330 s |
  | efficiency | ≈ 1.2 | ≈ 4.0 |

  The sweep counts match: the tangent changes the cost of a sweep, not the iteration. The
  42× is above the ≈ 4× of the 2026-12-08 baseline (64×128, colored launches, CUDA 6.4), so
  the 19× gain is against today's code without the frozen tangent, not that older state.
- With dynamic relaxation in the FGMRES pass, Dora Maira gave sweep ratio 0.09 and
  efficiency 1.29 (steps 2–4: 2,426 / 2,426 / 5,153 sweeps), about the same as BiCGStab.
  Random particle initialization makes the forward differ between runs, so solver
  comparisons need frozen states.

## Inner solver choice (2026-12-17)

The pass is dynamic relaxation on the probed diagonal, restarted from rest in every pass;
BiCGStab, Chebyshev and the Gershgorin diagonal were removed. Andes step 6 (880×264, frozen
state, forward 9,090 iterations, ϵ = 1e-4, TITAN X, node20, `coupled_2026-12-17`), measured
with scratch overrides on the code before the removal:

| Pass | Diagonal | Adjoint sweeps | Adjoint time |
|---|---|---|---|
| dynamic relaxation, from rest (now the only path) | probed | 5,223 | 26.2 s |
| dynamic relaxation, momentum kept | probed | 5,526 | 25.5 s |
| BiCGStab | probed | 8,233 | 40.9 s |
| dynamic relaxation | Gershgorin | 17,577 | 84.1 s |
| BiCGStab | Gershgorin | 18,486 | – |
| Chebyshev, κ = 10 / 30 / 100 | probed | 99,920 / 63,920 / 43,929 | – |

- CPU, `AdjointEfficiency2D.jl` (linear block / shear band / associated DP at 64², non-associated
  at 16²), adjoint sweeps: 2,179 / 2,480 / 2,179 / 2,480 now, against 2,173 / 3,082 / 2,173 /
  2,779 with BiCGStab on the probed diagonal. Sweep ratios 0.73 / 0.49 / 0.34 / 1.24.
- One Krylov solver on velocity and pressure together (right-preconditioned BiCGStab, no
  pass) did not converge on Andes with penalty factor 1, 5 or 20 (error ≥ 0.1 after 60,000
  sweeps) and failed on the linear block on CPU. Not pursued.
- Dynamic relaxation needs no inner products inside a pass (BiCGStab: five per two sweeps)
  and no work vectors beyond the forward's.

## Restart and pass length (2026-12-21)

Andes with a plate-velocity objective (mean Vx in a box of the subducting plate, 880×264,
ϵ = 1e-4, TITAN X, node20, `andes_platevx_2026-12-21`, `19c180afd`). At step 4 the adjoint
took 9,403 sweeps (forward 16,920 iterations), at step 40 54,558 sweeps against 8,790 forward
iterations: FGMRES needs about 80 steps there, and after the first restart at 30 each cycle
reduced the error only 3.4 times. Frozen state before step 40, one solve each after a compiling
one:

| `restart` | `precond_sweeps` | Adjoint sweeps | Adjoint time |
|---|---|---|---|
| 30 | 300 (default until now) | 54,558 | 237 s |
| 30 | 600 / 1,200 / 2,400 | 54,765 / 67,329 / 74,503 | 238 s / – / – |
| 100 | 300 / 1,200 | 24,152 / 54,117 | 108 s / 234 s |
| 200 | 300 | 24,152 | 107 s |
| 200 | 150 (default now) | 17,890 | 80.4 s |
| 200 | 100 / 75 | 14,919 / 15,044 | 68.5 s / 71.7 s |
| 400 | 50 | 20,115 | 123 s |
| 500 | 30 | 58,510 | – |

- The restart is the cost, not the pass length: longer passes at restart 30 do not help, and a
  cycle that is never restarted converges with shorter passes. Below 100 sweeps a pass no longer
  pays for its Krylov step (orthogonalization, 6.1 ms per sweep at 392 steps).
- Andes step 6 (the state of the sections below, forward 9,090 iterations): 5,189 sweeps /
  22.5 s with 30 / 300, 5,357 / 23.3 s with 200 / 150, 6,435 / 28.5 s with 200 / 100. Hence
  150, not 100.
- A Krylov step stores two vectors (5.6 MB each at this grid), allocated when a cycle first
  reaches the step: 1.3 GB for the 117 steps of step 40.
- Other cases with the new defaults: Dora Maira nx 64 (CUDA, node20) 3,847 sweeps / 1.52 s
  against 6,393 / 2.71 s; CPU `AdjointEfficiency2D.jl` (1 thread) 1,431 / 1,733 / 1,280 / 1,582
  sweeps against 2,179 / 2,480 / 2,179 / 2,480, sweep ratios 0.51 / 0.34 / 0.20 / 0.79.

## Primal stores of the reverse kernels on CUDA (2026-12-17)

On CUDA the reverse kernels stored their primal outputs into the forward arrays on every sweep
(`ε`, `R`, the velocity ghost rows): Enzyme drops such a store only for an argument it can trace
the pointer to, and a device array passed by value is not one. The GPU modules now pass the
array pointers (`PointCall` in `Enzyme_pointwise.jl`). Andes step 6 (880×264, TITAN X, node20),
two solves each after a compiling one:

| | Adjoint sweeps | Adjoint time | Per sweep |
|---|---|---|---|
| before (`f043fdf9c`) | 5,189 | 24.2 s | 4.66 ms |
| pointers passed | 5,189 | 22.7 s | 4.38 ms |

The CPU never stored them; its sweep counts are unchanged (2,179 / 2,480 / 2,179 / 2,480).

## Profile of one adjoint solve on CUDA (2026-12-17)

Andes step 6 (880×264, TITAN X, node20, `15576c84e`), one adjoint solve of 5,189 sweeps under
`CUDA.@profile` (23.1 s; 22.4 s without the profiler):

| Part | Time | Share | Per sweep |
|---|---|---|---|
| stress pullback (frozen tangent) | 9.76 s | 42 % | 1.88 ms |
| momentum pullback | 5.28 s | 23 % | 1.02 ms |
| strain-rate and pressure-residual pullback | 1.69 s | 7 % | 0.33 ms |
| viscosity tangent seeds (centers and vertices) | 1.58 s | 7 % | 0.30 ms |
| vertex-pressure pullback | 0.65 s | 3 % | 0.13 ms |
| damped update, Schur correction, residual reset | 1.54 s | 7 % | 0.30 ms |
| broadcasts and fills of a sweep (masks, buoyancy tangent, zeroing) | 0.95 s | 4 % | 0.18 ms |
| FGMRES vector algebra and pass bookkeeping | 0.24 s | 1 % | |
| once per solve (tangent recording, sensitivities) | 0.02 s | 0.1 % | |
| GPU idle between launches | 1.36 s | 6 % | 0.26 ms |

The probing (70 of the 5,189 sweeps, 1.3 %) is inside the kernel rows. Device memory allocation
takes 0.07 s (0.3 %; 2,889 allocations, 635 MB) and the host garbage collector no measurable
time, so the FGMRES vectors and probe arrays are not kept between solves.

The two largest kernels against their primals, 200 launches each on the same state:

| Kernel | Time |
|---|---|
| momentum, forward | 0.22 ms |
| momentum, reverse | 1.01 ms |
| stress, forward with the rheology | 1.52 ms |
| stress, frozen tangent, forward | 1.94 ms |
| stress, frozen tangent, reverse | 1.87 ms |
| stress, frozen tangent, reverse without the diagnostic outputs | 1.68 ms |

The stress pullback costs 1.2 times the forward stress kernel: with the frozen tangent it is
bound by the stencil's memory traffic, like the forward kernel, not by the return mapping.
Without the diagnostic outputs (`ε_pl`, `ε_vol_pl`, `η_vep`, `τII`), which it stores back
unchanged, it is 0.19 ms faster (5 % of a sweep); the adjoint needs `τII` of them, so less
than that is reachable. Not removed: it needs a third store mode in the forward stress kernel. The momentum pullback
costs 4.5 times its primal; its 20 or so scattered additions per point are atomic in the
single launch (likely the cause, not measured), and the colored launches it replaced were
slower.

## Where the time goes

The adjoint's cost is the number of iterations times the cost per iteration.

**Iterations.** Measured at 64² with one thread:

| Case | Forward iterations | Adjoint iterations, fixed damping | Adjoint iterations, adaptive damping |
|---|---|---|---|
| linear sinking block | 2,900 | 1,800 | 1,400 |
| Drucker–Prager shear | 41,300 | 64,200 | 6,700 |
| variational, associated Drucker–Prager | — | 6,700 | 4,950 |

With fixed damping, the Drucker–Prager adjoint needed about 14,000 inner iterations per outer
pass, against 100–300 for the forward.

**Cost per iteration.** One adjoint iteration at 128², one thread:

| Part | Viscoelastic | Drucker–Prager | Cap |
|---|---|---|---|
| initialize (zeroing) | 0.32 ms | 0.23 ms | 0.23 ms |
| momentum pullback | 0.73 ms | 0.58 ms | 0.61 ms |
| buoyancy pullback ρg(P) | 0.44 ms | 0.56 ms | 0.53 ms |
| **stress pullback** | **2.59 ms** | **4.60 ms** | **10.16 ms** |
| continuity pullback | 0.55 ms | 0.64 ms | 0.59 ms |
| velocity BC pullback | 0.01 ms | 0.01 ms | 0.01 ms |
| damped update | 0.13 ms | 0.13 ms | 0.13 ms |
| **total** | **4.77 ms** | **6.74 ms** | **12.25 ms** |
| *forward stress kernel, for reference* | *0.75 ms* | *1.64 ms* | *11.41 ms* |
| *forward momentum kernel, for reference* | *0.14 ms* | *0.14 ms* | *0.14 ms* |

The stress pullback is 54–83 % of an iteration. It recomputes the local return mapping, the cap
Newton solve included, on every iteration, although the forward state is fixed during the
adjoint solve. Nonlinear viscosity is not in this table: it currently needs three stress
pullbacks and two viscosity pullbacks per iteration.

With 4 threads, an iteration gets only about 1.5× faster (viscoelastic 4.8 → 2.9 ms,
Drucker–Prager 6.7 → 4.4 ms), while the forward stress kernel gets 2.9× faster. Each pullback
is split into 4–9 colored launches, and every launch pays the threading overhead.

## Options

| # | Change | Gain | Effort | Status |
|---|---|---|---|---|
| 1 | **Re-estimate the adjoint damping every `nout` iterations**, as the forward does. The adjoint kept the forward's final damping, which does not fit the softer consistent tangent it iterates on. | **Measured:** Drucker–Prager 64,200 → 6,700 iterations (9.6×); linear block 1,800 → 1,400; variational Drucker–Prager 6,700 → 4,950. Gradient tests 136 → 59 s and 313 → 146 s. | Low | ✅ `b481571c` |
| 2 | **Compute the local stress tangent once per adjoint solve.** Since the forward state is fixed, store the small Jacobian of each point (outputs τ, τII, ΔPψ against ε, P, η) and apply it in a plain stencil kernel each iteration, without Enzyme. Stress evaluation only; the nonlinear viscosity feedback folds into it, the momentum, continuity and buoyancy pullbacks stay on Enzyme. | **Measured:** stress pullback 556–606 → 5 ms at 512² on a TITAN X (viscoelastic, Drucker–Prager, cap; recording 3–223 ms per solve); Dora Maira 128×256 sweep 35.1 → 1.8 ms on GPU, see the efficiency notes above | High (3–4 days): new code path, guarded by the dot-product tests | ✅ `15bc357f`: forward-mode Enzyme records the tangent (`LocalTangent`) |
| 4 | **Skip the buoyancy pullback when density does not depend on pressure.** It ran every iteration even for `ConstantDensity`. It now returns at once for `ConstantDensityTrait`, the check the forward `update_ρg!` uses, so it is exact. Densities with the trait `NonConstantDensityTrait` (e.g. `PT_Density`, also with β = 0) still run it. | **Measured:** 0.57 ms → 0 per iteration at 128², 1 thread (about 10 % of a viscoelastic iteration) | Trivial | ✅ |
| 5 | **Better scaling with threads and on GPU.** Stencil kernels gather instead of scatter, so they need no coloring. | Mostly a side effect of 2 (and 4, which removes the buoyancy launches for a constant density); the momentum and continuity pullbacks stay colored Enzyme launches | — | ⬜ |
| 6 | **Start from the previous step's λ.** λ was already kept between solves, but the momentum residual was measured against its first value, so a good start only tightened the criterion. The reference is now the residual at λ = 0 (the objective's velocity seed); a non-finite λ from a failed solve is reset to zero; the variational solver zeroes λ in rows and cells eliminated since the previous solve. | **Measured, steps 2–3 of a time loop at 64²:** linear sinking block 1,900 / 1,600 → 0 / 0 iterations (the previous λ already meets ϵ); Drucker–Prager shear 7,000 / 6,800 → 4,900 / 5,500 | Low | ✅ |
| 7 | **A separate, looser adjoint tolerance.** Iterations grow with log(1/ϵ), so 1e-8 → 1e-6 saves roughly 25 %. | about 25 %, at the cost of gradient accuracy | Trivial | ✅ `adjoint_kwargs = (; ϵ, rel_drop)` (the adjoint has its own `DYREL` state). Both residuals are relative to their right-hand side (forward: driving force; adjoint: its residual at λ = 0), so ϵ is the same kind of measure for both; whether equal ϵ balances the two gradient errors is not yet measured (see *Adjoint tolerance* below). |
| 8 | **Small items.** One reverse sweep already zeroes every stress, strain-rate and residual seed it consumes (Enzyme zeroes propagated shadows; tested for both solvers), so each iteration now only resets P and V and copies λ into the residual seeds (`reset_adjoint_residuals!`); the full clear runs once per solve. Left as is: the viscosity seeds of the linear loop (skipping them measured no gain), `constitutive_scratch` (allocated once per solve), the norm temporaries (every `nout` iterations), and the ~85 KB per sweep allocated by ParallelStencil's threaded launches (fewer launches: items 2 and 4). | **Measured:** reset 0.25 → 0.05 ms at 128², about 4 % of a viscoelastic iteration | Low | ✅ |
| 9 | **Compute the implicit-viscosity derivatives once per solve.** Nonlinear viscosity cost one extra stress reverse sweep and two viscosity reverse sweeps per iteration, only for (∂τ/∂η)ᵀ τ̄ and (∂η/∂τ)ᵀ η̄. These derivatives, ∂η/∂P and F are fixed during an adjoint solve: forward-mode sweeps compute them once (`implicit_viscosity_scratch`), and an iteration applies η̄ = (s·τ̄)/(1 − F), τ̄ += v η̄, P̄ += v_P η̄ pointwise. | **Measured,** one nonlinear sweep at 128², 1 thread: power law 12.0 → 5.6 ms, + Drucker–Prager 17.7 → 8.3 ms; variational 13.5 → 6.3 and 16.8 → 9.3 ms. 4 threads: 1.5–2× | Low–medium | ✅ |

## Adjoint tolerance (2026-12-14)

Andes step 6 from the saved state (880×264, CUDA, node20, 1 rank), probed diagonal, forward
ϵ = 1e-4 (24,020 iterations). Gradient error: relative L2 of ρ ∂J/∂ρ and η ∂J/∂η over rock
cells against an adjoint solve at ϵ = 1e-6. The default adjoint ϵ is the forward's (1e-4).

| adjoint ϵ | sweeps | ratio | time (s) | error ρ | error η |
|---|---|---|---|---|---|
| 1e-6 | 90,991 | 3.79 | 609 | — | — |
| 1e-5 | 72,900 | 3.04 | 417 | 1.0e-4 | 2.8e-4 |
| 1e-4 | 53,000 | 2.21 | 303 | 6.4e-4 | 1.3e-3 |
| 3e-4 | 27,627 | 1.15 | 158 | 5.4e-3 | 1.9e-2 |
| 1e-3 | 18,536 | 0.77 | 106 | 9.8e-3 | 1.7e-2 |
| 3e-3 | 17,627 | 0.73 | 101 | 1.2e-2 | 1.6e-2 |

- Above ϵ ≈ 1e-4 the error jumps to a 1–2 % plateau: the slow (near-divergence-free) modes
  are not converged at all, and the gradient barely changes between 3e-3 and 1e-3. A cheap
  ratio is reached only with a 2 % gradient; loosening ϵ is not the way to the target ratio.
- Below 1e-4 each decade costs ~20k sweeps for ~5× accuracy: the cost is the slow modes.
- CUDA sweep counts vary by about ±10 % between runs (atomics in the reverse sweeps).
- Not yet measured: the gradient change caused by the forward ϵ, which decides whether
  ϵ_adjoint = ϵ_forward is balanced (openspec change `adjoint-gradient-tolerance`).

## Still to measure

- The dike example (`JustRelaxAdjointExamples/VolcanoStation/DikeInjection2D_VariationalDYREL.jl`),
  where the adjoint needed 50–100× the forward iterations before option 1.
- Any of this on GPU.
