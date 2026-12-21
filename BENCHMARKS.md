# Benchmarks

## How to Read These Results
- Host order: `Willow Cove / Golden Cove` (`-` means not supported or not applicable).
- Direction: lower latency (`µs`) is better.
- Units are in column headers only; main tables report medians across rounds.
- Geometry & accounting: construction workloads measure end-to-end field
  creation, finite and infinite maximal-order normalization, constant-field and
  genus certification, and infinite-place decomposition. Riemann–Roch workloads
  measure basis computation for a prepared curve and divisor. Prepared
  evaluation measures steady-state evaluation of a non-unit linear combination
  at all 64 finite rational places using a pre-warmed workspace. Local jet
  expansion measures order-16 Laurent expansion at an affine rational place over
  `x = 0`.
- Reproduction: run `funcfield`'s Criterion suite under `etale-bench` pinned to
  `ETALE_CORE` via `just bench save funcfield` and `just bench compare funcfield`.

## Hosts & Provenance

| Host | Microarchitecture | CPU | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- | --- |
| Willow Cove | Willow Cove | Intel Core i5-1135G7 | `v4x` | Arch Linux, Linux 7.2.7 | 1.100.1 | 0.1.0 |
| Golden Cove | Golden Cove | Intel Core i7-12700K | `v3_gfni_crypto` | CachyOS, Linux 7.2.6-1-cachyos | 1.100.1 | 0.1.0 |

| Setting | Value |
| --- | --- |
| Dependencies | Criterion self-suite (`#3`): `fgf` 4.5.1, `gfm` 2.3.0, `poly-ring` 2.5.0, `polymat` 1.1.2, `order-domain` 0.1.1, Criterion 0.8.2 (`0.1.0` competitor matrix baseline used `fgf` 4.5.0, `gfm` 2.2.4, `poly-ring` 2.4.0, `polymat` 1.1.1, `order-domain` 0.1.0) |
| Build | `--all-features`, `lto = "thin"`, `codegen-units = 1`, no custom `RUSTFLAGS` |
| Isolation | Exclusive host benchmark lock (`etale-bench`), single isolated core (`3` on Willow Cove, `8` on Golden Cove), `setarch -R`, single-threaded (`RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `JULIA_NUM_THREADS=1`) |
| Resolved `fgf` backends | Sub-byte binary fields (`GF(4)`, `GF(16)`): `Scalar` on both hosts; prime fields (`GF(101)`, `Mersenne31`): `V4x` on Willow Cove, `V3` on Golden Cove |
| Criterion self-suite | Median of 3 consecutive `--quick --noplot` rounds per host |
| Out-of-tree competitors | `Hecke.jl` 0.41.5 (`Julia` 1.11.5) and `SageMath` 10.8.17 (`passagemath-modules` 10.8.17), median of 5 rounds (each round ≥ 120 ms / 150 ms) after warmup and algebraic postcondition checks |

## Criterion Self-Suite (`benches/funcfield.rs`)

Current medians (`Willow Cove / Golden Cove`, 3 consecutive `--quick --noplot` rounds per host, interleaved in the same session against unmodified `0.1.0` `0481ae5`):

| Benchmark | Curve / Field | Operation | Latency (µs) |
| --- | --- | --- | ---: |
| `hermitian_gf16_construct` | Hermitian over `GF(16)` ($g = 6$) | Field construction and maximal orders | 202.9 / 109.4 |
| `hermitian_gf16_rr_20` | Hermitian over `GF(16)` ($g = 6$) | Riemann–Roch space $L(20 P_\infty)$ ($\dim = 15$) | 181.5 / 95.66 |
| `hermitian_gf16_eval_plan_64pts` | Hermitian over `GF(16)` ($g = 6$) | Prepared 64-point evaluation (warmed) | 19.51 / 8.866 |
| `hermitian_gf16_newton_jet_16` | Hermitian over `GF(16)` ($g = 6$) | Order-16 local Laurent jet (warmed Newton) | 0.770 / 0.398 |
| `klein_quartic_gf16_construct` | Klein quartic over `GF(16)` ($g = 3$) | Field construction and maximal orders | 178.4 / 92.66 |
| `gs96_gf4_h2_rr_8` | GS96 wild tower over `GF(4)` (height 2, $g = 3$) | Relative tower Riemann–Roch $L(8 P_\infty)$ ($\dim = 6$) | 2,319 / 1,217 |

Paired same-session interleaved comparison (`0.1.0` `0481ae5` → `#3` + ecosystem bumps, `Willow Cove / Golden Cove`, medians of 3 `--quick --noplot` rounds):

| Benchmark | Base (µs) | After (µs) | Ratio (Base / After) | Notes |
| --- | ---: | ---: | ---: | --- |
| `hermitian_gf16_construct` | 239.0 / 128.1 | 202.9 / 109.4 | 1.18× / 1.17× | Faster via `gfm` 2.3.0 / `poly-ring` 2.5.0 / `polymat` 1.1.2 |
| `hermitian_gf16_rr_20` | 1,371 / 735.3 | 181.5 / 95.66 | 7.56× / 7.69× | Local anchor valuation/lead + 1-vector `Ple` skip |
| `hermitian_gf16_eval_plan_64pts` | 19.50 / 8.869 | 19.51 / 8.866 | 1.00× / 1.00× | Unchanged control |
| `hermitian_gf16_newton_jet_16` | 0.758 / 0.377 | 0.770 / 0.398 | 0.98× / 0.95× | Slight regression (unchanged `funcfield` hot path; `poly-ring` 2.5.0 scalar `batch == 1` Horner) |
| `klein_quartic_gf16_construct` | 231.0 / 120.6 | 178.4 / 92.66 | 1.29× / 1.30× | Faster via `gfm` 2.3.0 / `poly-ring` 2.5.0 / `polymat` 1.1.2 |
| `gs96_gf4_h2_rr_8` | 31,233 / 16,985 | 2,319 / 1,217 | 13.47× / 13.95× | Flat `ExtLaurent` + memoized tower RR expansions |

## Out-of-Tree Competitor Matrix (`0.1.0` Baseline)

No direct pure non-copyleft Rust, C, C++, Julia, or Python competitor library
was found covering general algebraic function fields over finite fields
(maximal orders, smooth projective normalization, places, divisors,
Riemann–Roch spaces, differentials with residues, and recursive towers).
Existing Rust computer-algebra packages with function-field modules (such as
`alkahest-cas` 3.15.1) target characteristic-0 rational function fields only
and link LGPL dependencies.

The table below records strictly out-of-tree reference timings against
`Hecke.jl` 0.41.5 and `SageMath` 10.8.17 measured on matched curves, fields,
and divisors with verified equal genus, infinite-place count, and Riemann–Roch
dimension. Zero copyleft source code, bindings, adapters, scripts, or binaries
exist anywhere in this repository (`U5`, `B4`).

| Workload | Curve / Field | `funcfield` (µs) | `Hecke.jl` (µs) | `SageMath` (µs) |
| --- | --- | ---: | ---: | ---: |
| Field construction & maximal orders | Hermitian over `GF(16)` ($g = 6$) | 236.6 / 128.9 | 12,679 / 7,417† | 501,687 / 220,427 |
| Riemann–Roch $L(20 P_\infty)$ ($\dim = 15$) | Hermitian over `GF(16)` ($g = 6$) | 1,348 / 734.1 | 741.1 / 385.0 | 51,951 / 21,489 |
| Riemann–Roch $L(40 P_\infty)$ ($\dim = 35$) | Hermitian over `GF(16)` ($g = 6$) | 4,114 / 2,217 | 1,221 / 720.9† | 62,481 / 26,134 |
| Field construction & maximal orders | Klein quartic over `GF(16)` ($g = 3$) | 237.5 / 126.2 | 8,528 / 4,785 | 326,788 / 148,688 |
| Riemann–Roch $L(12 P_{\infty,0} + 8 P_{\infty,1})$ ($\dim = 18$) | Klein quartic over `GF(16)` ($g = 3$) | 5,243 / 2,859 | 3,224 / 1,900 | 53,106 / 22,615 |
| Field construction & maximal orders | Elliptic $y^2 = x^3 + x + 1$ over `GF(101)` ($g = 1$) | 35.35 / 17.82 | 2,071 / 1,066 | 92,105 / 54,453† |
| Riemann–Roch $L(16 P_\infty)$ ($\dim = 16$) | Elliptic $y^2 = x^3 + x + 1$ over `GF(101)` ($g = 1$) | 813.4 / 432.9 | 215.6 / 114.7 | 5,083 / 2,771 |
| Riemann–Roch $L(16 P_\infty)$ ($\dim = 16$) | Elliptic $y^2 = x^3 + x + 1$ over `Mersenne31` ($g = 1$) | 2,203 / 1,103 | 221.6 / 116.6 | - |
| Recursive tower $L(8 P_\infty)$ ($\dim = 6$) | GS96 wild tower over `GF(4)` (height 2, $g = 3$) | 31,930 / 17,191 | - | 61,760 / 24,988 |
| 64-point evaluation of element in $L(20 P_\infty)$ | Hermitian over `GF(16)` ($g = 6$) | 19.30 / 8.840 | - | 975,508 / 469,563 |
| Order-16 local Laurent jet (warmed workspace) | Hermitian over `GF(16)`, affine $x = 0$ | 0.762 / 0.385 | - | 282,023 / 137,917 |
| Order-16 local Laurent jet (unwarmed) | Hermitian over `GF(16)`, affine $x = 0$ | 6.215 / 3.252 | - | 282,023 / 137,917 |

## Unstable Cells

All `funcfield` self-suite and competitor-harness cells except the Golden Cove
`hermitian_gf16_newton_jet_16` candidate cell had round-to-round min–max spread
below 2.5% on both hosts. Three competitor cells marked `†` showed single-round
GC spikes exceeding 20% spread across the 5 timed rounds despite inter-round
garbage collection:

| Workload | Engine | Host | Min–Max (µs) | Note |
| --- | --- | --- | --- | --- |
| `hermitian_gf16_newton_jet_16` (`#3`) | `funcfield` | Golden Cove | 0.388–0.487 | Bimodal across 3 `--quick` rounds (0.387–0.480 across 5 1 s rounds vs 0.373–0.378 base) |
| Hermitian construction | `Hecke.jl` | Golden Cove | 6,595–16,968 | Mid-round Julia GC pause during uncached field creation |
| Hermitian $L(40 P_\infty)$ | `Hecke.jl` | Golden Cove | 700.7–1,182 | Mid-round Julia GC pause across 100 iterations |
| Elliptic `GF(101)` construction | `SageMath` | Willow Cove / Golden Cove | 90,918–124,006 / 53,350–67,146 | Python GC during uncached ring/field construction |

## Caveats & Measurement Details

- Every `funcfield` Riemann–Roch call returns a deterministically ordered
  canonical filtered basis (`X7`) and precomputes the coordinate solver, whereas
  `Hecke.jl` and `SageMath` return uncanonicalized bases.
- `Hecke.jl` and `SageMath` caches were explicitly bypassed on construction
  (uncached constructors / fresh indeterminates) and on Riemann–Roch divisors
  (fresh divisor objects) so every iteration executes the full computation.
- In `SageMath`, `Mersenne31` ($p = 2^{31} - 1$) exceeds the $2^{29}$ prime
  characteristic ceiling of its multivariate polynomial factorizer (`-`); GS96
  height-2 timings measure its flattened simple model because its relative
  function-field extensions do not directly compute genus or Riemann–Roch
  spaces.
- `Hecke.jl` does not expose native recursive function-field towers, prepared
  rational-place evaluation plans, or affine local Laurent jet completions (`-`).
- `funcfield`'s `hermitian_gf16_eval_plan_64pts` and competitor 64-point
  evaluation rows use non-unit `GF(16)` linear-combination coordinates so
  multiplication is exercised on every basis row (avoiding the unit-scalar XOR
  shortcut); `SageMath`'s row evaluates the reconstructed function across all 64
  finite degree-1 places.
- `funcfield` uses `#![no_std]` + `alloc` and `#![forbid(unsafe_code)]`;
  timings include all allocations performed by the measured public API calls
  except the pre-allocated `EvaluationWorkspace` and `ExpansionWorkspace` on the
  explicitly labeled warmed rows.
