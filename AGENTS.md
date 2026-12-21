# AGENTS.md — `funcfield`

Crate-local operating guide for `funcfield` (shared ecosystem rules live in
root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Public measurements:** `BENCHMARKS.md`
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

## Scope & Tooling Quick Start

`funcfield` owns separable one-dimensional algebraic function fields `K/k` with
exact full constant field `k` over any `fgf::FieldBuffer` finite field (`no_std`
+ `alloc`, `#![forbid(unsafe_code)]`): three peer presentations (`RationalField`,
`SimpleExtension`, `RecursiveTower`) behind one `Arc`-identified `FunctionField<F>`
handle, smooth projective places, runtime higher-degree residue fields,
valuations, rational Laurent jets, divisors, Hess & relative-tower Riemann–Roch
spaces, wild-exact differentials with local/rational/traced residues, prepared
evaluations, local jet maps, one-point Apéry bases exporting `order-domain`
structures, and named curve/tower constructors. Codes, decoding decisions,
Jacobian group law, and SIMD kernels stay out of this crate (`X1`, `X2`, `X5`).

Run all build, test, and benchmark commands on a remote compute node (`U1`):

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` / `just test tiers-strict` — host
  tests, `TIERS` sweep, or fail-closed strict sweep (`FUNCFIELD_REQUIRE_TIER`).
- `just validate` / `just validate <check>` — full PR gate or single check.
- `just api-update` — regenerate committed `api/` inventory (authorized API changes only).
- `just release-preflight <X.Y.Z> [BASE]` — advisory audit of `release:*` Issues/PRs (`U9`).

## Closed Public Module Surface (`A1`, `A2`, `K5`)

Zero root re-exports; flat module-named parent files (no `mod.rs`); one
canonical path per item; single `internals` facade (`K5`).

| Module | Canonical Public Surface |
| --- | --- |
| `error` | `Error` (`#[non_exhaustive]`, 13 variants) |
| `params` | `Limits`, `DEFAULT_MAX_*` |
| `curves` | `Curve<F>`, `Family`, `AdditiveFibres<F>`, named curve & tower constructors |
| `differential` | `Differential<F>`, `DifferentialSpace<F>`, `SimplePoleDifferential<F>` |
| `divisor` | `Divisor<F>` |
| `place` | `Place<F>`, `RationalPlace<F>`, `PlaceKey`, `PlaceValue<T>`, `Valuation`, `ResidueField<F>`, `Residue<F>`, `LocalParameter<F>`, `LaurentJet<F>`, `ExpansionWorkspace<F>` |
| `space` | `RiemannRochSpace<F>`, `Coordinates<F>`, `OnePointBasis<F>`, `EvaluationPlan<F>`, `EvaluationWorkspace<F>`, `LocalJetMap<F>` |
| `function` | `Function<F>`, `RationalFunction<F>`, `SimpleElement<F>`, `TowerElement<F>` |
| `field` | `FunctionField<F>`, `RationalField<F>`, `SimpleExtension<F>`, `RecursiveTower<F>`, `TowerStep<F>` |
| `internals` | Feature-gated (`internals`) unstable facade (`K5`): `active_backend_for`, `force_round2_simple`, `force_product_hess_tower`, `integral_basis_simple`, `residue_sum`, `naive_riemann_roch_oracle` |

## Error Classification (`A3`)

- **`E1`:** `F: fgf::FieldBuffer`, distinct representation types, `RationalPlace<F>` refinement.
- **`E2`:** None.
- **`E3` (contextual `#[track_caller]` panic before output mutation):** cross-field/space/place/parameter provenance mismatch, out-of-range basis or level index, mismatched slice/buffer/workspace geometry, malformed precision interval (`cutoff < start`).
- **`E4` (`Result<_, error::Error>`):** `GeometryOverflow`, `ReserveFailed`, `ResourceLimit`, `InvalidPolynomial`, `Inseparable`, `Reducible`, `ConstantFieldExtension`, `SingularModel`, `InvalidTower`, `UnsupportedField`, `InvalidCurveParameters`, `DivisionByZero`, `ZeroPrincipalDivisor`.
- **Normal outcomes:** `PlaceValue::Pole`, `Valuation::Infinity`, zero-dimensional space, `Ok(None)` non-membership, empty place set, empty jet when function vanishes through `cutoff`.

## Feature Matrix & Domain Guarantees

Published dependencies use three-component SemVer caret floors (`fgf`, `gfm`,
`poly-ring`, `polymat`; dev-only `criterion`) with zero `=` pins (`U4`);
`order-domain` is pinned to its released git tag (`v0.1.1`) until published.
Features: `default = ["std", "simd"]`, `std`, `simd`, `simd512`, `internals = []`.

- **Characteristic-exact:** Never assume char 2; never invert zero without checking `is_zero()`.
- **Canonical determinism (`X7`):** Finite places sort before infinite places (degree-1 by `alpha.to_index()`, higher degree by `(deg, coeff_indices)`), within fibre by `(f, gens_if_f1, e, normalized_prime_rref)`. `RiemannRochSpace` bases use presentation-ambient RREF along the ascending anchor pole-order flag over the subspace's intrinsic monic denominator.
- **Safety & coverage (`K1`, `U7`, `A4`):** `src/` and `benches/` enforce `#![forbid(unsafe_code)]`; `TIERS="v3_gfni_crypto v3 v2 scalar"`, `COV_MIN=95`, `COV_IGNORE=""`. Warmed `EvaluationPlan` and rational Newton `ExpansionWorkspace` paths are proven zero-alloc in `tests/zero_alloc.rs`.
