# Changelog

Notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-21

### Changed

- Replaced global `u_anchor.pow(-v)` multiplication in simple-extension and
  rational Riemann–Roch canonicalization with pre-cleared local anchor
  valuation and leading-residue evaluation, and skipped `Ple::decompose` on
  1-vector flag groups and 1-row RREF calls (reusing a single `Ple` across
  multi-vector back-transforms). ([#3](https://github.com/nanithefkuc/funcfield/issues/3))
- Factored `CoordSolver`'s ambient basis matrix once during `RiemannRochSpace`
  construction via `gfm::dense::Ple` and reused that decomposition across
  `coordinates_of` and `contains` queries. ([#3](https://github.com/nanithefkuc/funcfield/issues/3))
- Replaced nested `Vec<Polynomial<F>>` coefficients in `ExtLaurent` with a flat
  row-major `Vec<Elem<F>>` layout (with scalar fast paths and deferred modular
  reduction), shared composition power caches, memoized generator powers and
  base-rational evaluations, and cached split fibres, trace-dual bases, and
  generator expansions across recursive tower Riemann–Roch levels.
  ([#3](https://github.com/nanithefkuc/funcfield/issues/3))
- Switched `order-domain` from a git tag dependency to crates.io version
  `0.1.1` and refreshed `Cargo.lock` to pick up `fgf` 4.5.1, `gfm` 2.3.0,
  `poly-ring` 2.5.0, `polymat` 1.1.2, and `butterfly-fft` 2.1.0.
  ([#3](https://github.com/nanithefkuc/funcfield/issues/3))

## [0.1.0] - 2026-12-20

### Added

- Initial `funcfield` crate implementing separable one-dimensional algebraic
  function fields over any `fgf::FieldBuffer` finite field (`no_std` + `alloc`,
  `#![forbid(unsafe_code)]`).
- Three peer presentations behind a single `Arc`-identified `FunctionField<F>`
  handle: `RationalField<F>`, `SimpleExtension<F>`, and `RecursiveTower<F>`.
- Characteristic-exact eager certification via Newton trace discriminants,
  Dedekind-filtered Frobenius-radical Pohst–Zassenhaus Round-2 normalization,
  and Hess `L(0) = 1` irreducibility and full-constant certification.
- Smooth projective places (`Place<F>`, checked `RationalPlace<F>`), runtime
  higher-degree residue fields (`ResidueField<F>` over `ModulusPlan<F>`),
  valuations, canonical uniformizers, and rational-place half-open Laurent jets
  (`LaurentJet<F>`).
- Divisors (`Divisor<F>`), Hess weak-Popov Riemann–Roch spaces
  (`RiemannRochSpace<F>`) with presentation-ambient canonical flag
  normalization, non-flattening relative trace-dual tower Riemann–Roch
  enclosure, prepared evaluations (`EvaluationPlan<F>`), local jet maps
  (`LocalJetMap<F>`), and one-point Apéry bases (`OnePointBasis<F>`) exporting
  `order-domain` structures.
- Wild-exact differentials (`Differential<F>`, `DifferentialSpace<F>`,
  `SimplePoleDifferential<F>`) with local, rational, and traced residues.
- Named curve and tower constructors (`projective_line`, `elliptic`,
  `hyperelliptic`, `c_ab`, `artin_schreier`, `kummer`, `hermitian`,
  `norm_trace`, `suzuki`, `klein_quartic`, `garcia_stichtenoth_wild`,
  `garcia_stichtenoth_tame`) with uniform `E4` compatibility validation.
