> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# `funcfield` — Algebraic Function Fields over Finite Fields

`funcfield` is the Layer 2 algebraic function-field foundation of the `etale`
ecosystem: `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, Edition 2024,
MSRV `1.93`, MIT-licensed, generic over every `fgf::FieldBuffer` finite field
(binary towers, prime fields, and odd-characteristic extensions).

## Scope

- **One concrete `FunctionField<F>` handle over three peer presentations:**
  `RationalField<F>`, `SimpleExtension<F>`, and `RecursiveTower<F>` (converting
  via `From` with shared `Arc` identity and inspectable without double-generic
  propagation downstream).
- **Characteristic-exact eager certification & wild-exact normalization:**
  Separability via characteristic-exact Newton trace discriminants,
  Dedekind-filtered Frobenius-radical Pohst–Zassenhaus Round-2 normalization
  (finite and infinite maximal orders), and simultaneous irreducibility,
  exact full-constant, and genus certification via Hess `L(0) = 1`.
- **Smooth projective places, runtime residue fields & Laurent jets:**
  Self-contained `Place<F>` and checked `RationalPlace<F>`, runtime degree-`d`
  `ResidueField<F>` over `poly_ring::poly::ModulusPlan<F>`, lazy bounded place
  enumeration safe for 31- and 64-bit prime fields, and half-open rational
  `LaurentJet<F>` expansions.
- **Divisors, Hess Riemann–Roch, non-flattening towers, differentials & one-point bases:**
  Hess weak-Popov Riemann–Roch spaces with presentation-ambient canonical flag
  normalization, relative trace-dual tower Riemann–Roch enclosure, wild-exact
  differentials (`Differential<F>`, `DifferentialSpace<F>`,
  `SimplePoleDifferential<F>`) with local, rational, and traced residues,
  zero-allocation prepared evaluations (`EvaluationPlan<F>`), `LocalJetMap<F>`,
  and `OnePointBasis<F>` exporting `order-domain` structures.
- **Named curve & tower constructors:** `projective_line`, `elliptic`,
  `hyperelliptic`, `c_ab`, `artin_schreier`, `kummer`, `hermitian`,
  `norm_trace`, `suzuki`, `klein_quartic`, `garcia_stichtenoth_wild`, and
  `garcia_stichtenoth_tame`.

## Features

| Feature | Effect |
| --- | --- |
| `default` | Enables `std` and `simd` |
| `std` | Forwards `*/std` to `fgf`, `gfm`, `poly-ring`, `polymat`, and `order-domain`; without defaults, `#![no_std]` + `alloc` |
| `simd` | Implies `std`; forwards `*/simd` to dependencies |
| `simd512` | Implies `simd`; forwards `*/simd512` to dependencies |
| `internals` | Visibility-only unstable verification and oracle facade; activates no dependencies |

## License

MIT — see [LICENSE](LICENSE).
