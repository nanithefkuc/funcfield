//! Algebraic function fields over finite fields for algebraic geometry coding.
//!
//! `funcfield` is the Layer 2 mathematical foundation of the `etale` Algebraic
//! Geometry (AG) code path. It models separable one-dimensional algebraic
//! function fields `K/k` with exact full constant field `k = Fq` over any
//! [`fgf::FieldBuffer`] finite field (`no_std` + `alloc`,
//! `#![forbid(unsafe_code)]`):
//!
//! - [`field`] — concrete [`field::FunctionField`] handle over three peer
//!   presentations ([`field::RationalField`], [`field::SimpleExtension`], and
//!   [`field::RecursiveTower`] with [`field::TowerStep`]).
//! - [`function`] — global [`function::Function`] arithmetic and distinct
//!   representation values ([`function::RationalFunction`],
//!   [`function::SimpleElement`], [`function::TowerElement`]).
//! - [`place`] — smooth projective [`place::Place`], checked degree-1
//!   [`place::RationalPlace`], deterministic [`place::PlaceKey`], runtime
//!   higher-degree [`place::ResidueField`] / [`place::Residue`], valuations,
//!   [`place::LocalParameter`], and half-open rational [`place::LaurentJet`]
//!   expansions.
//! - [`divisor`] — formal divisors [`divisor::Divisor`] with checked `Z`-module
//!   arithmetic and tower pullback/pushforward.
//! - [`space`] — Hess and relative-tower Riemann–Roch spaces
//!   [`space::RiemannRochSpace`], tagged [`space::Coordinates`], prepared
//!   evaluations [`space::EvaluationPlan`], local jet maps
//!   [`space::LocalJetMap`], and one-point Apéry bases [`space::OnePointBasis`]
//!   exporting `order-domain` structures.
//! - [`differential`] — wild-exact differentials [`differential::Differential`],
//!   [`differential::DifferentialSpace`], and geometric
//!   [`differential::SimplePoleDifferential`] witnesses with local, rational,
//!   and traced residues.
//! - [`curves`] — named curve and tower constructors (`projective_line`,
//!   `elliptic`, `hyperelliptic`, `c_ab`, `artin_schreier`, `kummer`,
//!   `hermitian`, `norm_trace`, `suzuki`, `klein_quartic`,
//!   `garcia_stichtenoth_wild`, `garcia_stichtenoth_tame`).
//! - [`params`] and [`error`] — resource ceiling policies and fallible error
//!   types.
//!
//! # Quick Start
//!
//! ```
//! use fgf::{Elem, FieldElem, FiniteField, binary};
//! use funcfield::curves::hermitian;
//! use funcfield::divisor::Divisor;
//! use funcfield::params::Limits;
//! use funcfield::space::EvaluationWorkspace;
//!
//! type Gf16 = FiniteField<2, 4, binary::Polynomial<0b10011>>;
//!
//! let limits = Limits::default();
//! let curve = hermitian::<Gf16>(limits).unwrap();
//! assert_eq!(curve.genus(), 6);
//!
//! let field = curve.field();
//! let p_inf = curve.distinguished_pole().unwrap().clone();
//! let space = field
//!     .riemann_roch_space(&Divisor::from_place(p_inf.as_place().clone(), 12), limits)
//!     .unwrap();
//! assert_eq!(space.dimension(), 7);
//!
//! let affine: Vec<_> = field
//!     .rational_places(limits)
//!     .unwrap()
//!     .into_iter()
//!     .filter(|p| p != &p_inf)
//!     .collect();
//! let plan = space.evaluation_plan(affine, limits).unwrap();
//! let mut ws = EvaluationWorkspace::<Gf16>::with_capacity(plan.point_count()).unwrap();
//! let mut out = vec![Elem::<Gf16>::ZERO; plan.point_count()];
//! let coords = space.coordinates(&vec![Elem::<Gf16>::ONE; space.dimension()]);
//! plan.evaluate_into(&coords, &mut ws, &mut out).unwrap();
//! assert_eq!(out.len(), 64);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::module_name_repetitions,
    clippy::similar_names
)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod algebra;
mod geometry;
mod hess;
mod identity;
mod order;
mod tower_rr;

pub mod curves;
pub mod differential;
pub mod divisor;
pub mod error;
pub mod field;
pub mod function;
#[cfg(feature = "internals")]
#[cfg_attr(docsrs, doc(cfg(feature = "internals")))]
pub mod internals;
pub mod params;
pub mod place;
pub mod space;
