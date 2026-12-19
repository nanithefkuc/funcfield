//! Smooth projective places (`Place<F>`), checked degree-1 refinement
//! (`RationalPlace<F>`), discrete valuations (`Valuation`), and evaluation
//! outcomes (`PlaceValue<T>`).

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::identity::FieldToken;
use crate::order::PrimeIdealData;
use crate::place::key::PlaceKey;
use crate::place::residue::ResidueField;

/// Discrete valuation `v_P(f) in Z union { +infinity }` at a place `P`.
///
/// `Infinity` represents `v_P(0) = +infinity` and orders strictly greater than
/// every `Finite(v)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Valuation {
    /// Finite integer valuation `v_P(f) in Z`.
    Finite(i64),
    /// Infinite valuation `v_P(0) = +infinity`.
    Infinity,
}

impl Valuation {
    /// Return the finite integer valuation, or `None` for [`Self::Infinity`].
    #[must_use]
    pub const fn finite(self) -> Option<i64> {
        match self {
            Self::Finite(v) => Some(v),
            Self::Infinity => None,
        }
    }

    /// Whether this valuation is `+infinity` (zero function).
    #[must_use]
    pub const fn is_infinity(self) -> bool {
        matches!(self, Self::Infinity)
    }

    /// Whether this valuation is strictly negative (a pole).
    #[must_use]
    pub const fn is_pole(self) -> bool {
        matches!(self, Self::Finite(v) if v < 0)
    }

    /// Whether this valuation is nonnegative (`>= 0`, regular at `P`).
    #[must_use]
    pub const fn is_regular(self) -> bool {
        !self.is_pole()
    }

    /// Positive pole order `-v_P(f)` if this valuation is a pole, else `0`.
    #[must_use]
    pub const fn pole_order(self) -> u64 {
        match self {
            Self::Finite(v) if v < 0 => v.unsigned_abs(),
            _ => 0,
        }
    }
}

/// Evaluation outcome of a function at a place: either a finite value in the
/// residue field or a pole (`infinity`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlaceValue<T> {
    /// Regular finite value `f(P)`.
    Finite(T),
    /// Pole (`v_P(f) < 0`).
    Pole,
}

impl<T> PlaceValue<T> {
    /// Borrow the finite value, or `None` on [`Self::Pole`].
    #[must_use]
    pub const fn as_finite(&self) -> Option<&T> {
        match self {
            Self::Finite(v) => Some(v),
            Self::Pole => None,
        }
    }

    /// Unwrap the finite value, or `None` on [`Self::Pole`].
    #[must_use]
    pub fn into_finite(self) -> Option<T> {
        match self {
            Self::Finite(v) => Some(v),
            Self::Pole => None,
        }
    }

    /// Whether the evaluation is finite (regular at `P`).
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        matches!(self, Self::Finite(_))
    }

    /// Whether the evaluation is a pole.
    #[must_use]
    pub const fn is_pole(&self) -> bool {
        matches!(self, Self::Pole)
    }

    /// Transform the contained finite value, preserving [`Self::Pole`].
    #[must_use]
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> PlaceValue<U> {
        match self {
            Self::Finite(v) => PlaceValue::Finite(f(v)),
            Self::Pole => PlaceValue::Pole,
        }
    }
}

/// Local lifting descriptor for one step `K_i / K_{i-1}` of a recursive tower
/// at a specific branch `P_i | P_{i-1}`.
///
/// Every residue-field polynomial stored inside a `TowerStepLocal` is embedded
/// into the final residue field `kappa(P_m)` of the owning `Place`.
#[derive(Clone, Debug)]
pub(crate) enum TowerStepLocal<F: FieldBuffer> {
    /// Unramified separable root `x_i(P_i) = root` in `kappa(P_m)`.
    Unramified { root: Polynomial<F> },
    /// Conditioned unramified Artin–Schreier step: subtracting the shift chain
    /// `S(t_{i-1}) = sum_a lam_a * t_{i-1}^{-k_a}` cancels all poles, yielding
    /// an unramified root `shifted_root` in `kappa(P_m)`.
    ConditionedUnramified {
        shifts: Vec<(Polynomial<F>, usize)>,
        shifted_root: Polynomial<F>,
    },
    /// Totally ramified Artin–Schreier pole `z_i^r + z_i = gamma_tilde(t_{i-1})`
    /// (where `z_i = x_i - sum_a lam_a * t_{i-1}^{-k_a}`) with
    /// `v(gamma_tilde) = -pole_order` coprime to `p`
    /// (`e_rel = r`, `d_rel = (r - 1)(pole_order + 1)`).
    RamifiedArtinSchreier {
        r: usize,
        pole_order: usize,
        shifts: Vec<(Polynomial<F>, usize)>,
        /// `true` when `gamma = x_{i-1}^r / (x_{i-1}^{r-1} + 1)` at `P_inf`.
        is_gs96_infinity: bool,
    },
    /// Ramified Kummer / general tame step `x_i^n = gamma(t_{i-1})` with
    /// `gcd(n, p) = 1` and uniformizer substitution `t_{i-1} = t_scale * t_i^{e_rel}`.
    RamifiedTame {
        e_rel: usize,
        val_x: i64,
        leading_unit: Polynomial<F>,
        t_scale: Polynomial<F>,
    },
}

/// Per-level metadata for a place `P_m` in a recursive tower `K_0 < ... < K_m`.
#[derive(Clone, Debug)]
pub(crate) struct TowerPlaceStep<F: FieldBuffer> {
    #[allow(dead_code)]
    pub(crate) level: usize,
    pub(crate) e_rel: usize,
    pub(crate) f_rel: usize,
    pub(crate) d_rel: usize,
    pub(crate) valuation_gen: i64,
    #[allow(dead_code)]
    pub(crate) residue_gen: Option<Polynomial<F>>,
    pub(crate) local: TowerStepLocal<F>,
}

/// Presentation-specific place payload stored inside `Arc<PlaceInner<F>>`.
///
/// Intentionally holds NO `Arc` back to the owning `FunctionField` to rule out
/// reference cycles.
#[derive(Clone, Debug)]
pub(crate) enum PlaceBranch<F: FieldBuffer> {
    /// Place of `Fq(x)`: `None` for infinity, `Some(p)` for finite monic prime `p(x)`.
    Rational { base_prime: Option<Polynomial<F>> },
    /// Place of a simple extension `Fq(x)[y] / (f(x, y))`.
    Simple {
        is_infinite: bool,
        prime_data: PrimeIdealData<F>,
        is_sole_in_fibre: bool,
        /// For unramified finite degree-1 places where `df_tilde/dY(alpha, Y(P)) != 0`,
        /// stores `(alpha, Y(P))` to enable zero-allocation Newton jet lifting.
        newton_anchor: Option<(Elem<F>, Elem<F>)>,
    },
    /// Place of a recursive tower `K_0 < K_1 < ... < K_m`.
    Tower {
        level: usize,
        is_infinite: bool,
        base_prime: Option<Polynomial<F>>,
        /// Image of the base prime root `x_0(P_0)` inside the final residue
        /// field `kappa(P_m)` (`None` for infinity or degree-1 base primes).
        base_root: Option<Polynomial<F>>,
        /// Canonical `PlaceKey` of the lying-under place at each lower level `0..level`.
        parent_keys: Vec<PlaceKey>,
        /// Step-by-step relative ramification, degree, different, and local lifting data.
        steps: Vec<TowerPlaceStep<F>>,
        /// Optional exact prime ideal data when product-basis analysis is available.
        #[allow(dead_code)]
        product_prime: Option<PrimeIdealData<F>>,
        #[allow(dead_code)]
        is_sole_in_fibre: bool,
    },
}

#[derive(Debug)]
pub(crate) struct PlaceInner<F: FieldBuffer> {
    pub(crate) field_token: FieldToken,
    pub(crate) key: PlaceKey,
    pub(crate) degree: usize,
    pub(crate) ramification_index: usize,
    pub(crate) relative_degree: usize,
    pub(crate) different_exponent: usize,
    pub(crate) residue_field: ResidueField<F>,
    pub(crate) branch: PlaceBranch<F>,
}

/// A closed place `P` of the smooth projective model of a function field `K/Fq`.
///
/// Places carry `Arc`-backed field provenance: `PartialEq` across unrelated
/// function fields returns `false`, and operations mixing a place with an
/// unrelated field panic before mutation (`E3`).
#[derive(Clone)]
pub struct Place<F: FieldBuffer> {
    pub(crate) inner: Arc<PlaceInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for Place<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Place")
            .field("degree", &self.inner.degree)
            .field("e", &self.inner.ramification_index)
            .field("f", &self.inner.relative_degree)
            .field("d", &self.inner.different_exponent)
            .field("key", &self.inner.key)
            .finish()
    }
}

impl<F: FieldBuffer> PartialEq for Place<F> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.field_token.same(&other.inner.field_token) && self.inner.key == other.inner.key
    }
}

impl<F: FieldBuffer> Eq for Place<F> {}

impl<F: FieldBuffer> Place<F> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        field_token: FieldToken,
        key: PlaceKey,
        degree: usize,
        ramification_index: usize,
        relative_degree: usize,
        different_exponent: usize,
        residue_field: ResidueField<F>,
        branch: PlaceBranch<F>,
    ) -> Self {
        Self {
            inner: Arc::new(PlaceInner {
                field_token,
                key,
                degree,
                ramification_index,
                relative_degree,
                different_exponent,
                residue_field,
                branch,
            }),
        }
    }

    pub(crate) fn field_token(&self) -> &FieldToken {
        &self.inner.field_token
    }

    /// Canonical deterministic sort key within the owning field (`X7`).
    #[must_use]
    pub fn key(&self) -> &PlaceKey {
        &self.inner.key
    }

    /// Total place degree `[kappa(P) : Fq]`.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.inner.degree
    }

    /// Ramification index `e(P | P_0)` over the separating subfield `Fq(x)`.
    #[must_use]
    pub fn ramification_index(&self) -> usize {
        self.inner.ramification_index
    }

    /// Relative residue degree `f(P | P_0)` over the underlying base prime of `Fq(x)`.
    #[must_use]
    pub fn relative_degree(&self) -> usize {
        self.inner.relative_degree
    }

    /// Exact different exponent `d(P | P_0)` over `Fq(x)` (wild-exact in every
    /// characteristic).
    #[must_use]
    pub fn different_exponent(&self) -> usize {
        self.inner.different_exponent
    }

    /// Whether this place lies over a finite prime of `Fq[x]`.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.inner.key.is_finite()
    }

    /// Whether this place lies over the infinite place `(1/x)` of `Fq(x)`.
    #[must_use]
    pub fn is_infinite(&self) -> bool {
        self.inner.key.is_infinite()
    }

    /// Whether this place is rational (`degree() == 1`).
    #[must_use]
    pub fn is_rational(&self) -> bool {
        self.inner.degree == 1
    }

    /// Checked refinement into a degree-1 [`RationalPlace`].
    #[must_use]
    pub fn try_into_rational(self) -> Option<RationalPlace<F>> {
        if self.inner.degree == 1 {
            Some(RationalPlace { place: self })
        } else {
            None
        }
    }

    /// Checked borrowed refinement into a [`RationalPlace`].
    #[must_use]
    pub fn as_rational(&self) -> Option<RationalPlace<F>> {
        if self.inner.degree == 1 {
            Some(RationalPlace {
                place: self.clone(),
            })
        } else {
            None
        }
    }

    /// Runtime residue field `kappa(P)` of this place.
    #[must_use]
    pub fn residue_field(&self) -> &ResidueField<F> {
        &self.inner.residue_field
    }

    /// Underlying monic irreducible polynomial `p(x)` for finite places, or
    /// `None` for infinite places.
    #[must_use]
    pub fn base_prime(&self) -> Option<&Polynomial<F>> {
        match &self.inner.branch {
            PlaceBranch::Rational { base_prime } | PlaceBranch::Tower { base_prime, .. } => {
                base_prime.as_ref()
            }
            PlaceBranch::Simple {
                is_infinite,
                prime_data,
                ..
            } => (!is_infinite).then_some(&prime_data.base_prime),
        }
    }

    /// For a finite place lying over a linear prime `x - alpha`, returns
    /// `Some(alpha)`. Returns `None` for infinite or higher-degree base loci.
    #[must_use]
    pub fn x_coordinate(&self) -> Option<Elem<F>> {
        let prime = self.base_prime()?;
        if prime.degree() == Some(1) {
            Some(prime.coefficient(0).neg())
        } else {
            None
        }
    }

    /// Compare two places belonging to the same function field in canonical
    /// `PlaceKey` order.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `other` belong to different function fields (`E3`).
    #[must_use]
    #[track_caller]
    pub fn cmp_in_field(&self, other: &Self) -> Ordering {
        crate::identity::assert_same_field(
            "Place::cmp_in_field",
            self.field_token(),
            other.field_token(),
        );
        self.inner.key.cmp(&other.inner.key)
    }

    /// Whether `self` and `other` belong to the same function field.
    #[must_use]
    pub fn same_field(&self, other: &Self) -> bool {
        self.inner.field_token.same(&other.inner.field_token)
    }
}

/// Checked degree-1 (rational) place refinement (`degree() == 1`).
///
/// Statically enforces `deg(P) == 1` at rational-only API boundaries such as
/// rational evaluation, Laurent jet expansion, rational residues, one-point
/// Apéry bases, and local jet maps (`E1`).
#[derive(Clone, Debug)]
pub struct RationalPlace<F: FieldBuffer> {
    place: Place<F>,
}

impl<F: FieldBuffer> PartialEq for RationalPlace<F> {
    fn eq(&self, other: &Self) -> bool {
        self.place == other.place
    }
}

impl<F: FieldBuffer> Eq for RationalPlace<F> {}

impl<F: FieldBuffer> RationalPlace<F> {
    /// Borrow the underlying [`Place`].
    #[must_use]
    pub const fn as_place(&self) -> &Place<F> {
        &self.place
    }

    /// Unwrap into the underlying [`Place`].
    #[must_use]
    pub fn into_place(self) -> Place<F> {
        self.place
    }

    /// Canonical deterministic key of this rational place.
    #[must_use]
    pub fn key(&self) -> &PlaceKey {
        self.place.key()
    }

    /// Ramification index over `Fq(x)`.
    #[must_use]
    pub fn ramification_index(&self) -> usize {
        self.place.ramification_index()
    }

    /// Exact different exponent over `Fq(x)`.
    #[must_use]
    pub fn different_exponent(&self) -> usize {
        self.place.different_exponent()
    }

    /// Whether this place lies over a finite base prime `x - alpha`.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.place.is_finite()
    }

    /// Whether this place lies over infinity `(1/x)`.
    #[must_use]
    pub fn is_infinite(&self) -> bool {
        self.place.is_infinite()
    }

    /// Underlying `x`-coordinate `alpha` for finite rational places, or `None`
    /// at infinity.
    #[must_use]
    pub fn x_coordinate(&self) -> Option<Elem<F>> {
        self.place.x_coordinate()
    }

    /// Compare two rational places belonging to the same function field.
    ///
    /// # Panics
    ///
    /// Panics if the places belong to different function fields (`E3`).
    #[must_use]
    #[track_caller]
    pub fn cmp_in_field(&self, other: &Self) -> Ordering {
        self.place.cmp_in_field(&other.place)
    }
}

impl<F: FieldBuffer> From<RationalPlace<F>> for Place<F> {
    fn from(value: RationalPlace<F>) -> Self {
        value.place
    }
}
