//! Runtime higher-degree residue fields `kappa(P) = Fq[T] / (h_P(T))` backed
//! by `poly_ring::poly::ModulusPlan<F>` with provenance tracking.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::Matrix;
use poly_ring::poly::{ModulusPlan, Polynomial};

use crate::error::Error;
use crate::identity::FieldToken;
use crate::place::key::PlaceKey;

#[derive(Debug)]
pub(crate) struct ResidueFieldInner<F: FieldBuffer> {
    pub(crate) field_token: FieldToken,
    pub(crate) place_key: PlaceKey,
    pub(crate) degree: usize,
    pub(crate) plan: ModulusPlan<F>,
    /// Precomputed trace `Tr_{kappa(P)/Fq}(T^i)` for `0 <= i < degree`.
    pub(crate) power_traces: Vec<Elem<F>>,
}

/// Runtime residue field `kappa(P) ~= Fq[T] / (h_P(T))` of a closed place `P`.
///
/// Shares provenance with its owning [`crate::place::Place`] so residues from
/// distinct places cannot be silently mixed even when their moduli coincide.
#[derive(Clone)]
pub struct ResidueField<F: FieldBuffer> {
    pub(crate) inner: Arc<ResidueFieldInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for ResidueField<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResidueField")
            .field("base_field", &F::NAME)
            .field("degree", &self.inner.degree)
            .field("modulus", self.inner.plan.modulus())
            .finish()
    }
}

impl<F: FieldBuffer> PartialEq for ResidueField<F> {
    fn eq(&self, other: &Self) -> bool {
        self.inner.field_token.same(&other.inner.field_token)
            && self.inner.place_key == other.inner.place_key
    }
}

impl<F: FieldBuffer> Eq for ResidueField<F> {}

impl<F: FieldBuffer> ResidueField<F> {
    #[allow(clippy::needless_pass_by_value)]
    pub(crate) fn new(
        field_token: FieldToken,
        place_key: PlaceKey,
        modulus: Polynomial<F>,
    ) -> Result<Self, Error> {
        let degree = modulus.degree().ok_or(Error::InvalidPolynomial {
            reason: "residue field modulus cannot be zero",
        })?;
        if degree == 0 {
            return Err(Error::InvalidPolynomial {
                reason: "residue field modulus must have positive degree",
            });
        }
        let plan = crate::geometry::new_modulus_plan(&modulus, "invalid residue field modulus")?;
        let power_traces = compute_power_traces(&plan, degree)?;
        Ok(Self {
            inner: Arc::new(ResidueFieldInner {
                field_token,
                place_key,
                degree,
                plan,
                power_traces,
            }),
        })
    }

    /// Degree `d = [kappa(P) : Fq]`.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.inner.degree
    }

    /// Monic irreducible modulus `h_P(T)` defining `kappa(P) = Fq[T] / (h_P)`.
    #[must_use]
    pub fn modulus(&self) -> &Polynomial<F> {
        self.inner.plan.modulus()
    }

    /// Zero element of `kappa(P)`.
    #[must_use]
    pub fn zero(&self) -> Residue<F> {
        Residue {
            field: self.clone(),
            rep: Polynomial::zero(),
        }
    }

    /// Multiplicative identity of `kappa(P)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if allocating the constant fails.
    pub fn one(&self) -> Result<Residue<F>, Error> {
        Ok(Residue {
            field: self.clone(),
            rep: Polynomial::one()?,
        })
    }

    /// Embed a base-field scalar `c in Fq` into `kappa(P)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn from_base(&self, c: Elem<F>) -> Result<Residue<F>, Error> {
        Ok(Residue {
            field: self.clone(),
            rep: Polynomial::constant(c)?,
        })
    }

    /// Reduce a polynomial `poly(T)` modulo `h_P(T)` into a [`Residue`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn from_polynomial(&self, poly: &Polynomial<F>) -> Result<Residue<F>, Error> {
        let rep = self.inner.plan.reduce(poly)?;
        Ok(Residue {
            field: self.clone(),
            rep,
        })
    }
}

/// An element of a place's runtime residue field `kappa(P) = Fq[T] / (h_P(T))`.
#[derive(Clone, Debug)]
pub struct Residue<F: FieldBuffer> {
    field: ResidueField<F>,
    rep: Polynomial<F>,
}

impl<F: FieldBuffer> PartialEq for Residue<F> {
    fn eq(&self, other: &Self) -> bool {
        self.field == other.field && self.rep == other.rep
    }
}

impl<F: FieldBuffer> Eq for Residue<F> {}

impl<F: FieldBuffer> Residue<F> {
    #[track_caller]
    fn assert_same_residue_field(&self, other: &Self, op: &str) {
        assert!(
            self.field == other.field,
            "{op}: residues belong to different residue fields"
        );
    }

    /// Owning residue field `kappa(P)`.
    #[must_use]
    pub const fn residue_field(&self) -> &ResidueField<F> {
        &self.field
    }

    /// Canonical polynomial representative of degree `< [kappa(P) : Fq]`.
    #[must_use]
    pub const fn as_polynomial(&self) -> &Polynomial<F> {
        &self.rep
    }

    /// Whether this residue is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.rep.is_zero()
    }

    /// Return the scalar value if this residue lies in the base field `Fq`.
    #[must_use]
    pub fn as_base(&self) -> Option<Elem<F>> {
        match self.rep.degree() {
            None => Some(Elem::<F>::ZERO),
            Some(0) => Some(self.rep.coefficient(0)),
            Some(_) => None,
        }
    }

    /// Field trace `Tr_{kappa(P) / Fq}(self) in Fq`.
    #[must_use]
    pub fn trace(&self) -> Elem<F> {
        let mut acc = Elem::<F>::ZERO;
        for (i, &ti) in self.field.inner.power_traces.iter().enumerate() {
            let c = self.rep.coefficient(i);
            if !c.is_zero() && !ti.is_zero() {
                acc = acc.add(c.mul(ti));
            }
        }
        acc
    }

    /// Add two residues in the same residue field.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different residue fields (`E3`).
    #[track_caller]
    pub fn add(&self, rhs: &Self) -> Result<Self, Error> {
        self.assert_same_residue_field(rhs, "Residue::add");
        Ok(Self {
            field: self.field.clone(),
            rep: self.rep.add(&rhs.rep)?,
        })
    }

    /// Subtract two residues in the same residue field.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different residue fields (`E3`).
    #[track_caller]
    pub fn sub(&self, rhs: &Self) -> Result<Self, Error> {
        self.assert_same_residue_field(rhs, "Residue::sub");
        Ok(Self {
            field: self.field.clone(),
            rep: self.rep.sub(&rhs.rep)?,
        })
    }

    /// Negate this residue.
    #[must_use]
    pub fn neg(&self) -> Self {
        let mut rep = self.rep.clone();
        rep.negate_assign();
        Self {
            field: self.field.clone(),
            rep,
        }
    }

    /// Multiply two residues in the same residue field.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different residue fields (`E3`).
    #[track_caller]
    pub fn mul(&self, rhs: &Self) -> Result<Self, Error> {
        self.assert_same_residue_field(rhs, "Residue::mul");
        let rep = self.field.inner.plan.multiply(&self.rep, &rhs.rep)?;
        Ok(Self {
            field: self.field.clone(),
            rep,
        })
    }

    /// Invert a nonzero residue in `kappa(P)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DivisionByZero`] when `self` is zero.
    pub fn inv(&self) -> Result<Self, Error> {
        if self.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let rep = crate::geometry::plan_inv_checked(&self.field.inner.plan, &self.rep)?;
        Ok(Self {
            field: self.field.clone(),
            rep,
        })
    }

    /// Divide `self / rhs` in `kappa(P)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DivisionByZero`] when `rhs` is zero.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` belong to different residue fields (`E3`).
    #[track_caller]
    pub fn div(&self, rhs: &Self) -> Result<Self, Error> {
        self.assert_same_residue_field(rhs, "Residue::div");
        let inv = rhs.inv()?;
        self.mul(&inv)
    }
}

/// Compute `Tr_{Fq[T]/(h) / Fq}(T^i)` for `0 <= i < d` from the trace of the
/// multiplication operator `M_{T^i}`.
fn compute_power_traces<F: FieldBuffer>(
    plan: &ModulusPlan<F>,
    d: usize,
) -> Result<Vec<Elem<F>>, Error> {
    let mut traces = Vec::with_capacity(d);
    let t_poly = Polynomial::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])?;
    // Build powers T^0, T^1, ..., T^{2d - 2} mod h(T).
    let mut powers: Vec<Polynomial<F>> = Vec::with_capacity(2 * d);
    powers.push(Polynomial::one()?);
    for k in 1..(2 * d) {
        let prev = &powers[k - 1];
        let next = plan.multiply(prev, &t_poly)?;
        powers.push(next);
    }
    for i in 0..d {
        // Trace of multiplication by T^i is sum_{j=0}^{d-1} coeff_{T^j}(T^{i + j} mod h).
        let mut tr = Elem::<F>::ZERO;
        for j in 0..d {
            tr = tr.add(powers[i + j].coefficient(j));
        }
        traces.push(tr);
    }
    Ok(traces)
}

/// Apply a reduction homomorphism `mat` (`f x dim`) to a length-`dim` vector.
pub(crate) fn apply_reduction_map<F: FieldBuffer>(
    mat: &Matrix<F>,
    vec: &[Elem<F>],
) -> Result<Polynomial<F>, Error> {
    let f = mat.rows();
    let d = mat.cols();
    debug_assert_eq!(vec.len(), d);
    let mut coeffs = alloc::vec![Elem::<F>::ZERO; f];
    for (r, slot) in coeffs.iter_mut().enumerate() {
        let mut acc = Elem::<F>::ZERO;
        for (c, &v) in vec.iter().enumerate() {
            if !v.is_zero() {
                let m = mat.get(r, c);
                if !m.is_zero() {
                    acc = acc.add(m.mul(v));
                }
            }
        }
        *slot = acc;
    }
    Ok(Polynomial::from_coefficients(&coeffs)?)
}
