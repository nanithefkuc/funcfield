//! Fallible error classification (`E4`) for `funcfield`.

use core::fmt;

use gfm::CapacityError;
use order_domain::error::Error as OrderDomainError;
use poly_ring::AllocationError;
use polymat::MatrixError;

/// Fallible algebraic, validation, and resource error outcomes (`A3` / `E4`).
///
/// Programming contract violations (cross-field/space/place/parameter
/// provenance mismatches, out-of-range basis or level indices, mismatched
/// buffer/workspace geometry, and malformed precision intervals) panic before
/// mutating caller outputs (`E3`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A derived index, degree, exponent, or byte length overflowed `usize` or
    /// `i64`.
    GeometryOverflow {
        /// Static description of the overflowing calculation.
        resource: &'static str,
    },
    /// A fallible heap reservation failed.
    ReserveFailed {
        /// Requested reservation size in bytes.
        bytes: usize,
    },
    /// A computation exceeded a caller-configured [`crate::params::Limits`]
    /// ceiling.
    ResourceLimit {
        /// Static label of the constrained resource.
        resource: &'static str,
        /// Observed or required size.
        required: usize,
        /// Configured ceiling.
        limit: usize,
    },
    /// A defining polynomial or rational function failed structural validation.
    InvalidPolynomial {
        /// Static description of the violated requirement.
        reason: &'static str,
    },
    /// The supplied extension is inseparable with respect to the chosen
    /// separating element (`df/dy == 0`).
    Inseparable,
    /// The defining equation is reducible over `Fq(x)` (or has repeated
    /// factors over the algebraic closure).
    Reducible,
    /// The equation is irreducible over `Fq(x)` but its full constant field is
    /// a proper finite extension `Fq^d` of `Fq`.
    ConstantFieldExtension {
        /// Degree `d = [k_full : Fq] > 1` of the full constant field.
        degree: usize,
    },
    /// A named curve constructor rejected a singular or degenerate model.
    SingularModel {
        /// Static description of the singularity or degeneracy.
        reason: &'static str,
    },
    /// A recursive tower step failed validation at `level`.
    InvalidTower {
        /// One-based step index where validation failed.
        level: usize,
        /// Static description of the failure.
        reason: &'static str,
    },
    /// The constant field `F` does not satisfy the characteristic or order
    /// requirements of the requested curve family.
    UnsupportedField {
        /// Static name of the requested family.
        family: &'static str,
        /// Static description of the incompatibility.
        reason: &'static str,
    },
    /// Explicit parameters passed to a named curve or tower constructor are
    /// mathematically invalid.
    InvalidCurveParameters {
        /// Static description of the invalid parameter.
        reason: &'static str,
    },
    /// Division or inversion by the zero function or zero residue was
    /// requested.
    DivisionByZero,
    /// The principal divisor of the zero function is undefined.
    ZeroPrincipalDivisor,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GeometryOverflow { resource } => {
                write!(f, "geometry overflow while computing {resource}")
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes")
            }
            Self::ResourceLimit {
                resource,
                required,
                limit,
            } => write!(
                f,
                "resource limit exceeded for {resource}: required {required}, limit {limit}"
            ),
            Self::InvalidPolynomial { reason } => {
                write!(f, "invalid polynomial: {reason}")
            }
            Self::Inseparable => write!(f, "extension is inseparable in the separating variable"),
            Self::Reducible => write!(f, "defining polynomial is reducible over Fq(x)"),
            Self::ConstantFieldExtension { degree } => write!(
                f,
                "full constant field is a proper degree-{degree} extension of Fq"
            ),
            Self::SingularModel { reason } => write!(f, "singular curve model: {reason}"),
            Self::InvalidTower { level, reason } => {
                write!(f, "invalid tower at level {level}: {reason}")
            }
            Self::UnsupportedField { family, reason } => {
                write!(f, "unsupported constant field for {family}: {reason}")
            }
            Self::InvalidCurveParameters { reason } => {
                write!(f, "invalid curve parameters: {reason}")
            }
            Self::DivisionByZero => write!(f, "division by zero"),
            Self::ZeroPrincipalDivisor => {
                write!(f, "principal divisor is undefined for the zero function")
            }
        }
    }
}

impl core::error::Error for Error {}

impl From<AllocationError> for Error {
    fn from(err: AllocationError) -> Self {
        let bytes = err.elements.saturating_mul(err.element_size);
        Self::ReserveFailed { bytes }
    }
}

impl From<CapacityError> for Error {
    fn from(_: CapacityError) -> Self {
        Self::GeometryOverflow {
            resource: "dense matrix geometry",
        }
    }
}

impl From<MatrixError> for Error {
    fn from(err: MatrixError) -> Self {
        match err {
            MatrixError::GeometryOverflow { context } => {
                Self::GeometryOverflow { resource: context }
            }
            MatrixError::AllocationFailed { entries } => Self::ReserveFailed {
                bytes: entries.saturating_mul(core::mem::size_of::<usize>()),
            },
            MatrixError::Polynomial(alloc_err) => Self::from(alloc_err),
            _ => Self::GeometryOverflow {
                resource: "polynomial matrix operation",
            },
        }
    }
}

impl From<OrderDomainError> for Error {
    fn from(err: OrderDomainError) -> Self {
        match err {
            OrderDomainError::GeometryOverflow { resource } => Self::GeometryOverflow { resource },
            OrderDomainError::ReserveFailed { bytes } => Self::ReserveFailed { bytes },
            OrderDomainError::ResourceLimit {
                resource,
                required,
                limit,
            } => Self::ResourceLimit {
                resource,
                required,
                limit,
            },
            _ => Self::InvalidCurveParameters {
                reason: "order-domain validation rejected geometric export",
            },
        }
    }
}
