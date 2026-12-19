//! Curve family tags (`Family`) and curve bundles (`Curve<F>`).

use core::fmt;

use fgf::FieldBuffer;

use crate::field::FunctionField;
use crate::place::RationalPlace;

/// Classification tag for curves constructed via `funcfield::curves`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Family {
    /// Genus-0 projective line `P^1 = Fq(x)`.
    ProjectiveLine,
    /// Nonsingular Weierstrass elliptic curve (`g = 1`).
    Elliptic,
    /// Nonsingular hyperelliptic curve `y^2 + h(x) y = f(x)`.
    Hyperelliptic,
    /// Smooth `C_{a, b}` plane curve (`gcd(a, b) = 1`).
    Cab,
    /// Artin–Schreier curve `y^r + y = f(x)`.
    ArtinSchreier,
    /// Tame Kummer curve `y^n = f(x)`.
    Kummer,
    /// Maximal Hermitian curve `y^q + y = x^{q + 1}` over `F_{q^2}`.
    Hermitian,
    /// Norm–Trace curve `Tr(y) = N(x)` over `F_{q^r}`.
    NormTrace,
    /// Optimal Suzuki curve `y^q - y = x^{q_0}(x^q - x)` over `F_{2^{2m+1}}`.
    Suzuki,
    /// Klein quartic `y^3 + x^3 y + x = 0` (`g = 3`, `char != 7`).
    KleinQuartic,
    /// Garcia–Stichtenoth optimal wild recursive tower over `F_{r^2}`.
    GarciaStichtenothWild,
    /// Garcia–Stichtenoth tame recursive tower in odd characteristic.
    GarciaStichtenothTame,
}

/// A certified named algebraic curve or recursive tower bundled with its
/// [`Family`] classification and distinguished rational pole (when canonical).
#[derive(Clone)]
pub struct Curve<F: FieldBuffer> {
    family: Family,
    field: FunctionField<F>,
    distinguished_pole: Option<RationalPlace<F>>,
}

impl<F: FieldBuffer> fmt::Debug for Curve<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Curve")
            .field("family", &self.family)
            .field("genus", &self.field.genus())
            .field("has_distinguished_pole", &self.distinguished_pole.is_some())
            .finish()
    }
}

impl<F: FieldBuffer> Curve<F> {
    pub(crate) fn new(
        family: Family,
        field: FunctionField<F>,
        distinguished_pole: Option<RationalPlace<F>>,
    ) -> Self {
        Self {
            family,
            field,
            distinguished_pole,
        }
    }

    /// Curve family classification tag.
    #[must_use]
    pub const fn family(&self) -> Family {
        self.family
    }

    /// Borrow the underlying certified [`FunctionField`].
    #[must_use]
    pub const fn field(&self) -> &FunctionField<F> {
        &self.field
    }

    /// Consume this bundle and return the underlying [`FunctionField`].
    #[must_use]
    pub fn into_field(self) -> FunctionField<F> {
        self.field
    }

    /// Genus `g` of the smooth projective curve.
    #[must_use]
    pub fn genus(&self) -> usize {
        self.field.genus()
    }

    /// Distinguished rational pole `P_inf` (when the family has a unique
    /// canonical rational place at infinity, such as `Hermitian`, `NormTrace`,
    /// `Suzuki`, `Cab`, `Elliptic`, and Garcia–Stichtenoth towers).
    #[must_use]
    pub const fn distinguished_pole(&self) -> Option<&RationalPlace<F>> {
        self.distinguished_pole.as_ref()
    }
}
