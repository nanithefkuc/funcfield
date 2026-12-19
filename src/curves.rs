//! Named curve and recursive tower constructors, curve bundles, and additive
//! coset fibre partitions.

pub(crate) mod constructors;
pub(crate) mod family;
pub(crate) mod fibres;

pub use constructors::{
    artin_schreier, c_ab, elliptic, garcia_stichtenoth_tame, garcia_stichtenoth_wild, hermitian,
    hyperelliptic, klein_quartic, kummer, norm_trace, projective_line, suzuki,
};
pub use family::{Curve, Family};
pub use fibres::AdditiveFibres;
