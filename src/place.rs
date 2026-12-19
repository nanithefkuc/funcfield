//! Smooth projective places, checked degree-1 rational places, deterministic
//! ordering keys, runtime residue fields, discrete valuations, local
//! uniformizing parameters, and rational Laurent jets.

pub(crate) mod jet;
pub(crate) mod key;
#[allow(clippy::module_inception)]
pub(crate) mod place;
pub(crate) mod residue;

pub use jet::{ExpansionWorkspace, LaurentJet, LocalParameter};
pub use key::PlaceKey;
pub use place::{Place, PlaceValue, RationalPlace, Valuation};
pub use residue::{Residue, ResidueField};
