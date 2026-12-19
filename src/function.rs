//! Global function-field elements ([`Function`]) and distinct presentation
//! value types ([`RationalFunction`], [`SimpleElement`], [`TowerElement`]).

pub(crate) mod rational;
pub(crate) mod simple;
pub(crate) mod tower;
pub(crate) mod unified;

pub use rational::RationalFunction;
pub use simple::SimpleElement;
pub use tower::TowerElement;
pub use unified::Function;
pub(crate) use unified::FunctionVal;
