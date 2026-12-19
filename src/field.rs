//! Function-field presentations: concrete [`FunctionField`] handle over three
//! first-class peer presentations ([`RationalField`], [`SimpleExtension`], and
//! [`RecursiveTower`] with [`TowerStep`]).

pub(crate) mod rational;
pub(crate) mod simple;
pub(crate) mod tower;
pub(crate) mod unified;

pub use rational::RationalField;
pub use simple::SimpleExtension;
pub use tower::{RecursiveTower, TowerStep};
pub use unified::FunctionField;
