//! Resource ceiling configuration (`Limits`) guarding function-field
//! construction, normalization, enumeration, and Riemann–Roch computations.

use crate::error::Error;

/// Default ceiling on dense product-basis extension degree `[K : Fq(x)]`.
pub const DEFAULT_MAX_EXTENSION_DEGREE: usize = 64;

/// Default ceiling on a single relative tower step degree `[K_i : K_{i-1}]`.
pub const DEFAULT_MAX_RELATIVE_DEGREE: usize = 64;

/// Default ceiling on defining-equation coefficient degree in `x`.
pub const DEFAULT_MAX_COEFFICIENT_DEGREE: usize = 4_096;

/// Default ceiling on recursive tower height `m`.
pub const DEFAULT_MAX_TOWER_HEIGHT: usize = 16;

/// Default ceiling on function-field genus `g`.
pub const DEFAULT_MAX_GENUS: usize = 65_536;

/// Default ceiling on closed place degree `[kappa(P) : Fq]`.
pub const DEFAULT_MAX_PLACE_DEGREE: usize = 64;

/// Default ceiling on enumerated places in one query.
pub const DEFAULT_MAX_PLACES: usize = 262_144;

/// Default ceiling on absolute divisor degree or support weight.
pub const DEFAULT_MAX_DIVISOR_DEGREE: usize = 1_048_576;

/// Default ceiling on local Laurent expansion precision span.
pub const DEFAULT_MAX_PRECISION: usize = 16_384;

/// Default ceiling on relative trace-dual candidate-box dimension.
pub const DEFAULT_MAX_CANDIDATE_DIMENSION: usize = 4_096;

/// Default ceiling on intermediate workspace allocation in bytes (`64 MiB`).
pub const DEFAULT_MAX_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

/// Explicit resource bounds enforced by fallible `funcfield` constructors and
/// queries.
///
/// `max_extension_degree` bounds dense `Fq[x]`-module / product-basis
/// materialization (such as general Round-2 and Hess over `Fq[x]`); certified
/// high-height recursive towers may exceed this bound when evaluated through
/// relative step algorithms bounded by `max_relative_degree`,
/// `max_tower_height`, `max_candidate_dimension`, and `max_workspace_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(clippy::struct_field_names)]
pub struct Limits {
    max_extension_degree: usize,
    max_relative_degree: usize,
    max_coefficient_degree: usize,
    max_tower_height: usize,
    max_genus: usize,
    max_place_degree: usize,
    max_places: usize,
    max_divisor_degree: usize,
    max_precision: usize,
    max_candidate_dimension: usize,
    max_workspace_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self::new()
    }
}

impl Limits {
    /// Create `Limits` initialized to all crate defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_extension_degree: DEFAULT_MAX_EXTENSION_DEGREE,
            max_relative_degree: DEFAULT_MAX_RELATIVE_DEGREE,
            max_coefficient_degree: DEFAULT_MAX_COEFFICIENT_DEGREE,
            max_tower_height: DEFAULT_MAX_TOWER_HEIGHT,
            max_genus: DEFAULT_MAX_GENUS,
            max_place_degree: DEFAULT_MAX_PLACE_DEGREE,
            max_places: DEFAULT_MAX_PLACES,
            max_divisor_degree: DEFAULT_MAX_DIVISOR_DEGREE,
            max_precision: DEFAULT_MAX_PRECISION,
            max_candidate_dimension: DEFAULT_MAX_CANDIDATE_DIMENSION,
            max_workspace_bytes: DEFAULT_MAX_WORKSPACE_BYTES,
        }
    }

    /// Set the dense extension-degree ceiling `[K : Fq(x)]`.
    #[must_use]
    pub const fn with_max_extension_degree(mut self, max_extension_degree: usize) -> Self {
        self.max_extension_degree = max_extension_degree;
        self
    }

    /// Set the per-step relative extension degree ceiling `[K_i : K_{i-1}]`.
    #[must_use]
    pub const fn with_max_relative_degree(mut self, max_relative_degree: usize) -> Self {
        self.max_relative_degree = max_relative_degree;
        self
    }

    /// Set the defining-equation `x`-degree ceiling.
    #[must_use]
    pub const fn with_max_coefficient_degree(mut self, max_coefficient_degree: usize) -> Self {
        self.max_coefficient_degree = max_coefficient_degree;
        self
    }

    /// Set the recursive tower height ceiling.
    #[must_use]
    pub const fn with_max_tower_height(mut self, max_tower_height: usize) -> Self {
        self.max_tower_height = max_tower_height;
        self
    }

    /// Set the genus ceiling.
    #[must_use]
    pub const fn with_max_genus(mut self, max_genus: usize) -> Self {
        self.max_genus = max_genus;
        self
    }

    /// Set the closed-place degree ceiling.
    #[must_use]
    pub const fn with_max_place_degree(mut self, max_place_degree: usize) -> Self {
        self.max_place_degree = max_place_degree;
        self
    }

    /// Set the place-enumeration count ceiling.
    #[must_use]
    pub const fn with_max_places(mut self, max_places: usize) -> Self {
        self.max_places = max_places;
        self
    }

    /// Set the divisor-degree / support-weight ceiling.
    #[must_use]
    pub const fn with_max_divisor_degree(mut self, max_divisor_degree: usize) -> Self {
        self.max_divisor_degree = max_divisor_degree;
        self
    }

    /// Set the local Laurent-expansion precision ceiling.
    #[must_use]
    pub const fn with_max_precision(mut self, max_precision: usize) -> Self {
        self.max_precision = max_precision;
        self
    }

    /// Set the relative trace-dual candidate-box dimension ceiling.
    #[must_use]
    pub const fn with_max_candidate_dimension(mut self, max_candidate_dimension: usize) -> Self {
        self.max_candidate_dimension = max_candidate_dimension;
        self
    }

    /// Set the intermediate workspace byte ceiling.
    #[must_use]
    pub const fn with_max_workspace_bytes(mut self, max_workspace_bytes: usize) -> Self {
        self.max_workspace_bytes = max_workspace_bytes;
        self
    }

    /// Dense extension-degree ceiling.
    #[must_use]
    pub const fn max_extension_degree(&self) -> usize {
        self.max_extension_degree
    }

    /// Relative tower step degree ceiling.
    #[must_use]
    pub const fn max_relative_degree(&self) -> usize {
        self.max_relative_degree
    }

    /// Defining-equation `x`-degree ceiling.
    #[must_use]
    pub const fn max_coefficient_degree(&self) -> usize {
        self.max_coefficient_degree
    }

    /// Recursive tower height ceiling.
    #[must_use]
    pub const fn max_tower_height(&self) -> usize {
        self.max_tower_height
    }

    /// Genus ceiling.
    #[must_use]
    pub const fn max_genus(&self) -> usize {
        self.max_genus
    }

    /// Closed-place degree ceiling.
    #[must_use]
    pub const fn max_place_degree(&self) -> usize {
        self.max_place_degree
    }

    /// Place-enumeration count ceiling.
    #[must_use]
    pub const fn max_places(&self) -> usize {
        self.max_places
    }

    /// Divisor-degree ceiling.
    #[must_use]
    pub const fn max_divisor_degree(&self) -> usize {
        self.max_divisor_degree
    }

    /// Local expansion precision ceiling.
    #[must_use]
    pub const fn max_precision(&self) -> usize {
        self.max_precision
    }

    /// Relative trace-dual candidate-box dimension ceiling.
    #[must_use]
    pub const fn max_candidate_dimension(&self) -> usize {
        self.max_candidate_dimension
    }

    /// Intermediate workspace byte ceiling.
    #[must_use]
    pub const fn max_workspace_bytes(&self) -> usize {
        self.max_workspace_bytes
    }

    pub(crate) fn check_extension_degree(self, required: usize) -> Result<(), Error> {
        check_ceiling("extension degree", required, self.max_extension_degree)
    }

    pub(crate) fn check_relative_degree(self, required: usize) -> Result<(), Error> {
        check_ceiling("relative degree", required, self.max_relative_degree)
    }

    pub(crate) fn check_coefficient_degree(self, required: usize) -> Result<(), Error> {
        check_ceiling("coefficient degree", required, self.max_coefficient_degree)
    }

    pub(crate) fn check_tower_height(self, required: usize) -> Result<(), Error> {
        check_ceiling("tower height", required, self.max_tower_height)
    }

    pub(crate) fn check_genus(self, required: usize) -> Result<(), Error> {
        check_ceiling("genus", required, self.max_genus)
    }

    pub(crate) fn check_place_degree(self, required: usize) -> Result<(), Error> {
        check_ceiling("place degree", required, self.max_place_degree)
    }

    pub(crate) fn check_places(self, required: usize) -> Result<(), Error> {
        check_ceiling("place count", required, self.max_places)
    }

    pub(crate) fn check_divisor_degree(self, required: usize) -> Result<(), Error> {
        check_ceiling("divisor degree", required, self.max_divisor_degree)
    }

    pub(crate) fn check_precision(self, required: usize) -> Result<(), Error> {
        check_ceiling("expansion precision", required, self.max_precision)
    }

    pub(crate) fn check_candidate_dimension(self, required: usize) -> Result<(), Error> {
        check_ceiling(
            "candidate space dimension",
            required,
            self.max_candidate_dimension,
        )
    }

    pub(crate) fn check_workspace_bytes(self, required: usize) -> Result<(), Error> {
        check_ceiling("workspace bytes", required, self.max_workspace_bytes)
    }

    pub(crate) fn to_order_domain(self) -> order_domain::params::Limits {
        order_domain::params::Limits::default()
            .with_max_horizon(self.max_divisor_degree.max(self.max_places).max(1024))
            .with_max_workspace_bytes(self.max_workspace_bytes)
    }
}

fn check_ceiling(resource: &'static str, required: usize, limit: usize) -> Result<(), Error> {
    if required > limit {
        return Err(Error::ResourceLimit {
            resource,
            required,
            limit,
        });
    }
    Ok(())
}
