//! Unified integration test binary for `funcfield`.
//!
//! Keeping all pure-functional integration modules in one binary avoids
//! redundant generic monomorphizations across 8 binaries and merges generic
//! instantiation coverage accurately (`zero_alloc.rs` and `backend.rs` stay
//! separate due to `#[global_allocator]` and feature gating).

mod api_coverage;
mod curves;
mod differentials;
mod hess_rr;
mod one_point;
mod simple;
mod torture;
mod towers;
