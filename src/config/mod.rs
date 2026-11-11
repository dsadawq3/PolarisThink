//! Declarative run configuration.
//!
//! A training run is described by one `ResolvedTrain`: model geometry, optimizer, data,
//! bookkeeping and runtime pacing. It is produced by `resolve`, which applies CLI flag >
//! `polaris.toml` > built-in default one field at a time, so `cmd::train` never reads a raw
//! flag and there is exactly one place where a default can change.
//!
//! The specs are plain data and validate themselves; the checks that depend on the kernels
//! delegate to `ModelConfig::validate` instead of restating its bounds.

mod data;
mod file;
mod model;
mod optim;
mod resolve;
mod run;
mod runtime;

pub use data::DataSpec;
pub use file::{to_toml_string, FileConfig};
pub use model::ModelSpec;
pub use optim::OptimSpec;
pub use resolve::{resolve, ResolvedTrain};
pub use run::RunSpec;
pub use runtime::RuntimeSpec;
