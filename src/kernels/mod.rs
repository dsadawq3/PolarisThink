//! Vulkan compute kernels: every WGSL shader in one module per family, plus the registry
//! that compiles them and the dispatch helpers the model graph calls.
//!
//! Shader modules only hold the WGSL sources; `registry` owns the pipelines, the optional
//! GPU profiler and the variant selection between the scalar and the float4 GEMM.

pub mod attention;
mod common;
mod embed;
mod gemm;
mod isa;
mod loss;
mod loopops;
mod mix;
mod norm;
mod optim;
mod popcount_gemm;
mod registry;
mod rope;
mod swiglu;
mod transpose;

pub use common::dispatch_1d_safe;
pub use gemm::GemmVariant;
pub use norm::{RMSNORM_BWD_ROWS, SQNORM_GROUPS};
pub use registry::KernelRegistry;
