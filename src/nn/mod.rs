//! PolarisThink transformer: parameters, the pre-baked dispatch graph, the manual
//! backward pass, the optimizers and checkpoint IO.

#[cfg(test)]
mod loop_tests;
#[cfg(test)]
mod tests;
mod builder;
mod checkpoint;
mod config;
mod decode;
mod forward;
mod kv;
mod loop_depth;
mod model;
mod muon;
mod optim;
mod param;
mod subspace;
mod uniforms;

pub use config::ModelConfig;
pub use decode::Decoder;
pub use kv::KvCache;
pub use loop_depth::{sigmoid as loop_sigmoid, LoopGates, LoopSpec};
pub use model::{OptimConfig, PolarisTransformer};
pub use param::Parameter;
pub(crate) use uniforms::{make_bind_group, make_uniform_buf};
pub use uniforms::{AddTensorsUniforms, GemmUniforms};
#[cfg(test)]
pub use uniforms::AttnUniforms;
#[cfg(test)]
pub use uniforms::RoPEUniforms;
