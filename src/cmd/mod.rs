pub mod bench;
pub mod generate;
pub mod train;

pub use bench::run_benchmark;
pub use generate::run_generation;
pub use train::run_training;
