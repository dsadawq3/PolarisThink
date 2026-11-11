#![allow(dead_code)]

mod cli;
mod cmd;
mod config;
mod data;
mod kernels;
mod nn;
mod rng;
mod runtime;
mod telemetry;
mod text;
mod trainer;
mod vulkan;

use anyhow::Result;
use clap::Parser;
use cli::{Commands, PolarisCli};
use cmd::{
    prepare_training, run_benchmark, run_dataset, run_generation, run_inspect, run_tokenize,
    run_training,
};
use kernels::KernelRegistry;
use telemetry::TelemetryLogger;
use vulkan::VulkanEngine;

fn main() -> Result<()> {
    pollster::block_on(async_main())
}

/// Device and kernel set are created per command: the file-only commands (config printing,
/// checkpoint inspection, dataset tooling) must work on a machine without a Vulkan driver.
async fn gpu() -> Result<(VulkanEngine, KernelRegistry)> {
    let engine = VulkanEngine::new().await?;
    let kernels = KernelRegistry::new(&engine)?;
    Ok((engine, kernels))
}

async fn async_main() -> Result<()> {
    let args = PolarisCli::parse();

    match args.command {
        Commands::Info => {
            let engine = VulkanEngine::new().await?;
            let dummy_telemetry = TelemetryLogger::new(0, 0, 0, None);
            dummy_telemetry.print_device_banner(&engine.info);
            println!("  Limits & Hardware Allocations:");
            println!("  • Active VRAM Allocated  : {:.2} MB", engine.allocated_vram_mb());
            println!("  • Workgroup Invocations  : 1024 max per block");
            println!("  • Wavefront Lockstep     : 64 threads (AMD GCN4)");
            println!("  • Local Data Share (LDS) : 64 KB per Compute Unit (Total: {} KB)", engine.info.compute_units * 64);
            println!();
        }

        Commands::Bench(bench_args) => {
            let (engine, kernels) = gpu().await?;
            run_benchmark(&engine, &kernels, bench_args).await?;
        }

        Commands::Train(train_args) => {
            // Config resolution, --print-config and --emit-config all happen before the device
            // is opened: a bad config must fail on a machine without a driver.
            let Some(resolved) = prepare_training(&train_args)? else {
                return Ok(());
            };
            let (engine, kernels) = gpu().await?;
            run_training(&engine, &kernels, resolved).await?;
        }

        Commands::Generate(gen_args) => {
            let (engine, kernels) = gpu().await?;
            run_generation(&engine, &kernels, gen_args).await?;
        }

        Commands::Inspect(inspect_args) => run_inspect(&inspect_args)?,

        Commands::Tokenize(tokenize_args) => run_tokenize(&tokenize_args)?,

        Commands::Dataset(dataset_args) => run_dataset(&dataset_args)?,
    }

    Ok(())
}
