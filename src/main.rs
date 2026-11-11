#![allow(dead_code)]

mod cli;
mod cmd;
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
use cmd::{run_benchmark, run_generation, run_training};
use kernels::KernelRegistry;
use telemetry::TelemetryLogger;
use vulkan::VulkanEngine;

fn main() -> Result<()> {
    pollster::block_on(async_main())
}

async fn async_main() -> Result<()> {
    let args = PolarisCli::parse();

    let engine = VulkanEngine::new().await?;
    let kernels = KernelRegistry::new(&engine)?;

    match args.command {
        Commands::Info => {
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
            run_benchmark(&engine, &kernels, bench_args).await?;
        }

        Commands::Train(train_args) => {
            run_training(&engine, &kernels, train_args).await?;
        }

        Commands::Generate(gen_args) => {
            run_generation(&engine, &kernels, gen_args).await?;
        }
    }

    Ok(())
}
