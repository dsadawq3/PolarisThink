// With this attribute gone `cargo check --all-targets` reports 19 dead items spread over 11
// modules, nearly all of them report-only summary fields and diagnostic accessors that are kept
// as a documented surface, not leftovers. They are not worth a crate-wide warning, so the lint is
// allowed once here instead of at 19 sites.
#![allow(dead_code)]

mod cli;
mod cmd;
mod config;
mod data;
mod gpu_lock;
mod kernels;
mod nn;
mod rng;
mod runtime;
mod supervisor;
mod telemetry;
mod text;
mod trainer;
mod vulkan;

use anyhow::Result;
use clap::Parser;
use cli::{Commands, PolarisCli};
use cmd::{
    prepare_training, run_benchmark, run_corpus, run_dataset, run_explain, run_generation,
    run_inspect, run_tokenize, run_trace, run_training, run_analyse,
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

/// Take the card before the device is opened, and hold it for the whole command.
///
/// The guard has to live in a binding that outlives the run — dropping it releases the lock — and
/// the OS releases it anyway when the process dies, so a killed or crashed run leaves nothing to
/// clean up. `None` means the operator allowed sharing: `--allow-shared-gpu` on `train`, or
/// `POLARIS_SHARE_GPU=1` for the other device commands.
fn lock_gpu(allow_shared: bool) -> Result<Option<gpu_lock::GpuLock>> {
    gpu_lock::GpuLock::acquire(&gpu_lock::GpuLock::default_path(), allow_shared)
}

/// `POLARIS_SHARE_GPU=1` is the `--allow-shared-gpu` of the commands that have no such flag.
fn share_gpu_from_env() -> bool {
    match std::env::var(gpu_lock::SHARE_ENV) {
        Ok(value) => matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"),
        Err(_) => false,
    }
}

async fn async_main() -> Result<()> {
    let args = PolarisCli::parse();

    match args.command {
        Commands::Info => {
            let _card = lock_gpu(share_gpu_from_env())?;
            let engine = VulkanEngine::new().await?;
            let dummy_telemetry = TelemetryLogger::new(0, 0, 0, None);
            dummy_telemetry.print_device_banner(&engine.info);
            println!("  Limits & Hardware Allocations:");
            println!("  • Active VRAM Allocated  : {:.2} MB", engine.allocated_vram_mb());
            println!("  • Workgroup Invocations  : 1024 max per block");
            println!("  • Wavefront Lockstep     : 64 threads (AMD GCN4)");
            println!("  • Local Data Share (LDS) : 64 KB per Compute Unit (Total: {} KB)", engine.info.compute_units * 64);
            // The dtype question is decided here, not in the kernels: a device that does not
            // expose SHADER_F16 cannot run an f16 arithmetic pipeline at all, and bf16 is not a
            // wgpu feature in this version.
            let features = engine.adapter.features();
            println!("  • Shader f16 (fp16 ALU)  : {}", if features.contains(wgpu::Features::SHADER_F16) { "yes" } else { "no" });
            println!("  • Timestamp queries      : {}", if features.contains(wgpu::Features::TIMESTAMP_QUERY) { "yes" } else { "no" });
            println!();
        }

        Commands::Bench(bench_args) => {
            let _card = lock_gpu(share_gpu_from_env())?;
            let (engine, kernels) = gpu().await?;
            run_benchmark(&engine, &kernels, bench_args).await?;
        }

        Commands::Train(train_args) => {
            // Config resolution, --print-config and --emit-config all happen before the device
            // is opened: a bad config must fail on a machine without a driver.
            let Some(resolved) = prepare_training(&train_args)? else {
                return Ok(());
            };
            // After the config is resolved and before the device exists, so a refused run exits
            // with its own message rather than a Vulkan one.
            let _card = lock_gpu(train_args.allow_shared_gpu)?;
            let (engine, kernels) = gpu().await?;
            run_training(&engine, &kernels, resolved).await?;
        }

        Commands::Task(task_args) => {
            // No device: the generator only writes three corpora and a manifest.
            crate::cmd::task::run_task(&task_args)?;
        }

        Commands::Generate(gen_args) => {
            let _card = lock_gpu(share_gpu_from_env())?;
            let (engine, kernels) = gpu().await?;
            run_generation(&engine, &kernels, gen_args).await?;
        }

        Commands::Inspect(inspect_args) => run_inspect(&inspect_args)?,

        Commands::Tokenize(tokenize_args) => run_tokenize(&tokenize_args)?,

        Commands::Dataset(dataset_args) => run_dataset(&dataset_args)?,

        // Text in, text out: no device, and no tokenizer either, so it runs on any machine.
        Commands::Corpus(corpus_args) => run_corpus(&corpus_args)?,

        // Reads nothing but its own table and PERF.md: a machine without a Vulkan driver must
        // be able to ask what a step is made of.
        Commands::Explain(explain_args) => run_explain(&explain_args)?,

        // Runs one real forward pass and reports it, so the device and the whole kernel set have
        // to be up before the buffers it reads back exist.
        Commands::Trace(trace_args) => {
            let _card = lock_gpu(share_gpu_from_env())?;
            let (engine, kernels) = gpu().await?;
            run_trace(&engine, &kernels, trace_args).await?;
        }

        // Scores a real checkpoint on the task's frozen splits: one forward per batch, so the
        // device and the whole kernel set have to be up before the report can exist.
        Commands::Analyse(analyse_args) => {
            let _card = lock_gpu(share_gpu_from_env())?;
            let (engine, kernels) = gpu().await?;
            run_analyse(&engine, &kernels, analyse_args).await?;
        }
    }

    Ok(())
}
