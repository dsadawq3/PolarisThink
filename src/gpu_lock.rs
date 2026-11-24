//! One process per card.
//!
//! The RX 580 resets when two workouts share it. The measured case: two PolarisThink processes,
//! one Vulkan queue each, `amdwddmg` "stopped responding and was recovered" — Windows event 4101,
//! a black screen, and every other GPU client on the desktop dying with the driver. A second run
//! is therefore not a performance question, it is a way to lose the desktop; the honest response is
//! to refuse to start.
//!
//! # Why a file lock and not a pidfile
//!
//! A pidfile cannot tell a live holder from a crashed one: the file survives the process, so the
//! next run has to guess whether the pid it reads is still training or was recycled by something
//! else, and the guess is wrong in both directions — it refuses to start after a crash, or it
//! starts on top of a live run. [`std::fs::File::try_lock`] (stable since Rust 1.89) takes an
//! advisory exclusive lock that the *kernel* owns and drops when the last handle to the file
//! closes, including when the process is killed. There is no stale lock to clean up and no pid to
//! interpret: if the lock is held, a process is alive and holds it.
//!
//! The lock is advisory, so it only binds programs that ask for it: it stops a second PolarisThink,
//! not an unrelated Vulkan application. That is the scope of the problem it was added for.
//!
//! # Where the file lives
//!
//! `std::env::temp_dir()/polaris-gpu.lock`, so it is per-user on every platform and disappears with
//! the temp directory. `POLARIS_GPU_LOCK` overrides the path, which is what lets two copies of the
//! repository be tested side by side without fighting over one lock.

use anyhow::{anyhow, bail, Context, Result};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Overrides the lock file path; see the module header.
pub const LOCK_ENV: &str = "POLARIS_GPU_LOCK";

/// The `--allow-shared-gpu` of the commands that have no such flag of their own.
pub const SHARE_ENV: &str = "POLARIS_SHARE_GPU";

/// File name inside `std::env::temp_dir()`.
pub const DEFAULT_LOCK_NAME: &str = "polaris-gpu.lock";

/// A held exclusive GPU lock. Dropping it releases the lock; so does the process dying, which is
/// the point — there is never a stale lock to clean up.
pub struct GpuLock {
    /// Kept only so the lock stays held: closing the handle drops the kernel's lock.
    file: File,
    path: PathBuf,
}

impl GpuLock {
    /// `POLARIS_GPU_LOCK`, or `std::env::temp_dir()/polaris-gpu.lock`.
    pub fn default_path() -> PathBuf {
        match std::env::var_os(LOCK_ENV) {
            Some(value) if !value.is_empty() => PathBuf::from(value),
            _ => std::env::temp_dir().join(DEFAULT_LOCK_NAME),
        }
    }

    /// Take the card, or return `None` when sharing was allowed.
    ///
    /// `Some` holds the lock for as long as it lives, so the caller has to keep it alive for the
    /// whole command. `None` is not an error and not a degraded lock: it is the operator's
    /// decision that a second process may use the same card, expressed as `--allow-shared-gpu` or
    /// `POLARIS_SHARE_GPU=1`.
    ///
    /// A held lock is the only documented refusal: any other error from the OS (a read-only temp
    /// directory, a path that is a directory) is carried through with its context, because
    /// silently running without the lock would hide the failure that matters.
    pub fn acquire(path: &Path, allow_shared: bool) -> Result<Option<Self>> {
        if allow_shared {
            return Ok(None);
        }

        // Read plus write plus create: Windows `LockFileEx` needs an access right on the handle,
        // and the pid is written into the file afterwards for the next refused process to read.
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .with_context(|| {
                format!(
                    "cannot open the GPU lock file {}: every command that opens the device needs \
                     it, and running without it is how a second process ends up on the same card",
                    path.display()
                )
            })?;

        match file.try_lock() {
            Ok(()) => {
                write_holder_pid(&file);
                Ok(Some(Self { file, path: path.to_path_buf() }))
            }
            Err(TryLockError::WouldBlock) => {
                let holder = match read_holder_pid(path) {
                    Some(pid) => format!(", held by pid {pid}"),
                    None => String::new(),
                };
                bail!(
                    "another PolarisThink process is already using the RX 580: {path}{holder}.\n\
                     Two Vulkan queues on one RX 580 produce a driver timeout — Windows event 4101, \
                     amdwddmg \"stopped responding and was recovered\" — and the reset takes the \
                     desktop with it, so this process refuses to start.\n\
                     Wait for that run to finish, or pass --allow-shared-gpu \
                     (POLARIS_SHARE_GPU=1 for the commands that have no such flag) to share the \
                     card anyway.",
                    path = path.display(),
                );
            }
            Err(TryLockError::Error(error)) => Err(anyhow!(error)).with_context(|| {
                format!(
                    "cannot lock the GPU lock file {}: the OS refused the request and it is not \
                     the WouldBlock of a lock another process holds",
                    path.display()
                )
            }),
        }
    }

    /// The file this lock is held on, for a log line that names what the operator can inspect.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for GpuLock {
    fn drop(&mut self) {
        // Closing the handle releases the lock on every platform; unlocking first makes the intent
        // explicit and keeps the release from depending on drop order.
        let _ = self.file.unlock();
    }
}

/// Record this process's pid in the lock file so the next refused process can name the holder.
/// Failure is ignored on purpose: the pid is a diagnostic, the lock is what protects the card.
fn write_holder_pid(file: &File) {
    let mut handle = file;
    let _ = handle.set_len(0);
    let _ = handle.seek(SeekFrom::Start(0));
    let _ = writeln!(handle, "{}", std::process::id());
}

/// The pid the current holder wrote, if it is there and still parses.
fn read_holder_pid(path: &Path) -> Option<u32> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path with the process id in the name, so two builds running their tests at once cannot
    /// land on the same lock file.
    fn scratch_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("polaris-gpu-lock-{}-{tag}.lock", std::process::id()))
    }

    #[test]
    fn gpu_lock_refuses_a_second_holder_and_sharing_allows_it() {
        let path = scratch_path("second-holder");
        let _ = std::fs::remove_file(&path);

        let held = GpuLock::acquire(&path, false)
            .expect("the first acquire has nothing to refuse")
            .expect("the first acquire must hold the lock");
        assert_eq!(held.path(), path.as_path());

        // Same process, second handle: the OS refuses it exactly as it would refuse another
        // process, which is what makes this testable without a GPU.
        let refusal = match GpuLock::acquire(&path, false) {
            Ok(_) => panic!("a second holder must not get the card"),
            Err(error) => error.to_string(),
        };
        assert!(
            refusal.contains(&path.display().to_string()),
            "the refusal must name the lock path: {refusal}"
        );
        assert!(
            refusal.contains("4101"),
            "the refusal must quote the measured fact (Windows event 4101): {refusal}"
        );
        assert!(
            refusal.contains("--allow-shared-gpu"),
            "the refusal must point at the flag that overrides it: {refusal}"
        );
        assert!(
            refusal.contains("RX 580"),
            "the refusal must say which card: {refusal}"
        );

        // Sharing is the operator's decision, so it is not an error and yields no lock to hold.
        assert!(
            GpuLock::acquire(&path, true).expect("sharing is not an error").is_none(),
            "allow_shared returns None: there is nothing to hold, by the operator's choice"
        );

        // Dropping the holder releases the kernel's lock, so the next run starts normally.
        drop(held);
        assert!(
            GpuLock::acquire(&path, false).expect("the lock is free again").is_some(),
            "a released lock must be reacquirable"
        );

        let _ = std::fs::remove_file(&path);
    }
}
