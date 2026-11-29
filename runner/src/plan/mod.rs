//! The plan: a whole decode step described once, then executed with no host work per token.
//!
//! This is the "OS" part of the runner. A step is not a sequence of calls the host makes; it is
//! a list of dispatches over an arena of buffers, built once for a model and replayed for every
//! token with only the position uniform rewritten. The pieces:
//!
//! - [`arena`] — one big allocation carved into named ranges, so no dispatch allocates and no
//!   buffer is ever rebound;
//! - [`Plan`] — the ordered dispatch list, each entry naming a kernel, its buffers, its grid and
//!   which uniform fields change per token;
//! - [`Fusion`] — where two stages are allowed to become one dispatch: only when the intermediate
//!   fits in LDS (64 KiB) or registers, and only with a measurement that says it won;
//!
//! The planner never talks to the device. It produces a description; the device layer replays it.
//! That split is what lets a new format, kernel or architecture be added without touching the
//! executor, and vice versa.
//!
//! `arena` and `plan` land here; the module is wired into `main.rs` when they do.
