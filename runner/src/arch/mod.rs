//! One architecture's configuration and graph order, read from GGUF metadata.
//!
//! The rule for this module: no shape comes from the command line. Every dimension the model
//! was built with is in the file's metadata, and guessing one (heads, rope dimensions, epsilon)
//! produces text that is subtly wrong instead of failing.

// `llama` family first; other families are added as their metadata keys are understood.
