//! File system operations for TLDR
//!
//! This module provides file tree traversal, ignore pattern handling, and
//! bounded (size-gated) file readers that prevent OOM on large inputs.

pub mod read_bounded;
pub mod tree;

pub use read_bounded::{
    check_file_size, is_oversize, read_bounded, read_to_string_bounded, TLDR_MAX_FILE_SIZE_BYTES,
    TLDR_SEARCH_MAX_BYTES,
};
pub use tree::get_file_tree;
