//! Compression using Zstd with dictionary support
//!
//! Static indexes use maximum compression (level 22).
//!
//! # Usage
//!
//! ```rust
//! use summa_core::compression::{compress, decompress, CompressionLevel};
//!
//! let data = b"Hello, World!";
//! let compressed = compress(data, CompressionLevel::MAX).unwrap();
//! let decompressed = decompress(&compressed).unwrap();
//! ```

mod zstd;

pub use self::zstd::{
    CompressionDict, CompressionLevel, compress, decompress, decompress_limited,
    decompress_with_dict, decompress_with_dict_limited,
};
