// SPDX-License-Identifier: Apache-2.0
// Zero-Copy SafeTensors & GGUF Header Inspector (Pure Rust, Zero llama.cpp)
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

#[derive(Debug)]
pub struct ModelSummary {
    pub format: &'static str,
    pub file_bytes: u64,
    pub tensor_count: usize,
    #[allow(dead_code)]
    pub header_bytes: usize,
}

pub fn inspect_safetensors(path: &Path) -> io::Result<ModelSummary> {
    let mut f = File::open(path)?;
    let file_bytes = f.metadata()?.len();
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let mut hdr = vec![0u8; header_len];
    f.read_exact(&mut hdr)?;
    let hdr_str = String::from_utf8_lossy(&hdr);
    // Count top-level tensor entries by counting `"data_offsets":`
    let tensor_count = hdr_str.matches("\"data_offsets\"").count();
    Ok(ModelSummary {
        format: "safetensors",
        file_bytes,
        tensor_count,
        header_bytes: header_len + 8,
    })
}

pub fn inspect_gguf(path: &Path) -> io::Result<ModelSummary> {
    let mut f = File::open(path)?;
    let file_bytes = f.metadata()?.len();
    let mut head = [0u8; 24];
    f.read_exact(&mut head)?;
    if &head[0..4] != b"GGUF" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Not a GGUF file"));
    }
    let _version = u32::from_le_bytes(head[4..8].try_into().unwrap());
    let tensor_count = u64::from_le_bytes(head[8..16].try_into().unwrap()) as usize;
    Ok(ModelSummary {
        format: "gguf",
        file_bytes,
        tensor_count,
        header_bytes: 24,
    })
}
