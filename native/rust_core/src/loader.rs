// SPDX-License-Identifier: Apache-2.0
// Zero-Copy mmap SafeTensors & GGUF Loader (Pure Rust, Zero llama.cpp, Zero external crates)
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::os::unix::io::AsRawFd;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorSpan {
    pub data_start: usize, // byte offset from start of mmap file
    pub byte_len: usize,
    pub is_f16: bool,
}

#[derive(Debug)]
pub struct ModelSummary {
    pub format: &'static str,
    pub file_bytes: u64,
    pub tensor_count: usize,
    #[allow(dead_code)]
    pub header_bytes: usize,
}

unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

pub struct MmapSafeTensors {
    ptr: *mut u8,
    len: usize,
    pub tensors: HashMap<String, TensorSpan>,
}

impl MmapSafeTensors {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let file_len = f.metadata()?.len() as usize;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr = vec![0u8; header_len];
        f.read_exact(&mut hdr)?;
        let hdr_str = String::from_utf8_lossy(&hdr);

        let data_base = 8 + header_len;
        let tensors = parse_safetensors_offsets(&hdr_str, data_base);

        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                file_len,
                PROT_READ,
                MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if raw as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: raw as *mut u8,
            len: file_len,
            tensors,
        })
    }

    pub fn base_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn byte_len(&self) -> usize {
        self.len
    }

    pub fn get(&self, name: &str) -> Option<&TensorSpan> {
        self.tensors.get(name)
    }
}

impl Drop for MmapSafeTensors {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

/// Minimal zero-dependency parser for SafeTensors JSON header: extracts every tensor's
/// `"data_offsets":[start,end]` relative to `data_base`.
fn parse_safetensors_offsets(hdr: &str, data_base: usize) -> HashMap<String, TensorSpan> {
    let mut map = HashMap::new();
    let bytes = hdr.as_bytes();
    let mut i = 0usize;
    let n = bytes.len();

    while i < n {
        // Find `"data_offsets"`
        if let Some(rel) = hdr[i..].find("\"data_offsets\"") {
            let pos = i + rel;
            // Walk backwards from `pos` to find the enclosing tensor key `"name":{...`
            let prefix = &hdr[..pos];
            if let Some(open_brace) = prefix.rfind('{') {
                let before_brace = prefix[..open_brace].trim_end();
                if let Some(colon_stripped) = before_brace.strip_suffix(':') {
                    let key_part = colon_stripped.trim_end();
                    if key_part.ends_with('"') {
                        let inner = &key_part[..key_part.len() - 1];
                        if let Some(q0) = inner.rfind('"') {
                            let name = &inner[q0 + 1..];
                            // Parse `[start, end]` after `"data_offsets"`
                            if let Some(lb) = hdr[pos..].find('[') {
                                if let Some(rb) = hdr[pos + lb..].find(']') {
                                    let nums = &hdr[pos + lb + 1..pos + lb + rb];
                                    let mut parts = nums.split(',');
                                    if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                                        if let (Ok(s0), Ok(s1)) =
                                            (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                                        {
                                            let is_f16 = hdr[open_brace..pos].contains("\"F16\"");
                                            map.insert(
                                                name.to_string(),
                                                TensorSpan {
                                                    data_start: data_base + s0,
                                                    byte_len: s1.saturating_sub(s0),
                                                    is_f16,
                                                },
                                            );
                                        }
                                    }
                                    i = pos + lb + rb + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            i = pos + 14;
        } else {
            break;
        }
    }
    map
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
