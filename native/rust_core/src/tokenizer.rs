// SPDX-License-Identifier: Apache-2.0
// Zero-Dependency Rust ByteLevel BPE Tokenizer for Muse-Glimmer-1.5 (tokenizer.json)
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct BpeTokenizer {
    id_to_bytes: Vec<Vec<u8>>,
    token_to_id: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

fn parse_hex4(bytes: &[u8], pos: usize) -> Option<u32> {
    let hex = bytes.get(pos..pos + 4)?;
    if !hex.iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    u32::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()
}

/// Reads the JSON string whose opening quote is at `*pos`, leaving `*pos` after the closing quote.
/// Half of a surrogate pair on its own becomes U+FFFD.
pub(crate) fn parse_json_string(bytes: &[u8], pos: &mut usize) -> Option<String> {
    if *pos >= bytes.len() || bytes[*pos] != b'"' {
        return None;
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        *pos += 1;
        if b == b'"' {
            return Some(out);
        }
        if b == b'\\' && *pos < bytes.len() {
            let esc = bytes[*pos];
            *pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'u' => match parse_hex4(bytes, *pos) {
                    Some(code) => {
                        *pos += 4;
                        let mut cp = code;
                        if (0xD800..=0xDBFF).contains(&code) && bytes[*pos..].starts_with(b"\\u") {
                            if let Some(low @ 0xDC00..=0xDFFF) = parse_hex4(bytes, *pos + 2) {
                                *pos += 6;
                                cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        out.push(char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER));
                    }
                    None => out.push('u'),
                },
                other => out.push(other as char),
            }
        } else if b < 0x80 {
            out.push(b as char);
        } else {
            // Multi-byte UTF-8 sequence inside JSON string
            let start = *pos - 1;
            let width = if b & 0xE0 == 0xC0 {
                2
            } else if b & 0xF0 == 0xE0 {
                3
            } else {
                4
            };
            let end = (start + width).min(bytes.len());
            if let Ok(s) = std::str::from_utf8(&bytes[start..end]) {
                out.push_str(s);
            }
            *pos = end;
        }
    }
    None
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    skip_ws(bytes, pos);
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos == start {
        return None;
    }
    std::str::from_utf8(&bytes[start..*pos]).ok()?.parse().ok()
}

fn find_subslice(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| start + i)
}

impl BpeTokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("read tokenizer.json: {}", e))?;
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); 202048];
        let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(210_000);
        let mut merge_ranks: HashMap<(String, String), usize> = HashMap::with_capacity(450_000);

        // 1. Parse "vocab": { "tok": id, ... }
        if let Some(vpos) = find_subslice(&data, b"\"vocab\":", 0) {
            let mut pos = vpos + 8;
            skip_ws(&data, &mut pos);
            if pos < data.len() && data[pos] == b'{' {
                pos += 1;
                loop {
                    skip_ws(&data, &mut pos);
                    if pos >= data.len() || data[pos] == b'}' {
                        break;
                    }
                    if data[pos] == b',' {
                        pos += 1;
                        continue;
                    }
                    let tok = match parse_json_string(&data, &mut pos) {
                        Some(s) => s,
                        None => break,
                    };
                    skip_ws(&data, &mut pos);
                    if pos < data.len() && data[pos] == b':' {
                        pos += 1;
                    }
                    let id = match parse_u32(&data, &mut pos) {
                        Some(n) => n,
                        None => break,
                    };
                    let idx = id as usize;
                    if idx >= id_to_bytes.len() {
                        id_to_bytes.resize(idx + 1, Vec::new());
                    }
                    let mut raw = Vec::with_capacity(tok.len());
                    for ch in tok.chars() {
                        if let Some(&b) = char_to_byte.get(&ch) {
                            raw.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                    id_to_bytes[idx] = raw;
                    token_to_id.insert(tok, id);
                }
            }
        }

        // 2. Parse "added_tokens": [ { "id": ..., "content": ... }, ... ]
        if let Some(apos) = find_subslice(&data, b"\"added_tokens\":", 0) {
            let mut pos = apos + 15;
            if let Some(end_bracket) = find_subslice(&data, b"\"normalizer\":", pos) {
                while let Some(id_key) = find_subslice(&data, b"\"id\":", pos) {
                    if id_key >= end_bracket {
                        break;
                    }
                    let mut p = id_key + 5;
                    let id = match parse_u32(&data, &mut p) {
                        Some(n) => n,
                        None => {
                            pos = p;
                            continue;
                        }
                    };
                    if let Some(ckey) = find_subslice(&data, b"\"content\":", p) {
                        if ckey < end_bracket {
                            let mut cp = ckey + 10;
                            skip_ws(&data, &mut cp);
                            if let Some(content) = parse_json_string(&data, &mut cp) {
                                let idx = id as usize;
                                if idx >= id_to_bytes.len() {
                                    id_to_bytes.resize(idx + 1, Vec::new());
                                }
                                id_to_bytes[idx] = content.as_bytes().to_vec();
                                token_to_id.insert(content, id);
                                pos = cp;
                                continue;
                            }
                        }
                    }
                    pos = p;
                }
            }
        }

        // 3. Parse "merges": [ ["a", "b"], ... ]
        if let Some(mpos) = find_subslice(&data, b"\"merges\":", 0) {
            let mut pos = mpos + 9;
            skip_ws(&data, &mut pos);
            if pos < data.len() && data[pos] == b'[' {
                pos += 1;
                let mut rank = 0usize;
                loop {
                    skip_ws(&data, &mut pos);
                    if pos >= data.len() || data[pos] == b']' {
                        break;
                    }
                    if data[pos] == b',' {
                        pos += 1;
                        continue;
                    }
                    if data[pos] == b'[' {
                        pos += 1;
                        skip_ws(&data, &mut pos);
                        let a = match parse_json_string(&data, &mut pos) {
                            Some(s) => s,
                            None => break,
                        };
                        skip_ws(&data, &mut pos);
                        if pos < data.len() && data[pos] == b',' {
                            pos += 1;
                        }
                        skip_ws(&data, &mut pos);
                        let b = match parse_json_string(&data, &mut pos) {
                            Some(s) => s,
                            None => break,
                        };
                        skip_ws(&data, &mut pos);
                        if pos < data.len() && data[pos] == b']' {
                            pos += 1;
                        }
                        merge_ranks.insert((a, b), rank);
                        rank += 1;
                    } else if data[pos] == b'"' {
                        if let Some(pair) = parse_json_string(&data, &mut pos) {
                            if let Some((a, b)) = pair.split_once(' ') {
                                merge_ranks.insert((a.to_string(), b.to_string()), rank);
                                rank += 1;
                            }
                        }
                    } else {
                        pos += 1;
                    }
                }
            }
        }

        Ok(Self {
            id_to_bytes,
            token_to_id,
            merge_ranks,
            byte_to_char,
        })
    }

    /// Raw bytes of `ids`. One character may be split across tokens, so a partial list of ids
    /// does not have to be valid UTF-8.
    pub fn decode_bytes(&self, ids: &[i32]) -> Vec<u8> {
        let mut raw = Vec::new();
        for &id in ids {
            if id >= 0 && (id as usize) < self.id_to_bytes.len() {
                raw.extend_from_slice(&self.id_to_bytes[id as usize]);
            }
        }
        raw
    }

    /// One token per byte (id == byte value), so tests can cut a character anywhere.
    #[cfg(test)]
    pub fn byte_level_for_tests() -> Self {
        let (byte_to_char, _) = build_gpt2_byte_maps();
        Self {
            id_to_bytes: (0..=255u8).map(|b| vec![b]).collect(),
            token_to_id: (0..256).map(|b| (byte_to_char[b].to_string(), b as u32)).collect(),
            merge_ranks: HashMap::new(),
            byte_to_char,
        }
    }

    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        // Split on whitespace boundaries (keeping leading space with each piece, GPT-2 style)
        let mut pieces: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch == '\n' {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                pieces.push("\n".to_string());
            } else if ch == ' ' {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                cur.push(' ');
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            pieces.push(cur);
        }

        let mut ids = Vec::new();
        for piece in pieces {
            let mut syms: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            while syms.len() > 1 {
                let mut best_rank = usize::MAX;
                let mut best_idx = usize::MAX;
                for i in 0..syms.len() - 1 {
                    if let Some(&r) = self.merge_ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                        if r < best_rank {
                            best_rank = r;
                            best_idx = i;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                let merged = format!("{}{}", syms[best_idx], syms[best_idx + 1]);
                syms[best_idx] = merged;
                syms.remove(best_idx + 1);
            }
            for s in syms {
                if let Some(&id) = self.token_to_id.get(&s) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Format a Muse-Glimmer-1.5 chat prompt into exact official token IDs.
    /// When `reasoning` is false, appends ` to=user<|message|>` (`[328, 76976, 200023]`)
    /// so Glimmer responds directly in the user's language (matching `reasoning_effort="none"`).
    pub fn encode_chat(&self, system: Option<&str>, user_prompt: &str, reasoning: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        ids.push(200000); // <|begin_of_text|>
        if let Some(sys) = system {
            ids.push(200022); // <|start|>
            ids.push(15651);  // system
            ids.push(200023); // <|message|>
            ids.extend(self.encode_text(sys));
            ids.push(200008); // <|eot|>
        }
        ids.push(200022); // <|start|>
        ids.push(1556);   // user
        ids.push(200023); // <|message|>
        ids.extend(self.encode_text(user_prompt));
        ids.push(200008); // <|eot|>
        ids.push(200022); // <|start|>
        ids.push(140680); // assistant
        if !reasoning {
            ids.push(328);    // " to"
            ids.push(76976);  // "=user"
            ids.push(200023); // <|message|>
        }
        ids
    }
}
