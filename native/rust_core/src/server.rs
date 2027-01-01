// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Zero-Dependency Rust OpenAI-Compatible HTTP/1.1 + SSE Server
// Powered by: Bare-Metal Metal 4 + DFlash-2 + Blood 0.0.29 (PEND / PHOTON / Sleep / TruthGuard)
use crate::blood_ffi;
use crate::glimmer::GlimmerEngine;
use crate::memory::OntologyMemory;
use crate::photon::PhotonScheduler;
use crate::tokenizer::BpeTokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn extract_json_str_after(body: &str, key: &str, start: usize) -> Option<(String, usize)> {
    let idx = body[start..].find(key)? + start + key.len();
    let rest = &body[idx..];
    let q_start = rest.find('"')? + 1;
    let bytes = rest.as_bytes();
    let mut i = q_start;
    let mut out = String::new();
    while i < bytes.len() {
        let b = bytes[i];
        i += 1;
        if b == b'"' {
            return Some((out, idx + i));
        }
        if b == b'\\' && i < bytes.len() {
            let esc = bytes[i];
            i += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                other => out.push(other as char),
            }
        } else if b < 0x80 {
            out.push(b as char);
        } else {
            let s0 = i - 1;
            let w = if b & 0xE0 == 0xC0 {
                2
            } else if b & 0xF0 == 0xE0 {
                3
            } else {
                4
            };
            let end = (s0 + w).min(bytes.len());
            if let Ok(s) = std::str::from_utf8(&bytes[s0..end]) {
                out.push_str(s);
            }
            i = end;
        }
    }
    None
}

fn extract_json_bool(body: &str, key: &str) -> bool {
    if let Some(idx) = body.find(key) {
        let tail = body[idx + key.len()..].trim_start();
        if let Some(after_colon) = tail.strip_prefix(':') {
            return after_colon.trim_start().starts_with("true");
        }
    }
    false
}

fn extract_json_usize(body: &str, key: &str, default_val: usize) -> usize {
    if let Some(idx) = body.find(key) {
        let tail = body[idx + key.len()..].trim_start();
        if let Some(after_colon) = tail.strip_prefix(':') {
            let digits: String = after_colon
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(v) = digits.parse::<usize>() {
                return v;
            }
        }
    }
    default_val
}

fn extract_chat_messages(body: &str) -> (Option<String>, String) {
    let mut system_msg: Option<String> = None;
    let mut user_msg = String::new();
    let mut pos = 0usize;
    while let Some((role, next_pos)) = extract_json_str_after(body, "\"role\"", pos) {
        if let Some((content, end_pos)) = extract_json_str_after(body, "\"content\"", next_pos) {
            if role == "system" {
                system_msg = Some(content);
            } else if role == "user" {
                user_msg = content;
            }
            pos = end_pos;
        } else {
            pos = next_pos;
        }
    }
    if user_msg.is_empty() {
        if let Some((p, _)) = extract_json_str_after(body, "\"prompt\"", 0) {
            user_msg = p;
        }
    }
    (system_msg, user_msg)
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn run_server(
    host: &str,
    port: u16,
    metallib_path: &Path,
    model_dir: &Path,
    draft_dir: Option<&Path>,
    block_size: u32,
    default_pend: bool,
) {
    let tok_path = model_dir.join("tokenizer.json");
    println!("[ForkMind v4 Server] Loading Rust BPE tokenizer from {:?}...", tok_path);
    let tokenizer = BpeTokenizer::load(&tok_path).expect("load tokenizer.json");
    let mut engine = GlimmerEngine::load(metallib_path, model_dir, draft_dir);
    let mem_path = if let Ok(p) = std::env::var("FORKMIND_MEMORY_DB") {
        std::path::PathBuf::from(p)
    } else if let Ok(home) = std::env::var("HOME") {
        let dir = std::path::PathBuf::from(home).join(".forkmind");
        let _ = std::fs::create_dir_all(&dir);
        dir.join("ontology_v4.db")
    } else {
        std::path::PathBuf::from("/tmp/forkmind_v4_ontology.db")
    };
    println!("[ForkMind v4 Server] Opening Ontology SQLite memory at {:?}", mem_path);
    let memory = OntologyMemory::open(&mem_path).expect("open ontology sqlite memory");
    let mut photon = PhotonScheduler::new(65_536, 4096, 512);
    let mut req_counter: u32 = 0;

    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).expect("bind TCP listener");
    println!(
        "[ForkMind v4 Native Server] Listening on http://{} (DFlash-2={}, block_size={}, PEND={})",
        addr, engine.has_dflash, block_size, default_pend
    );

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut reader = BufReader::new(match stream.try_clone() {
            Ok(s) => s,
            Err(_) => continue,
        });

        let mut request_line = String::new();
        if reader.read_line(&mut request_line).is_err() || request_line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = request_line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let method = parts[0];
        let path = parts[1];

        let mut content_len: usize = 0;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line == "\r\n" || line == "\n" || line.is_empty() {
                break;
            }
            let lower = line.to_ascii_lowercase();
            if let Some(val) = lower.strip_prefix("content-length:") {
                content_len = val.trim().parse().unwrap_or(0);
            }
        }

        let mut body_buf = vec![0u8; content_len.min(4 * 1024 * 1024)];
        if content_len > 0 {
            let _ = reader.read_exact(&mut body_buf);
        }
        let body = String::from_utf8_lossy(&body_buf).into_owned();

        if method == "GET" && path == "/health" {
            let sleep_state = blood_ffi::sleep_step(0, 0, 1, 0);
            let json = format!(
                "{{\"status\":\"ok\",\"engine\":\"forkmind-v4-native\",\"runtime\":\"rust+blood+metal4\",\"dflash2\":{},\"block_size\":{},\"sleep_state\":{},\"photon_active_agents\":{}}}",
                engine.has_dflash, block_size, sleep_state, photon.slots.len()
            );
            write_http_json(&mut stream, "200 OK", &json);
            continue;
        }

        if method == "GET" && path == "/v1/models" {
            let json = "{\"object\":\"list\",\"data\":[{\"id\":\"forkmind-native/muse-glimmer-1.5-30b\",\"object\":\"model\",\"owned_by\":\"forkmind-v4-native\"}]}";
            write_http_json(&mut stream, "200 OK", json);
            continue;
        }

        if method == "POST" && path == "/v1/memory/fact" {
            let subj = extract_json_str_after(&body, "\"subject\"", 0).map(|x| x.0).unwrap_or_default();
            let pred = extract_json_str_after(&body, "\"predicate\"", 0).map(|x| x.0).unwrap_or_default();
            let obj  = extract_json_str_after(&body, "\"object\"", 0).map(|x| x.0).unwrap_or_default();
            let is_bg = extract_json_bool(&body, "\"background\"");
            match memory.add_fact(&subj, &pred, &obj, is_bg) {
                Ok(admitted) => {
                    let j = format!("{{\"admitted\":{},\"truth_guard\":\"blood-0.0.29\"}}", admitted);
                    write_http_json(&mut stream, "200 OK", &j);
                }
                Err(e) => {
                    let j = format!("{{\"error\":\"{}\"}}", json_escape(&e));
                    write_http_json(&mut stream, "500 Internal Server Error", &j);
                }
            }
            continue;
        }

        if method == "POST" && path == "/v1/memory/query" {
            let q = extract_json_str_after(&body, "\"query\"", 0).map(|x| x.0).unwrap_or_default();
            let facts = memory.query_active_facts(&q, 8);
            let fts = memory.query_fts(&q, 8);
            let facts_json: Vec<String> = facts.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
            let fts_json: Vec<String> = fts.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
            let j = format!("{{\"facts\":[{}],\"notes\":[{}]}}", facts_json.join(","), fts_json.join(","));
            write_http_json(&mut stream, "200 OK", &j);
            continue;
        }

        if method == "POST" && path == "/v1/chat/completions" {
            req_counter += 1;
            let (mut sys_msg, user_msg) = extract_chat_messages(&body);
            // Retrieve active bi-temporal Ontology SQLite facts (fallback to FTS5 notes)
            let mut recalled = memory.query_active_facts(&user_msg, 4);
            if recalled.is_empty() {
                // Also try matching individual keywords against active relations
                for kw in user_msg.split(|c: char| !c.is_alphanumeric() && c <= '\u{007F}').filter(|s| s.len() >= 3).take(4) {
                    recalled.extend(memory.query_active_facts(kw, 2));
                }
            }
            if recalled.is_empty() {
                recalled = memory.query_fts(&user_msg, 4);
            }
            if !recalled.is_empty() {
                let mem_block = format!("Relevant verified memory:\n- {}", recalled.join("\n- "));
                sys_msg = Some(match sys_msg {
                    Some(s) => format!("{}\n\n{}", s, mem_block),
                    None => mem_block,
                });
            }
            let max_tokens = extract_json_usize(&body, "\"max_tokens\"", 256).min(1024);
            let is_stream = extract_json_bool(&body, "\"stream\"");
            let use_pend = if body.contains("\"pend\"") {
                extract_json_bool(&body, "\"pend\"")
            } else {
                default_pend
            };

            // Blood Cognitive Hooks: wake SleepController & plan PHOTON KV slot
            let _ = blood_ffi::sleep_step(5, 0, 1, 1);
            let _ = blood_ffi::truth_guard(1, 3, 0, 1);
            let use_reasoning = extract_json_bool(&body, "\"reasoning\"");
            let prompt_ids = tokenizer.encode_chat(sys_msg.as_deref(), &user_msg, use_reasoning);
            let _plan = photon.admit_agent(req_counter, (prompt_ids.len() + max_tokens) as u32);

            let created = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let cid = format!("chatcmpl-fm4-{}", req_counter);

            if is_stream {
                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.flush();

                let stats = engine.generate(&prompt_ids, max_tokens, block_size, use_pend, |toks| {
                    let clean: Vec<i32> = toks.iter().copied().filter(|&t| t < 200000).collect();
                    if clean.is_empty() {
                        return;
                    }
                    let piece = tokenizer.decode_ids(&clean);
                    let chunk = format!(
                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"forkmind-native/muse-glimmer-1.5-30b\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                        cid, created, json_escape(&piece)
                    );
                    let _ = stream.write_all(chunk.as_bytes());
                    let _ = stream.flush();
                });

                let done = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"forkmind-native/muse-glimmer-1.5-30b\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                    cid, created, stats.prompt_tokens, stats.tokens.len(), stats.prompt_tokens + stats.tokens.len()
                );
                let _ = stream.write_all(done.as_bytes());
                let _ = stream.flush();
            } else {
                let stats = engine.generate(&prompt_ids, max_tokens, block_size, use_pend, |_| {});
                let clean: Vec<i32> = stats.tokens.iter().copied().filter(|&t| t < 200000).collect();
                let text = tokenizer.decode_ids(&clean);
                let gen_n = stats.tokens.len().saturating_sub(1);
                let dec_tps = gen_n as f64 / stats.decode_s.max(1e-6);
                let pf_tps = stats.prompt_tokens as f64 / stats.prefill_s.max(1e-6);
                let mat = if stats.verify_rounds > 0 {
                    (stats.total_accepted + stats.verify_rounds) as f64 / stats.verify_rounds as f64
                } else {
                    1.0
                };
                let resp_json = format!(
                    "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"forkmind-native/muse-glimmer-1.5-30b\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"forkmind_stats\":{{\"prefill_tps\":{:.1},\"decode_tps\":{:.1},\"mat\":{:.2},\"pend_rescued\":{}}}}}",
                    cid,
                    created,
                    json_escape(&text),
                    stats.prompt_tokens,
                    stats.tokens.len(),
                    stats.prompt_tokens + stats.tokens.len(),
                    pf_tps,
                    dec_tps,
                    mat,
                    stats.pend_rescued
                );
                write_http_json(&mut stream, "200 OK", &resp_json);
            }
            continue;
        }

        write_http_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}");
    }
}
