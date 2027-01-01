// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Zero-Dependency Rust OpenAI-Compatible HTTP/1.1 + SSE Server
// Powered by: Bare-Metal Metal 4 + DFlash-2 + Blood 0.0.29 (PEND / PHOTON / Sleep / TruthGuard)
//
// Threads: the thread that calls `serve` owns the engine and generates one request at a time.
// Every connection gets its own thread for parsing, tokenizing, decoding and socket I/O, so
// /health and /v1/models answer during a generation and a slow client never stalls the GPU.
use crate::blood_ffi;
use crate::glimmer::{context_from_env, GenerateStats, GlimmerEngine, EOS_IDS};
use crate::memory::OntologyMemory;
use crate::photon::PhotonScheduler;
use crate::tokenizer::{parse_json_string, BpeTokenizer};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DEFAULT_MAX_TOKENS: usize = 256;
/// Chat requests admitted at once: 1 generating + 8 waiting in order. Further ones get a 503.
const MAX_IN_FLIGHT: usize = 9;
const SOCKET_TIMEOUT: Duration = Duration::from_secs(60);
/// How often a connection checks for a hang-up while it has nothing to write.
const HANGUP_POLL: Duration = Duration::from_millis(200);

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
    let mut pos = idx + body[idx..].find('"')?;
    let value = parse_json_string(body.as_bytes(), &mut pos)?;
    Some((value, pos))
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

/// True only when `key` is present with the literal value `false`.
fn is_json_false(body: &str, key: &str) -> bool {
    body.match_indices(key).any(|(idx, _)| {
        body[idx + key.len()..]
            .trim_start()
            .strip_prefix(':')
            .is_some_and(|v| v.trim_start().starts_with("false"))
    })
}

/// `None` when `key` is missing or not a plain number. Numbers too big for usize saturate.
fn extract_json_usize(body: &str, key: &str) -> Option<usize> {
    let idx = body.find(key)?;
    let value = body[idx + key.len()..].trim_start().strip_prefix(':')?.trim_start();
    let digits = &value[..value.find(|c: char| !c.is_ascii_digit()).unwrap_or(value.len())];
    if digits.is_empty() {
        return None;
    }
    Some(digits.parse().unwrap_or(usize::MAX))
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

/// The output budget for a request, or why it cannot be honoured.
fn resolve_max_tokens(asked: Option<usize>, prompt: usize, limit: usize) -> Result<usize, String> {
    let room = limit.saturating_sub(prompt);
    if room == 0 {
        return Err(format!(
            "the prompt is {} tokens, but this server holds {} tokens in total (prompt + output)",
            prompt, limit
        ));
    }
    match asked {
        Some(0) => Err("max_tokens must be at least 1".to_string()),
        Some(n) if n > room => Err(format!(
            "max_tokens={} does not fit: this server holds {} tokens in total and the prompt is {}, so max_tokens can be at most {}",
            n, limit, prompt, room
        )),
        Some(n) => Ok(n),
        None => Ok(DEFAULT_MAX_TOKENS.min(room)),
    }
}

/// `None` means the engine gave up before reaching either an end token or the budget.
fn finish_reason(tokens: &[i32], max_tokens: usize) -> Option<&'static str> {
    if tokens.last().is_some_and(|t| EOS_IDS.contains(t)) {
        Some("stop")
    } else if tokens.len() >= max_tokens {
        Some("length")
    } else {
        None
    }
}

/// Joins token bytes into text, holding back a character until all of its bytes have arrived.
#[derive(Default)]
struct Utf8Assembler {
    pending: Vec<u8>,
}

impl Utf8Assembler {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut done = 0usize;
        while done < self.pending.len() {
            let rest = &self.pending[done..];
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    out.push_str(s);
                    done = self.pending.len();
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&rest[..good]).unwrap_or_default());
                    done += good;
                    match e.error_len() {
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            done += bad;
                        }
                        None => break, // an unfinished character: wait for the rest
                    }
                }
            }
        }
        self.pending.drain(..done);
        out
    }
}

fn visible_bytes(tokenizer: &BpeTokenizer, tokens: &[i32]) -> Vec<u8> {
    let clean: Vec<i32> = tokens.iter().copied().filter(|&t| t < 200000).collect();
    tokenizer.decode_bytes(&clean)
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

fn error_json(kind: &str, message: &str) -> String {
    format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\"}}}}", json_escape(message), kind)
}

/// What the server needs from a model. Tests drive it with a scripted one.
pub trait Engine {
    fn has_dflash(&self) -> bool;
    /// Most tokens (prompt + output) one request may occupy.
    fn context_limit(&self) -> usize;
    fn generate<F: FnMut(&[i32])>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        block_size: u32,
        use_pend: bool,
        stop: &AtomicBool,
        on_tokens: F,
    ) -> GenerateStats;
}

impl Engine for GlimmerEngine {
    fn has_dflash(&self) -> bool {
        self.has_dflash
    }
    fn context_limit(&self) -> usize {
        self.context as usize
    }
    fn generate<F: FnMut(&[i32])>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        block_size: u32,
        use_pend: bool,
        stop: &AtomicBool,
        on_tokens: F,
    ) -> GenerateStats {
        GlimmerEngine::generate(self, prompt_ids, max_new_tokens, block_size, use_pend, stop, on_tokens)
    }
}

enum Event {
    Tokens(Vec<i32>),
    Done(GenerateStats),
}

struct Job {
    req_id: u32,
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    use_pend: bool,
    is_stream: bool,
    gone: Arc<AtomicBool>,
    events: Sender<Event>,
}

struct Shared {
    tokenizer: BpeTokenizer,
    memory: Mutex<OntologyMemory>,
    has_dflash: bool,
    context_limit: usize,
    block_size: u32,
    default_pend: bool,
    active_agents: AtomicUsize,
    in_flight: AtomicUsize,
    req_counter: AtomicU32,
    jobs: Sender<Job>,
}

impl Shared {
    fn memory(&self) -> std::sync::MutexGuard<'_, OntologyMemory> {
        self.memory.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A place in the queue, given back on drop.
struct Slot<'a>(&'a AtomicUsize);

impl<'a> Slot<'a> {
    fn take(count: &'a AtomicUsize) -> Option<Self> {
        count
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| (n < MAX_IN_FLIGHT).then_some(n + 1))
            .ok()
            .map(|_| Slot(count))
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Tells the engine to stop as soon as the connection thread leaves, whatever the reason.
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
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
    let context = context_from_env();
    let tok_path = model_dir.join("tokenizer.json");
    println!("[ForkMind v4 Server] Loading Rust BPE tokenizer from {:?}...", tok_path);
    let tokenizer = BpeTokenizer::load(&tok_path).expect("load tokenizer.json");
    let engine = GlimmerEngine::load(metallib_path, model_dir, draft_dir, context);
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
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).expect("bind TCP listener");
    println!(
        "[ForkMind v4 Native Server] Listening on http://{} (DFlash-2={}, block_size={}, PEND={}, context={})",
        addr, engine.has_dflash, block_size, default_pend, context
    );

    serve(listener, engine, tokenizer, memory, block_size, default_pend);
}

/// Accepts connections on a side thread and generates on the calling one. Never returns.
fn serve<E: Engine>(
    listener: TcpListener,
    mut engine: E,
    tokenizer: BpeTokenizer,
    memory: OntologyMemory,
    block_size: u32,
    default_pend: bool,
) {
    let (jobs, inbox) = mpsc::channel::<Job>();
    let shared = Arc::new(Shared {
        tokenizer,
        memory: Mutex::new(memory),
        has_dflash: engine.has_dflash(),
        context_limit: engine.context_limit(),
        block_size,
        default_pend,
        active_agents: AtomicUsize::new(0),
        in_flight: AtomicUsize::new(0),
        req_counter: AtomicU32::new(0),
        jobs,
    });
    let for_accept = Arc::clone(&shared);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let shared = Arc::clone(&for_accept);
            // If the OS refuses a thread, the connection is dropped and the server lives on.
            let _ = std::thread::Builder::new().spawn(move || handle_connection(stream, &shared));
        }
    });
    run_jobs(&mut engine, &inbox, &shared);
}

fn run_jobs<E: Engine>(engine: &mut E, inbox: &Receiver<Job>, shared: &Shared) {
    let mut photon = PhotonScheduler::new(65_536, 4096, 512);
    for job in inbox {
        if job.gone.load(Ordering::Relaxed) {
            continue;
        }
        // Blood Cognitive Hooks: wake SleepController & plan PHOTON KV slot
        let _ = blood_ffi::sleep_step(5, 0, 1, 1);
        let _ = blood_ffi::truth_guard(1, 3, 0, 1);
        let _plan = photon.admit_agent(job.req_id, (job.prompt_ids.len() + job.max_tokens) as u32);
        shared.active_agents.store(photon.slots.len(), Ordering::Relaxed);

        // Inside the decode loop a round costs one channel send (streaming only) and one atomic load.
        let stats = engine.generate(
            &job.prompt_ids,
            job.max_tokens,
            shared.block_size,
            job.use_pend,
            &job.gone,
            |toks| {
                if job.is_stream {
                    let _ = job.events.send(Event::Tokens(toks.to_vec()));
                }
            },
        );
        let _ = job.events.send(Event::Done(stats));
    }
}

fn handle_connection(mut stream: TcpStream, shared: &Shared) {
    let _ = stream.set_read_timeout(Some(SOCKET_TIMEOUT));
    let _ = stream.set_write_timeout(Some(SOCKET_TIMEOUT));
    let Some((method, path, body)) = read_request(&stream) else {
        return;
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => {
            let _blood = blood_ffi::ThreadGuard::enter();
            let sleep_state = blood_ffi::sleep_step(0, 0, 1, 0);
            let json = format!(
                "{{\"status\":\"ok\",\"engine\":\"forkmind-v4-native\",\"runtime\":\"rust+blood+metal4\",\"dflash2\":{},\"block_size\":{},\"sleep_state\":{},\"photon_active_agents\":{}}}",
                shared.has_dflash, shared.block_size, sleep_state, shared.active_agents.load(Ordering::Relaxed)
            );
            write_http_json(&mut stream, "200 OK", &json);
        }
        ("GET", "/v1/models") => {
            let json = "{\"object\":\"list\",\"data\":[{\"id\":\"forkmind-native/muse-glimmer-1.5-30b\",\"object\":\"model\",\"owned_by\":\"forkmind-v4-native\"}]}";
            write_http_json(&mut stream, "200 OK", json);
        }
        ("POST", "/v1/memory/fact") => {
            let _blood = blood_ffi::ThreadGuard::enter();
            let subj = extract_json_str_after(&body, "\"subject\"", 0).map(|x| x.0).unwrap_or_default();
            let pred = extract_json_str_after(&body, "\"predicate\"", 0).map(|x| x.0).unwrap_or_default();
            let obj  = extract_json_str_after(&body, "\"object\"", 0).map(|x| x.0).unwrap_or_default();
            let is_bg = extract_json_bool(&body, "\"background\"");
            let added = shared.memory().add_fact(&subj, &pred, &obj, is_bg);
            match added {
                Ok(admitted) => {
                    let j = format!("{{\"admitted\":{},\"truth_guard\":\"blood-0.0.29\"}}", admitted);
                    write_http_json(&mut stream, "200 OK", &j);
                }
                Err(e) => {
                    let j = format!("{{\"error\":\"{}\"}}", json_escape(&e));
                    write_http_json(&mut stream, "500 Internal Server Error", &j);
                }
            }
        }
        ("POST", "/v1/memory/query") => {
            let q = extract_json_str_after(&body, "\"query\"", 0).map(|x| x.0).unwrap_or_default();
            let (facts, fts) = {
                let memory = shared.memory();
                (memory.query_active_facts(&q, 8), memory.query_fts(&q, 8))
            };
            let facts_json: Vec<String> = facts.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
            let fts_json: Vec<String> = fts.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
            let j = format!("{{\"facts\":[{}],\"notes\":[{}]}}", facts_json.join(","), fts_json.join(","));
            write_http_json(&mut stream, "200 OK", &j);
        }
        ("POST", "/v1/chat/completions") => handle_chat(stream, &body, shared),
        _ => write_http_json(&mut stream, "404 Not Found", "{\"error\":\"not found\"}"),
    }
}

fn read_request(stream: &TcpStream) -> Option<(String, String, String)> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    reader.read_line(&mut request_line).ok()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();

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
    Some((method, path, String::from_utf8_lossy(&body_buf).into_owned()))
}

/// The client closed its side. A client that only half-closes counts as gone too.
fn client_gone(stream: &TcpStream) -> bool {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1)));
    match stream.peek(&mut [0u8; 1]) {
        Ok(n) => n == 0,
        Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted),
    }
}

/// Active bi-temporal Ontology SQLite facts for a prompt (fallback to FTS5 notes)
fn recall(memory: &OntologyMemory, user_msg: &str) -> Vec<String> {
    let mut recalled = memory.query_active_facts(user_msg, 4);
    if recalled.is_empty() {
        // Also try matching individual keywords against active relations
        for kw in user_msg.split(|c: char| !c.is_alphanumeric() && c <= '\u{007F}').filter(|s| s.len() >= 3).take(4) {
            recalled.extend(memory.query_active_facts(kw, 2));
        }
    }
    if recalled.is_empty() {
        recalled = memory.query_fts(user_msg, 4);
    }
    recalled
}

fn handle_chat(mut stream: TcpStream, body: &str, shared: &Shared) {
    let Some(_slot) = Slot::take(&shared.in_flight) else {
        let j = error_json("server_busy", "too many chat requests are already waiting; try again later");
        write_http_json(&mut stream, "503 Service Unavailable", &j);
        return;
    };
    let req_id = shared.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let (mut sys_msg, user_msg) = extract_chat_messages(body);
    if !is_json_false(body, "\"forkmind_memory\"") {
        let recalled = recall(&shared.memory(), &user_msg);
        if !recalled.is_empty() {
            let mem_block = format!("Relevant verified memory:\n- {}", recalled.join("\n- "));
            sys_msg = Some(match sys_msg {
                Some(s) => format!("{}\n\n{}", s, mem_block),
                None => mem_block,
            });
        }
    }
    let is_stream = extract_json_bool(body, "\"stream\"");
    let use_pend = if body.contains("\"pend\"") {
        extract_json_bool(body, "\"pend\"")
    } else {
        shared.default_pend
    };
    let use_reasoning = extract_json_bool(body, "\"reasoning\"");
    let prompt_ids = shared.tokenizer.encode_chat(sys_msg.as_deref(), &user_msg, use_reasoning);
    let asked = extract_json_usize(body, "\"max_tokens\"");
    let max_tokens = match resolve_max_tokens(asked, prompt_ids.len(), shared.context_limit) {
        Ok(n) => n,
        Err(why) => {
            write_http_json(&mut stream, "400 Bad Request", &error_json("invalid_request_error", &why));
            return;
        }
    };

    let gone = Arc::new(AtomicBool::new(false));
    let _stop = StopOnDrop(Arc::clone(&gone));
    let (events, inbox) = mpsc::channel();
    let job = Job { req_id, prompt_ids, max_tokens, use_pend, is_stream, gone, events };
    let _ = shared.jobs.send(job);

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let cid = format!("chatcmpl-fm4-{}", req_id);
    if is_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
    }

    let mut text = Utf8Assembler::default();
    let stats = loop {
        match inbox.recv_timeout(HANGUP_POLL) {
            Ok(Event::Done(stats)) => break Some(stats),
            Ok(Event::Tokens(toks)) => {
                let piece = text.push(&visible_bytes(&shared.tokenizer, &toks));
                if piece.is_empty() {
                    continue;
                }
                let chunk = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"forkmind-native/muse-glimmer-1.5-30b\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    cid, created, json_escape(&piece)
                );
                if stream.write_all(chunk.as_bytes()).is_err() {
                    return;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if client_gone(&stream) {
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => break None,
        }
    };

    let finished = stats.and_then(|s| finish_reason(&s.tokens, max_tokens).map(|why| (s, why)));
    let Some((stats, why)) = finished else {
        let j = error_json("engine_error", "generation stopped before the answer was complete");
        if is_stream {
            let _ = stream.write_all(format!("data: {}\n\n", j).as_bytes());
        } else {
            write_http_json(&mut stream, "500 Internal Server Error", &j);
        }
        return;
    };
    let usage = format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
        stats.prompt_tokens,
        stats.tokens.len(),
        stats.prompt_tokens + stats.tokens.len()
    );
    if is_stream {
        let done = format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"forkmind-native/muse-glimmer-1.5-30b\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}\n\ndata: [DONE]\n\n",
            cid, created, why, usage
        );
        let _ = stream.write_all(done.as_bytes());
        return;
    }
    let content = text.push(&visible_bytes(&shared.tokenizer, &stats.tokens));
    let gen_n = stats.tokens.len().saturating_sub(1);
    let dec_tps = gen_n as f64 / stats.decode_s.max(1e-6);
    let pf_tps = stats.prompt_tokens as f64 / stats.prefill_s.max(1e-6);
    let mat = if stats.verify_rounds > 0 {
        (stats.total_accepted + stats.verify_rounds) as f64 / stats.verify_rounds as f64
    } else {
        1.0
    };
    let resp_json = format!(
        "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"forkmind-native/muse-glimmer-1.5-30b\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{},\"forkmind_stats\":{{\"prefill_tps\":{:.1},\"decode_tps\":{:.1},\"mat\":{:.2},\"pend_rescued\":{}}}}}",
        cid, created, json_escape(&content), why, usage, pf_tps, dec_tps, mat, stats.pend_rescued
    );
    write_http_json(&mut stream, "200 OK", &resp_json);
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;
