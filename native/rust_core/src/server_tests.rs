// SPDX-License-Identifier: Apache-2.0
// Server tests over real sockets with a scripted engine: no model, no GPU.
use super::*;
use std::time::Instant;

const EOT: i32 = 200008;

#[derive(Clone, Debug)]
struct Call {
    prompt: Vec<u8>,
    prompt_tokens: usize,
    max_new: usize,
    pend: bool,
}

#[derive(Clone, Default)]
struct Log {
    calls: Arc<Mutex<Vec<Call>>>,
    /// Steps generated so far, over all calls.
    steps: Arc<AtomicUsize>,
    /// Calls that ended because of the stop flag.
    stopped: Arc<AtomicUsize>,
    /// While set, a call freezes after its first step, like a very long answer.
    hold: Arc<AtomicBool>,
}

impl Log {
    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }
}

/// Plays back `script`, one entry per decode step, obeying the budget and the stop flag.
struct FakeEngine {
    script: Vec<Vec<i32>>,
    limit: usize,
    log: Log,
}

impl Engine for FakeEngine {
    fn has_dflash(&self) -> bool {
        true
    }
    fn context_limit(&self) -> usize {
        self.limit
    }
    fn generate<F: FnMut(&[i32])>(
        &mut self,
        prompt_ids: &[u32],
        max_new: usize,
        _block_size: u32,
        pend: bool,
        stop: &AtomicBool,
        mut on_tokens: F,
    ) -> GenerateStats {
        self.log.calls.lock().unwrap().push(Call {
            prompt: prompt_ids.iter().filter(|&&t| t < 256).map(|&t| t as u8).collect(),
            prompt_tokens: prompt_ids.len(),
            max_new,
            pend,
        });
        let mut tokens: Vec<i32> = Vec::new();
        for step in &self.script {
            if tokens.len() >= max_new {
                break;
            }
            while !tokens.is_empty() && self.log.hold.load(Ordering::SeqCst) && !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            if stop.load(Ordering::Relaxed) {
                self.log.stopped.fetch_add(1, Ordering::SeqCst);
                break;
            }
            let take = step.len().min(max_new - tokens.len());
            tokens.extend(&step[..take]);
            on_tokens(&step[..take]);
            self.log.steps.fetch_add(1, Ordering::SeqCst);
        }
        GenerateStats {
            tokens,
            prompt_tokens: prompt_ids.len(),
            prefill_s: 0.5,
            decode_s: 0.5,
            target_gpu_ms: 0.0,
            draft_gpu_ms: 0.0,
            verify_rounds: 2,
            total_accepted: 3,
            pend_rescued: 1,
        }
    }
}

/// One step per byte, so every multi-byte character is cut, then an end token.
fn answer(text: &str) -> Vec<Vec<i32>> {
    let mut script: Vec<Vec<i32>> = text.bytes().map(|b| vec![b as i32]).collect();
    script.push(vec![EOT]);
    script
}

fn start_with(script: Vec<Vec<i32>>, limit: usize, facts: &[(&str, &str, &str)]) -> (u16, Log) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log = Log::default();
    let engine = FakeEngine { script, limit, log: log.clone() };
    let memory = OntologyMemory::open(Path::new(":memory:")).unwrap();
    {
        let _blood = blood_ffi::ThreadGuard::enter();
        for (s, p, o) in facts {
            assert!(memory.add_fact(s, p, o, false).unwrap());
        }
    }
    std::thread::spawn(move || {
        let _blood = blood_ffi::ThreadGuard::enter();
        serve(listener, engine, BpeTokenizer::byte_level_for_tests(), memory, 16, true);
    });
    (port, log)
}

fn start(script: Vec<Vec<i32>>) -> (u16, Log) {
    start_with(script, 2048, &[])
}

/// A server whose first answer stays unfinished until `hold` is cleared.
fn start_held(script: Vec<Vec<i32>>) -> (u16, Log) {
    let (port, log) = start(script);
    log.hold.store(true, Ordering::SeqCst);
    (port, log)
}

fn send(port: u16, method: &str, path: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let req = format!("{} {} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}", method, path, body.len(), body);
    s.write_all(req.as_bytes()).unwrap();
    s
}

fn read_all(mut s: TcpStream) -> String {
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).unwrap();
    String::from_utf8(buf).expect("the server must send valid UTF-8")
}

fn call(port: u16, method: &str, path: &str, body: &str) -> String {
    read_all(send(port, method, path, body))
}

fn chat(port: u16, body: &str) -> String {
    call(port, "POST", "/v1/chat/completions", body)
}

fn ask(extra: &str) -> String {
    format!("{{{}\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}", extra)
}

fn streamed_text(resp: &str) -> String {
    let mut out = String::new();
    let mut pos = 0;
    while let Some((piece, next)) = extract_json_str_after(resp, "\"delta\":{\"content\"", pos) {
        out.push_str(&piece);
        pos = next;
    }
    out
}

fn wait_until(what: &str, cond: impl Fn() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < Duration::from_secs(5), "timed out waiting until {}", what);
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The only parts of a reply that change from run to run.
fn without_created(resp: &str) -> String {
    let mut out = String::new();
    let mut rest = resp;
    while let Some(i) = rest.find("\"created\":") {
        let (before, after) = rest.split_at(i + "\"created\":".len());
        out.push_str(before);
        out.push('T');
        rest = after.trim_start_matches(|c: char| c.is_ascii_digit());
    }
    out + rest
}

// ---- 1. Text: JSON escapes in, whole characters out ------------------------------------------

#[test]
fn json_strings_read_every_escape() {
    let read = |json: &str| extract_json_str_after(json, "\"k\"", 0).map(|x| x.0);
    assert_eq!(read(r#"{"k":"\u4f1a\u8B70 1\u6708"}"#).unwrap(), "会議 1月");
    assert_eq!(read(r#"{"k":"a\ud83c\udf38b"}"#).unwrap(), "a🌸b");
    assert_eq!(read(r#"{"k": "\"\\\/\b\f\n\r\t"}"#).unwrap(), "\"\\/\u{8}\u{c}\n\r\t");
    assert_eq!(read(r#"{"k":"生の字🌸"}"#).unwrap(), "生の字🌸");
    // Broken input never panics and never swallows its neighbours.
    assert_eq!(read(r#"{"k":"\ud83cx"}"#).unwrap(), "\u{FFFD}x");
    assert_eq!(read(r#"{"k":"\ud83c\u0041"}"#).unwrap(), "\u{FFFD}A");
    assert_eq!(read(r#"{"k":"\udf38x"}"#).unwrap(), "\u{FFFD}x");
    assert_eq!(read(r#"{"k":"\uZZ11"}"#).unwrap(), "uZZ11");
    assert_eq!(read(r#"{"k":"\u12"#), None);
}

#[test]
fn escaped_and_raw_prompts_reach_the_engine_identically() {
    let (port, log) = start(answer("ok"));
    chat(port, r#"{"messages":[{"role":"user","content":"\u4f1a\u8b70\ud83c\udf38"}]}"#);
    chat(port, r#"{"messages":[{"role":"user","content":"会議🌸"}]}"#);
    let calls = log.calls();
    assert_eq!(calls[0].prompt, "会議🌸".as_bytes());
    assert_eq!(calls[0].prompt, calls[1].prompt);
}

#[test]
fn a_nul_in_the_prompt_does_not_kill_the_server() {
    let (port, _) = start(answer("ok"));
    assert!(chat(port, r#"{"messages":[{"role":"user","content":"a\u0000b"}]}"#).contains("\"content\":\"ok\""));
    assert!(call(port, "POST", "/v1/memory/query", r#"{"query":"a\u0000b"}"#).starts_with("HTTP/1.1 200 OK"));
}

#[test]
fn assembler_matches_a_whole_decode_wherever_the_bytes_are_cut() {
    let mut bytes = "桁区切りが🌸揃う é".as_bytes().to_vec();
    bytes.extend([0xFF, b'x', 0xE3, 0x81, b'y']); // invalid, then a character cut short by 'y'
    let whole = String::from_utf8_lossy(&bytes).into_owned();
    for a in 0..=bytes.len() {
        for b in a..=bytes.len() {
            let mut asm = Utf8Assembler::default();
            let got = asm.push(&bytes[..a]) + &asm.push(&bytes[a..b]) + &asm.push(&bytes[b..]);
            assert_eq!(got, whole, "cut at {} and {}", a, b);
        }
    }
}

#[test]
fn streaming_never_sends_part_of_a_character() {
    let text = "桁区切りが揃っていない🌸";
    let (port, _) = start(answer(text));
    let streamed = chat(port, &ask("\"stream\":true,"));
    assert!(!streamed.contains('\u{FFFD}'));
    assert_eq!(streamed_text(&streamed), text);
    assert_eq!(streamed.matches("\"delta\":{\"content\"").count(), text.chars().count());
    assert!(chat(port, &ask("")).contains(&format!("\"content\":\"{}\"", text)));
}

// ---- 2. Budget and finish_reason -------------------------------------------------------------

#[test]
fn finish_reason_tells_an_end_from_a_cut() {
    assert_eq!(finish_reason(&[1, 2, EOT], 10), Some("stop"));
    assert_eq!(finish_reason(&[1, 2, EOT], 3), Some("stop")); // ended exactly on the budget
    assert_eq!(finish_reason(&[1, 2, 3], 3), Some("length"));
    assert_eq!(finish_reason(&[1, 2], 3), None);
    assert_eq!(finish_reason(&[], 3), None);
}

#[test]
fn budget_is_honoured_or_refused() {
    assert_eq!(resolve_max_tokens(Some(1500), 100, 2048), Ok(1500));
    assert_eq!(resolve_max_tokens(Some(1948), 100, 2048), Ok(1948));
    assert!(resolve_max_tokens(Some(1949), 100, 2048).unwrap_err().contains("at most 1948"));
    assert!(resolve_max_tokens(Some(0), 100, 2048).is_err());
    assert_eq!(resolve_max_tokens(None, 100, 2048), Ok(256));
    assert_eq!(resolve_max_tokens(None, 2000, 2048), Ok(48));
    assert!(resolve_max_tokens(None, 2048, 2048).is_err());
    assert_eq!(extract_json_usize("{\"max_tokens\": 99999999999999999999999}", "\"max_tokens\""), Some(usize::MAX));
    assert_eq!(extract_json_usize("{\"max_tokens\":null}", "\"max_tokens\""), None);
}

#[test]
fn a_cut_answer_says_length_in_both_modes() {
    let (port, _) = start(answer("abcdef"));
    for stream in ["", "\"stream\":true,"] {
        let cut = chat(port, &ask(&format!("{}\"max_tokens\":3,", stream)));
        assert!(cut.contains("\"finish_reason\":\"length\""), "{}", cut);
        assert!(cut.contains("\"completion_tokens\":3,"));
        let whole = chat(port, &ask(&format!("{}\"max_tokens\":7,", stream)));
        assert!(whole.contains("\"finish_reason\":\"stop\""), "{}", whole);
    }
}

#[test]
fn a_cut_inside_a_character_drops_the_unfinished_part() {
    let (port, _) = start(answer("桜が"));
    let cut = chat(port, &ask("\"max_tokens\":4,"));
    assert!(cut.contains("\"content\":\"桜\"}") && cut.contains("\"finish_reason\":\"length\""), "{}", cut);
    assert_eq!(streamed_text(&chat(port, &ask("\"stream\":true,\"max_tokens\":4,"))), "桜");
}

#[test]
fn large_budgets_pass_through_and_impossible_ones_get_a_400() {
    let (port, log) = start(answer("ok"));
    chat(port, &ask("\"max_tokens\":1500,"));
    assert_eq!(log.calls()[0].max_new, 1500);
    for stream in ["", "\"stream\":true,"] {
        let refused = chat(port, &ask(&format!("{}\"max_tokens\":8000,", stream)));
        assert!(refused.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{}", refused);
        assert!(refused.contains("max_tokens=8000 does not fit") && refused.contains("at most 2036"), "{}", refused);
    }
    assert_eq!(log.calls().len(), 1);
}

#[test]
fn the_default_frame_holds_24576_tokens() {
    let (port, log) = start_with(answer("ok"), crate::glimmer::DEFAULT_CONTEXT as usize, &[]);
    let long = |chars: usize, extra: &str| {
        format!("{{{}\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}", extra, "x".repeat(chars))
    };
    // The chat template adds 10 tokens and every byte is one token here.
    assert!(chat(port, &long(20_000, "\"max_tokens\":4566,")).contains("\"content\":\"ok\""));
    let refused = chat(port, &long(20_000, "\"max_tokens\":4567,"));
    assert!(refused.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{}", refused);
    assert!(refused.contains("holds 24576 tokens in total and the prompt is 20010, so max_tokens can be at most 4566"), "{}", refused);

    chat(port, &long(6_000, "")); // plenty of room: the usual default
    chat(port, &long(24_565, "")); // one token left
    let full = chat(port, &long(24_566, ""));
    assert!(full.starts_with("HTTP/1.1 400 ") && full.contains("the prompt is 24576 tokens"), "{}", full);

    let calls = log.calls();
    assert_eq!(
        calls.iter().map(|c| (c.prompt_tokens, c.max_new)).collect::<Vec<_>>(),
        [(20_010, 4566), (6_010, 256), (24_575, 1)]
    );
}

#[test]
fn an_engine_that_gives_up_is_reported_as_an_error() {
    let (port, _) = start(vec![vec![b'a' as i32]]); // no end token, budget not reached
    assert!(chat(port, &ask("")).starts_with("HTTP/1.1 500 "));
    let streamed = chat(port, &ask("\"stream\":true,"));
    assert!(streamed.contains("data: {\"error\":") && !streamed.contains("\"stop\"") && !streamed.contains("[DONE]"));
}

// ---- 3. Concurrency and hang-ups -------------------------------------------------------------

#[test]
fn health_and_models_answer_while_generating() {
    for stream in ["", "\"stream\":true,"] {
        let (port, log) = start_held(answer("abcd"));
        let busy = send(port, "POST", "/v1/chat/completions", &ask(stream));
        wait_until("generation has started", || log.steps.load(Ordering::SeqCst) > 0);
        for path in ["/health", "/v1/models"] {
            let t = Instant::now();
            assert!(call(port, "GET", path, "").starts_with("HTTP/1.1 200 OK"));
            assert!(t.elapsed() < Duration::from_secs(1), "{} took {:?}", path, t.elapsed());
        }
        assert_eq!(log.steps.load(Ordering::SeqCst), 1, "the generation must still be running");
        log.hold.store(false, Ordering::SeqCst);
        assert!(read_all(busy).contains("\"finish_reason\":\"stop\""));
    }
}

#[test]
fn a_silent_connection_does_not_block_the_others() {
    let (port, _) = start(answer("ok"));
    let _silent = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let t = Instant::now();
    assert!(chat(port, &ask("")).contains("\"content\":\"ok\""));
    assert!(t.elapsed() < Duration::from_secs(1));
}

#[test]
fn chats_wait_their_turn_and_only_an_overfull_queue_gets_503() {
    let (port, log) = start_held(answer("abcd"));
    let mut waiting = Vec::new();
    for n in 1..=MAX_IN_FLIGHT {
        waiting.push(send(port, "POST", "/v1/chat/completions", &ask(&format!("\"max_tokens\":{},", 100 + n))));
        // One by one, so their order is known.
        std::thread::sleep(Duration::from_millis(20));
    }
    let refused = chat(port, &ask(""));
    assert!(refused.starts_with("HTTP/1.1 503 Service Unavailable\r\n"), "{}", refused);
    log.hold.store(false, Ordering::SeqCst);
    for w in waiting {
        assert!(read_all(w).contains("\"content\":\"abcd\""));
    }
    let order: Vec<usize> = log.calls().iter().map(|c| c.max_new).collect();
    assert_eq!(order, (1..=MAX_IN_FLIGHT).map(|n| 100 + n).collect::<Vec<_>>());
    assert!(chat(port, &ask("")).starts_with("HTTP/1.1 200 OK"), "places must be given back");
}

#[test]
fn hanging_up_stops_the_generation() {
    for stream in ["", "\"stream\":true,"] {
        let (port, log) = start_held(answer("abcd"));
        let client = send(port, "POST", "/v1/chat/completions", &ask(stream));
        wait_until("generation has started", || log.steps.load(Ordering::SeqCst) > 0);
        drop(client);
        wait_until("the engine has stopped", || log.stopped.load(Ordering::SeqCst) == 1);
        assert_eq!(log.steps.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn hanging_up_while_waiting_means_never_generating() {
    let (port, log) = start_held(answer("abcd"));
    let first = send(port, "POST", "/v1/chat/completions", &ask("\"max_tokens\":101,"));
    wait_until("the first call runs", || !log.calls().is_empty());
    drop(send(port, "POST", "/v1/chat/completions", &ask("\"max_tokens\":102,")));
    std::thread::sleep(HANGUP_POLL * 4); // time to notice
    log.hold.store(false, Ordering::SeqCst);
    read_all(first);
    chat(port, &ask("\"max_tokens\":103,"));
    assert_eq!(log.calls().iter().map(|c| c.max_new).collect::<Vec<_>>(), [101, 103]);
}

// ---- 4. Memory switch ------------------------------------------------------------------------

#[test]
fn memory_is_added_unless_switched_off() {
    let (port, log) = start_with(answer("ok"), 2048, &[("hi", "means", "hello")]);
    let with = "Relevant verified memory:\n- [hi] --(means)--> [hello]hi";
    for (extra, prompt) in [
        ("", with),
        ("\"forkmind_memory\":true,", with),
        ("\"forkmind_memory\":null,", with),
        ("\"forkmind_memory\":false,", "hi"),
        ("\"forkmind_memory\" : false ,", "hi"),
    ] {
        chat(port, &ask(extra));
        assert_eq!(String::from_utf8(log.calls().pop().unwrap().prompt).unwrap(), prompt, "{:?}", extra);
    }
}

// ---- 5. Replies existing clients rely on -----------------------------------------------------
// Expected bytes were copied from the single-threaded server; only ids, counts and speeds are the fake engine's.

const JSON_HEAD: &str = "Content-Type: application/json; charset=utf-8\r\nContent-Length: ";

fn json_reply(status: &str, body: &str) -> String {
    format!("HTTP/1.1 {}\r\n{}{}\r\nConnection: close\r\n\r\n{}", status, JSON_HEAD, body.len(), body)
}

#[test]
fn fixed_replies_are_unchanged() {
    let (port, _) = start(answer("2"));
    let health = |agents: u32| json_reply("200 OK", &format!("{{\"status\":\"ok\",\"engine\":\"forkmind-v4-native\",\"runtime\":\"rust+blood+metal4\",\"dflash2\":true,\"block_size\":16,\"sleep_state\":0,\"photon_active_agents\":{}}}", agents));
    assert_eq!(call(port, "GET", "/health", ""), health(0));
    chat(port, &ask(""));
    assert_eq!(call(port, "GET", "/health", ""), health(1));
    assert_eq!(
        call(port, "GET", "/v1/models", ""),
        json_reply("200 OK", r#"{"object":"list","data":[{"id":"forkmind-native/muse-glimmer-1.5-30b","object":"model","owned_by":"forkmind-v4-native"}]}"#)
    );
    assert_eq!(call(port, "GET", "/nope", ""), json_reply("404 Not Found", r#"{"error":"not found"}"#));
    assert_eq!(call(port, "POST", "/v1/memory/query", r#"{"query":"zzz"}"#), json_reply("200 OK", r#"{"facts":[],"notes":[]}"#));
    assert_eq!(
        call(port, "POST", "/v1/memory/fact", r#"{"subject":"a","predicate":"b","object":"c"}"#),
        json_reply("200 OK", r#"{"admitted":true,"truth_guard":"blood-0.0.29"}"#)
    );
    assert_eq!(
        call(port, "POST", "/v1/memory/query", r#"{"query":"a"}"#),
        json_reply("200 OK", r#"{"facts":["[a] --(b)--> [c]"],"notes":["a b c"]}"#)
    );
}

#[test]
fn chat_replies_are_unchanged() {
    let (port, log) = start(answer("2"));
    let plain = chat(port, &ask(""));
    let body = plain.split_once("\r\n\r\n").unwrap().1;
    assert_eq!(plain, json_reply("200 OK", body));
    assert_eq!(
        without_created(body),
        r#"{"id":"chatcmpl-fm4-1","object":"chat.completion","created":T,"model":"forkmind-native/muse-glimmer-1.5-30b","choices":[{"index":0,"message":{"role":"assistant","content":"2"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":2,"total_tokens":14},"forkmind_stats":{"prefill_tps":24.0,"decode_tps":2.0,"mat":2.50,"pend_rescued":1}}"#
    );
    assert_eq!(
        without_created(&chat(port, &ask("\"stream\":true,"))),
        concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            r#"data: {"id":"chatcmpl-fm4-2","object":"chat.completion.chunk","created":T,"model":"forkmind-native/muse-glimmer-1.5-30b","choices":[{"index":0,"delta":{"content":"2"},"finish_reason":null}]}"#,
            "\n\n",
            r#"data: {"id":"chatcmpl-fm4-2","object":"chat.completion.chunk","created":T,"model":"forkmind-native/muse-glimmer-1.5-30b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":2,"total_tokens":14}}"#,
            "\n\ndata: [DONE]\n\n"
        )
    );
    chat(port, &ask("\"pend\":false,"));
    chat(port, &ask("\"pend\":true,"));
    chat(port, r#"{"prompt":"hi"}"#);
    let calls = log.calls();
    assert!(calls.iter().all(|c| c.max_new == 256 && c.prompt == b"hi" && c.prompt_tokens == 12));
    assert_eq!(calls.iter().map(|c| c.pend).collect::<Vec<_>>(), [true, true, false, true, true]);
}
