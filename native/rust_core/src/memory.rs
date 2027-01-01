// SPDX-License-Identifier: Apache-2.0
// ForkMind v4 Native — Zero-Dependency Rust Ontology SQLite Memory Layer
// Links system libsqlite3 directly: FTS5 + Bi-Temporal Entity-Relation Graph + Blood TruthGuard.
use crate::blood_ffi;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;

unsafe extern "C" {
    fn sqlite3_open(filename: *const c_char, pp_db: *mut *mut c_void) -> c_int;
    fn sqlite3_close(db: *mut c_void) -> c_int;
    fn sqlite3_exec(
        db: *mut c_void,
        sql: *const c_char,
        cb: *const c_void,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_prepare_v2(
        db: *mut c_void,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut c_void,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut c_void,
        idx: c_int,
        val: *const c_char,
        n_bytes: c_int,
        destructor: isize,
    ) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut c_void, idx: c_int, val: i64) -> c_int;
    fn sqlite3_step(stmt: *mut c_void) -> c_int;
    fn sqlite3_column_text(stmt: *mut c_void, col: c_int) -> *const c_char;
    fn sqlite3_finalize(stmt: *mut c_void) -> c_int;
}

const SQLITE_TRANSIENT: isize = -1;

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub struct OntologyMemory {
    db: *mut c_void,
}

unsafe impl Send for OntologyMemory {}

impl Drop for OntologyMemory {
    fn drop(&mut self) {
        if !self.db.is_null() {
            unsafe { sqlite3_close(self.db) };
            self.db = ptr::null_mut();
        }
    }
}

impl OntologyMemory {
    pub fn open(path: &Path) -> Result<Self, String> {
        let c_path = CString::new(path.to_str().ok_or("invalid db path")?).map_err(|e| e.to_string())?;
        let mut db: *mut c_void = ptr::null_mut();
        let rc = unsafe { sqlite3_open(c_path.as_ptr(), &mut db) };
        if rc != SQLITE_OK || db.is_null() {
            return Err(format!("sqlite3_open failed: rc={}", rc));
        }
        let mem = Self { db };
        mem.exec(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS entities (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 name TEXT UNIQUE NOT NULL,
                 class TEXT NOT NULL DEFAULT 'Concept',
                 created_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS relations (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 subject TEXT NOT NULL,
                 predicate TEXT NOT NULL,
                 object TEXT NOT NULL,
                 valid_from INTEGER NOT NULL,
                 valid_to INTEGER,
                 recorded_at INTEGER NOT NULL,
                 source TEXT NOT NULL DEFAULT 'user'
             );
             CREATE INDEX IF NOT EXISTS idx_rel_active ON relations(subject, predicate, valid_to);
             CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                 content, tags, source, recorded_at UNINDEXED
             );",
        )?;
        Ok(mem)
    }

    fn exec(&self, sql: &str) -> Result<(), String> {
        let c_sql = CString::new(sql).map_err(|e| e.to_string())?;
        let mut errmsg: *mut c_char = ptr::null_mut();
        let rc = unsafe { sqlite3_exec(self.db, c_sql.as_ptr(), ptr::null(), ptr::null_mut(), &mut errmsg) };
        if rc != SQLITE_OK {
            let msg = if !errmsg.is_null() {
                let s = unsafe { CStr::from_ptr(errmsg).to_string_lossy().into_owned() };
                unsafe { sqlite3_free(errmsg as *mut c_void) };
                s
            } else {
                format!("rc={}", rc)
            };
            return Err(format!("sqlite3_exec error: {}", msg));
        }
        Ok(())
    }

    /// Upsert a bi-temporal typed relation (closes previous contradicting fact with valid_to=now).
    /// Gated by Blood 0.0.29 `truth_guard` (prevents background self-ingestion of unverified claims).
    pub fn add_fact(
        &self,
        subject: &str,
        predicate: &str,
        object: &str,
        is_background: bool,
    ) -> Result<bool, String> {
        let guard_state = blood_ffi::truth_guard(1, 3, if is_background { 1 } else { 0 }, 1);
        if is_background && guard_state < 3 {
            // Blood TruthGuard blocked unverified background promotion
            return Ok(false);
        }
        let ts = now_unix();
        let src = if is_background { "background" } else { "user" };

        // 1. Close any currently active fact for the same (subject, predicate) with different object
        self.run_bind(
            "UPDATE relations SET valid_to = ?1 WHERE subject = ?2 AND predicate = ?3 AND valid_to IS NULL AND object != ?4;",
            &[(1, BindVal::Int(ts)), (2, BindVal::Text(subject)), (3, BindVal::Text(predicate)), (4, BindVal::Text(object))],
        )?;

        // 2. Insert new bi-temporal fact
        self.run_bind(
            "INSERT INTO relations(subject, predicate, object, valid_from, valid_to, recorded_at, source) VALUES(?1, ?2, ?3, ?4, NULL, ?4, ?5);",
            &[
                (1, BindVal::Text(subject)),
                (2, BindVal::Text(predicate)),
                (3, BindVal::Text(object)),
                (4, BindVal::Int(ts)),
                (5, BindVal::Text(src)),
            ],
        )?;

        // 3. Also index into FTS5 for unified keyword retrieval
        let summary = format!("{} {} {}", subject, predicate, object);
        self.run_bind(
            "INSERT INTO memories_fts(content, tags, source, recorded_at) VALUES(?1, ?2, ?3, ?4);",
            &[
                (1, BindVal::Text(&summary)),
                (2, BindVal::Text(predicate)),
                (3, BindVal::Text(src)),
                (4, BindVal::Int(ts)),
            ],
        )?;
        Ok(true)
    }

    #[allow(dead_code)]
    pub fn add_note(&self, content: &str, tags: &str, is_background: bool) -> Result<bool, String> {
        let guard_state = blood_ffi::truth_guard(1, 3, if is_background { 1 } else { 0 }, 1);
        if is_background && guard_state < 3 {
            return Ok(false);
        }
        let ts = now_unix();
        let src = if is_background { "background" } else { "user" };
        self.run_bind(
            "INSERT INTO memories_fts(content, tags, source, recorded_at) VALUES(?1, ?2, ?3, ?4);",
            &[
                (1, BindVal::Text(content)),
                (2, BindVal::Text(tags)),
                (3, BindVal::Text(src)),
                (4, BindVal::Int(ts)),
            ],
        )?;
        Ok(true)
    }

    pub fn query_active_facts(&self, keyword: &str, limit: usize) -> Vec<String> {
        let mut out = Vec::new();
        // SQLite text stops at NUL, so a keyword holding one cannot match anything.
        let Ok(c_pat) = CString::new(format!("%{}%", keyword)) else {
            return out;
        };
        let sql = CString::new(
            "SELECT subject, predicate, object FROM relations WHERE valid_to IS NULL AND (subject LIKE ?1 OR predicate LIKE ?1 OR object LIKE ?1) ORDER BY recorded_at DESC LIMIT ?2;",
        )
        .unwrap();
        let mut stmt: *mut c_void = ptr::null_mut();
        if unsafe { sqlite3_prepare_v2(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) } != SQLITE_OK {
            return out;
        }
        unsafe {
            sqlite3_bind_text(stmt, 1, c_pat.as_ptr(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(stmt, 2, limit as i64);
            while sqlite3_step(stmt) == SQLITE_ROW {
                let s = col_str(stmt, 0);
                let p = col_str(stmt, 1);
                let o = col_str(stmt, 2);
                out.push(format!("[{}] --({})--> [{}]", s, p, o));
            }
            sqlite3_finalize(stmt);
        }
        out
    }

    pub fn query_fts(&self, query: &str, limit: usize) -> Vec<String> {
        let mut out = Vec::new();
        // Sanitize FTS5 query tokens
        let clean: String = query
            .chars()
            .map(|c| if c.is_alphanumeric() || c > '\u{007F}' { c } else { ' ' })
            .collect();
        let terms: Vec<&str> = clean.split_whitespace().take(6).collect();
        if terms.is_empty() {
            return out;
        }
        let fts_q = terms.join(" OR ");
        let sql = CString::new(
            "SELECT content FROM memories_fts WHERE memories_fts MATCH ?1 ORDER BY rank LIMIT ?2;",
        )
        .unwrap();
        let mut stmt: *mut c_void = ptr::null_mut();
        if unsafe { sqlite3_prepare_v2(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) } != SQLITE_OK {
            return out;
        }
        let c_q = CString::new(fts_q).unwrap();
        unsafe {
            sqlite3_bind_text(stmt, 1, c_q.as_ptr(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(stmt, 2, limit as i64);
            while sqlite3_step(stmt) == SQLITE_ROW {
                out.push(col_str(stmt, 0));
            }
            sqlite3_finalize(stmt);
        }
        out
    }

    fn run_bind(&self, sql: &str, binds: &[(c_int, BindVal<'_>)]) -> Result<(), String> {
        let c_sql = CString::new(sql).map_err(|e| e.to_string())?;
        let mut stmt: *mut c_void = ptr::null_mut();
        let rc = unsafe { sqlite3_prepare_v2(self.db, c_sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) };
        if rc != SQLITE_OK {
            return Err(format!("sqlite3_prepare_v2 failed: rc={}", rc));
        }
        for &(idx, ref val) in binds {
            match val {
                BindVal::Int(v) => unsafe {
                    sqlite3_bind_int64(stmt, idx, *v);
                },
                BindVal::Text(s) => {
                    let cs = CString::new(*s).map_err(|e| e.to_string())?;
                    unsafe {
                        sqlite3_bind_text(stmt, idx, cs.as_ptr(), -1, SQLITE_TRANSIENT);
                    }
                }
            }
        }
        unsafe {
            sqlite3_step(stmt);
            sqlite3_finalize(stmt);
        }
        Ok(())
    }
}

enum BindVal<'a> {
    Int(i64),
    Text(&'a str),
}

unsafe fn col_str(stmt: *mut c_void, col: c_int) -> String {
    let p = unsafe { sqlite3_column_text(stmt, col) };
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }
}
