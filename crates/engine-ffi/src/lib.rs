//! Clean v2 C ABI for `gakumas-engine` (`gakumas_engine.dll` / `libgakumas_engine.so`).
//! Supports loading `.gkmp` binary packs directly by path or memory buffer,
//! zero-serialization hot paths (`ge_fork`, `ge_step`, `ge_line`, `ge_score`),
//! and in-process multi-threaded GNRPA + PIMC search.
use engine_core::{data, s, Cell, Engine, Master, R};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::Arc;
use std::{ptr, slice};

pub struct Board {
    engine: Engine,
    failed: bool,
}

thread_local! {
    static ERROR: RefCell<CString> = RefCell::new(CString::default());
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn guarded<T>(failure: T, f: impl FnOnce() -> R<T>) -> T {
    let e = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => return v,
        Ok(Err(e)) => e,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| p.downcast_ref::<&str>().copied())
                .unwrap_or("native invariant failed");
            format!("engine panic: {msg}")
        }
    };
    ERROR.with(|s| *s.borrow_mut() = CString::new(e.replace('\0', "\\0")).unwrap());
    failure
}

unsafe fn bytes<'a>(data: *const u8, len: u32) -> R<&'a [u8]> {
    if data.is_null() {
        return Err("null input buffer".into());
    }
    Ok(slice::from_raw_parts(data, len as usize))
}

unsafe fn json(data: *const u8, len: u32) -> R<Cell> {
    serde_json::from_slice(bytes(data, len)?).map_err(|e| format!("invalid JSON: {e}"))
}

fn output(v: &Cell) -> R<*const c_char> {
    OUTPUT.with(|s| {
        let mut buf = s.borrow_mut();
        buf.clear();
        serde_json::to_writer(&mut *buf, v).map_err(|e| e.to_string())?;
        buf.push(0);
        Ok(buf.as_ptr().cast())
    })
}

impl Board {
    fn run<T>(&mut self, f: impl FnOnce(&mut Engine) -> R<T>) -> R<T> {
        if self.failed {
            return Err("command failed on this branch; discard it and fork its parent".into());
        }
        self.failed = true;
        let res = f(&mut self.engine)?;
        self.failed = false;
        Ok(res)
    }
}

#[no_mangle]
pub extern "C" fn ge_last_error() -> *const c_char {
    ERROR.with(|s| s.borrow().as_ptr())
}

/// Open a Master from a `.gkmp` file, raw JSON pack file, or raw master source directory path.
#[no_mangle]
pub unsafe extern "C" fn ge_master_open_path(path_utf8: *const c_char) -> *mut Arc<Master> {
    guarded(ptr::null_mut(), || {
        if path_utf8.is_null() {
            return Err("null master path".into());
        }
        let path_str = CStr::from_ptr(path_utf8)
            .to_str()
            .map_err(|e| format!("invalid utf-8 path: {e}"))?;
        let master = Master::open(Path::new(path_str))?;
        Ok(Box::into_raw(Box::new(Arc::new(master))))
    })
}

/// Open a Master from in-memory `.gkmp` binary bytes or UTF-8 JSON pack bytes.
#[no_mangle]
pub unsafe extern "C" fn ge_master_open_bytes(data: *const u8, len: u32) -> *mut Arc<Master> {
    guarded(ptr::null_mut(), || {
        let master = Master::from_bytes(bytes(data, len)?)?;
        Ok(Box::into_raw(Box::new(Arc::new(master))))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_master_close(p: *mut Arc<Master>) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ge_board_open(
    m: *const Arc<Master>,
    opening_json: *const u8,
    len: u32,
) -> *mut Board {
    guarded(ptr::null_mut(), || {
        let master = m.as_ref().ok_or("null master")?;
        let engine = Engine::from_json(Arc::clone(master), bytes(opening_json, len)?)?;
        Ok(Box::into_raw(Box::new(Board {
            engine,
            failed: false,
        })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_board_fork(p: *const Board) -> *mut Board {
    guarded(ptr::null_mut(), || {
        let b = p.as_ref().ok_or("null board")?;
        if b.failed {
            return Err("cannot fork a failed board".into());
        }
        Ok(Box::into_raw(Box::new(Board {
            engine: b.engine.clone(),
            failed: false,
        })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_board_close(p: *mut Board) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ge_score(p: *const Board) -> i32 {
    guarded(-1, || {
        let b = p.as_ref().ok_or("null board")?;
        Ok(b.engine.score_of())
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_finished(p: *const Board) -> i32 {
    guarded(-1, || {
        let b = p.as_ref().ok_or("null board")?;
        Ok(b.engine.is_finished() as i32)
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_hand_len(p: *const Board) -> i32 {
    guarded(-1, || {
        let b = p.as_ref().ok_or("null board")?;
        Ok(b.engine.pools.hand.len() as i32)
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_can_play(p: *mut Board, index: u32) -> i32 {
    guarded(-1, || {
        let b = p.as_mut().ok_or("null board")?;
        b.run(|e| Ok(e.can_play_card(index as usize)? as i32))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_step(p: *mut Board, action: i32) -> i32 {
    guarded(-1, || {
        let b = p.as_mut().ok_or("null board")?;
        b.run(|e| {
            e.step(action)?;
            Ok(0)
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_line(p: *mut Board, actions_ptr: *const i32, len: u32) -> i32 {
    guarded(-1, || {
        if len > 0 && actions_ptr.is_null() {
            return Err("null actions".into());
        }
        let b = p.as_mut().ok_or("null board")?;
        b.run(|e| {
            if len != 0 {
                for &action in slice::from_raw_parts(actions_ptr, len as usize) {
                    e.step(action)?;
                }
            }
            Ok(0)
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_state(p: *const Board) -> *const c_char {
    guarded(ptr::null(), || {
        output(&p.as_ref().ok_or("null board")?.engine.snapshot(true))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_command(
    p: *mut Board,
    command_json: *const u8,
    len: u32,
) -> *const c_char {
    guarded(ptr::null(), || {
        let b = p.as_mut().ok_or("null board")?;
        let command = json(command_json, len)?;
        if s(&command["op"]) == "finalize" {
            b.engine.apply_command(&command)?;
        } else {
            b.run(|e| e.apply_command(&command))?;
        }
        let eng = &mut b.engine;
        let state = eng.snapshot(true);
        let probes = Cell::array(eng.take_probes());
        output(&data!({ "state": state, "probes": probes }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_gnrpa_solve(
    p: *const Board,
    budget_ms: u32,
    threads: u32,
    level: u32,
    inner_iter: u32,
    seed: u32,
) -> *const c_char {
    guarded(ptr::null(), || {
        let b = p.as_ref().ok_or("null board")?;
        if b.failed {
            return Err("cannot solve a failed board".into());
        }
        let root = engine_core::sim::FastEngine::try_from_engine_diag(&b.engine)?;
        output(&engine_core::search::gnrpa_solve_sim(
            &root,
            budget_ms as u64,
            threads as usize,
            level.clamp(1, 2) as u8,
            inner_iter.clamp(4, 64) as usize,
            seed,
            None,
        ))
    })
}

#[no_mangle]
pub unsafe extern "C" fn ge_pimc_search(
    m: *const Arc<Master>,
    request_json: *const u8,
    len: u32,
) -> *const c_char {
    guarded(ptr::null(), || {
        let master = m.as_ref().ok_or("null master")?;
        let req = json(request_json, len)?;
        output(&engine_core::search::pimc_search(Arc::clone(master), req)?)
    })
}
