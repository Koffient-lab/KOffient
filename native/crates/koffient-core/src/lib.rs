//! Runtime ownership and bounded model validation behind a stable C ABI.
//! The backend owns inference resources, Core owns its lifetime and open model.
//! Input pointers must remain valid during calls; callbacks must not unwind.
use koffient_format::{Backend as FormatBackend, KoffIndex, ModelFormat};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const OK: i32 = 0;
pub const INVALID: i32 = 1;
pub const BUSY: i32 = 2;
pub const CANCELLED: i32 = 3;
pub const BACKEND: i32 = 4;
pub type Write = Option<unsafe extern "C" fn(*mut c_void, *const u8, usize)>;
type Progress = Option<unsafe extern "C" fn(*mut c_void, u32, u32)>;

#[repr(C)]
pub struct Events {
    pub progress: Progress,
    pub delta: Write,
    pub user: *mut c_void,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LoadOptions {
    pub n_ctx: u32,
    pub n_threads: u32,
    pub kv_q8: u32,
    pub reserved: u32,
    pub cpu_mask: u64,
}
type LoadFn = unsafe extern "C" fn(
    *mut c_void,
    i64,
    u64,
    u64,
    *const u8,
    usize,
    *const LoadOptions,
    Write,
    *mut c_void,
) -> i32;
type RunFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    *const u8,
    usize,
    *const Events,
    Write,
    *mut c_void,
) -> i32;
type Action = unsafe extern "C" fn(*mut c_void);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Backend {
    pub abi_version: u32,
    pub user: *mut c_void,
    pub load: Option<LoadFn>,
    pub run: Option<RunFn>,
    pub prepare: Option<Action>,
    pub cancel: Option<Action>,
    pub unload: Option<Action>,
    pub destroy: Option<Action>,
}
// The backend ABI requires concurrent cancel to be safe. Other calls are exclusive.
unsafe impl Send for Backend {}
unsafe impl Sync for Backend {}

struct Runtime {
    backend: Backend,
    busy: AtomicBool,
    closed: AtomicBool,
    cancelled: AtomicBool,
    model: Mutex<Option<File>>,
}
impl Drop for Runtime {
    fn drop(&mut self) {
        // All operations and concurrent cancellation hold an Arc. The model File
        // remains open during destroy, and is closed by field drop afterwards.
        unsafe { self.backend.destroy.unwrap()(self.backend.user) };
    }
}
struct Lease<'a>(&'a Runtime);
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}
impl Runtime {
    fn lease(&self) -> Result<Lease<'_>, i32> {
        self.busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| BUSY)?;
        let lease = Lease(self);
        if self.closed.load(Ordering::Acquire) {
            return Err(INVALID);
        }
        Ok(lease)
    }
}
type Registry = Mutex<HashMap<u64, Arc<Runtime>>>;
fn registry() -> &'static Registry {
    static HANDLES: OnceLock<Registry> = OnceLock::new();
    HANDLES.get_or_init(|| Mutex::new(HashMap::new()))
}
fn runtime(handle: u64) -> Result<Arc<Runtime>, i32> {
    registry()
        .lock()
        .map_err(|_| INVALID)?
        .get(&handle)
        .cloned()
        .ok_or(INVALID)
}
fn escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
unsafe fn fail(code: i32, message: &str, sink: Write, user: *mut c_void) -> i32 {
    if let Some(write) = sink {
        let json = format!(
            "{{\"ok\":false,\"code\":{code},\"error\":\"{}\"}}",
            escape(message)
        );
        write(user, json.as_ptr(), json.len());
    }
    code
}
unsafe fn bytes<'a>(ptr: *const u8, len: usize, max: usize) -> Result<&'a [u8], i32> {
    if ptr.is_null() || len == 0 || len > max {
        return Err(INVALID);
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}
unsafe extern "C" fn capture_result(user: *mut c_void, data: *const u8, len: usize) {
    let output = &mut *(user as *mut Vec<u8>);
    output.clear();
    if !data.is_null() && len <= 1024 * 1024 {
        output.extend_from_slice(std::slice::from_raw_parts(data, len));
    }
}

#[no_mangle]
/// # Safety
/// `backend` must point to a readable v1 table. Its callbacks and userdata must
/// remain valid until destroy; cancel must be thread-safe and callbacks must not unwind.
pub unsafe extern "C" fn koff_core_create(backend: *const Backend) -> u64 {
    if backend.is_null() {
        return 0;
    }
    let backend = *backend;
    if backend.abi_version != 1
        || backend.load.is_none()
        || backend.run.is_none()
        || backend.prepare.is_none()
        || backend.cancel.is_none()
        || backend.unload.is_none()
        || backend.destroy.is_none()
    {
        return 0;
    }
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let handle = NEXT.fetch_add(1, Ordering::Relaxed);
    if handle == 0 {
        return 0;
    }
    let Ok(mut handles) = registry().lock() else {
        return 0;
    };
    handles.insert(
        handle,
        Arc::new(Runtime {
            backend,
            busy: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            model: Mutex::new(None),
        }),
    );
    handle
}

#[no_mangle]
/// # Safety
/// The backend callbacks registered for this handle must uphold their ABI contract.
pub unsafe extern "C" fn koff_core_prepare(handle: u64) -> i32 {
    let rt = match runtime(handle) {
        Ok(rt) => rt,
        Err(e) => return e,
    };
    let _lease = match rt.lease() {
        Ok(v) => v,
        Err(e) => return e,
    };
    rt.cancelled.store(false, Ordering::Release);
    rt.backend.prepare.unwrap()(rt.backend.user);
    OK
}

fn open_model(path: &str, cancelled: &AtomicBool) -> Result<(File, u64, u64), String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let (offset, payload_length) = if &magic[..4] == b"KOFF" {
        let index =
            KoffIndex::read_with_progress(&mut file, |_, _| !cancelled.load(Ordering::Acquire))
                .map_err(|e| e.to_string())?;
        if index.manifest.format().map_err(|e| e.to_string())? != ModelFormat::Gguf
            || index.manifest.backend().map_err(|e| e.to_string())? != FormatBackend::LlamaCpp
        {
            return Err("runtime requires GGUF/llama.cpp payload".into());
        }
        let payload = index.payload();
        if payload.offset.checked_add(payload.length) != Some(length) {
            return Err("GGUF payload must end at physical EOF".into());
        }
        (payload.offset, payload.length)
    } else if &magic[..4] == b"GGUF"
        && matches!(u32::from_le_bytes(magic[4..8].try_into().unwrap()), 2 | 3)
    {
        // Raw GGUF is the explicit baseline path, not mislabeled as .koff.
        (0, length)
    } else {
        return Err("unsupported model: expected KOFF or GGUF v2/v3".into());
    };
    if file.metadata().map_err(|e| e.to_string())?.len() != length {
        return Err("model changed during validation".into());
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    Ok((file, offset, payload_length))
}

#[no_mangle]
/// # Safety
/// Path/options pointers must be readable for their declared sizes during this
/// call. The sink and its userdata must remain valid until return and must not unwind.
pub unsafe extern "C" fn koff_core_load(
    handle: u64,
    path: *const u8,
    path_len: usize,
    options: *const LoadOptions,
    sink: Write,
    sink_user: *mut c_void,
) -> i32 {
    let rt = match runtime(handle) {
        Ok(rt) => rt,
        Err(e) => return fail(e, "closed runtime", sink, sink_user),
    };
    let _lease = match rt.lease() {
        Ok(v) => v,
        Err(e) => return fail(e, "runtime is busy or closed", sink, sink_user),
    };
    if options.is_null() || sink.is_none() {
        return fail(INVALID, "missing options/result sink", sink, sink_user);
    }
    let opts = *options;
    if !(512..=65536).contains(&opts.n_ctx)
        || !(1..=256).contains(&opts.n_threads)
        || opts.kv_q8 > 1
        || opts.reserved != 0
    {
        return fail(INVALID, "invalid model configuration", sink, sink_user);
    }
    let path_bytes = match bytes(path, path_len, 32768) {
        Ok(b) => b,
        Err(e) => return fail(e, "invalid path", sink, sink_user),
    };
    let path_str = match std::str::from_utf8(path_bytes) {
        Ok(s) if !s.contains('\0') => s,
        _ => return fail(INVALID, "path must be UTF8 without NUL", sink, sink_user),
    };
    // A replacement must not leave the previous heavyweight backend orphaned on
    // validation failure or cancellation. The old descriptor closes after unload.
    rt.backend.unload.unwrap()(rt.backend.user);
    let mut model = match rt.model.lock() {
        Ok(v) => v,
        Err(_) => return fail(INVALID, "poisoned runtime", sink, sink_user),
    };
    *model = None;
    if rt.cancelled.load(Ordering::Acquire) {
        return fail(CANCELLED, "cancelled", sink, sink_user);
    }
    let (file, offset, length) = match open_model(path_str, &rt.cancelled) {
        Ok(v) => v,
        Err(e) => {
            return if rt.cancelled.load(Ordering::Acquire) {
                fail(CANCELLED, "cancelled", sink, sink_user)
            } else {
                fail(INVALID, &e, sink, sink_user)
            }
        }
    };
    if rt.cancelled.load(Ordering::Acquire) {
        return fail(CANCELLED, "cancelled", sink, sink_user);
    }
    #[cfg(unix)]
    let fd = {
        use std::os::fd::AsRawFd;
        file.as_raw_fd() as i64
    };
    #[cfg(not(unix))]
    let fd = -1i64; // Current native execution targets are Android/Linux.
    if fd < 0 {
        return fail(
            INVALID,
            "native backend requires Android or Linux",
            sink,
            sink_user,
        );
    }
    let mut output = Vec::<u8>::new();
    let result = rt.backend.load.unwrap()(
        rt.backend.user,
        fd,
        offset,
        length,
        path,
        path_len,
        options,
        Some(capture_result),
        &mut output as *mut _ as *mut c_void,
    );
    if result == OK && !rt.cancelled.load(Ordering::Acquire) {
        *model = Some(file);
    } else {
        rt.backend.unload.unwrap()(rt.backend.user);
        if result == OK {
            return fail(CANCELLED, "cancelled", sink, sink_user);
        }
    }
    if output.is_empty() {
        rt.backend.unload.unwrap()(rt.backend.user);
        *model = None;
        return fail(
            BACKEND,
            "backend did not provide a valid load result",
            sink,
            sink_user,
        );
    }
    sink.unwrap()(sink_user, output.as_ptr(), output.len());
    result
}

#[no_mangle]
/// # Safety
/// Request/events pointers and callback userdata must be valid until return.
/// All callbacks run synchronously, borrow their arguments, and must not unwind.
pub unsafe extern "C" fn koff_core_run(
    handle: u64,
    operation: u32,
    request: *const u8,
    request_len: usize,
    events: *const Events,
    sink: Write,
    sink_user: *mut c_void,
) -> i32 {
    let rt = match runtime(handle) {
        Ok(rt) => rt,
        Err(e) => return fail(e, "closed runtime", sink, sink_user),
    };
    let _lease = match rt.lease() {
        Ok(v) => v,
        Err(e) => return fail(e, "runtime is busy or closed", sink, sink_user),
    };
    if !matches!(operation, 1 | 2)
        || bytes(request, request_len, 16 * 1024 * 1024).is_err()
        || events.is_null()
        || sink.is_none()
    {
        return fail(INVALID, "invalid operation/request/events", sink, sink_user);
    }
    if rt.model.lock().map(|m| m.is_none()).unwrap_or(true) {
        return fail(INVALID, "model is not loaded", sink, sink_user);
    }
    // Run even when cancelled: backend returns its usual partial-result/stop
    // representation, preserving the app's distinction between errors and Stop.
    rt.backend.run.unwrap()(
        rt.backend.user,
        operation,
        request,
        request_len,
        events,
        sink,
        sink_user,
    )
}

#[no_mangle]
/// # Safety
/// Registered cancel callbacks must support concurrent invocation with load/run.
pub unsafe extern "C" fn koff_core_cancel(handle: u64) -> i32 {
    let rt = match runtime(handle) {
        Ok(rt) => rt,
        Err(e) => return e,
    };
    rt.cancelled.store(true, Ordering::Release);
    rt.backend.cancel.unwrap()(rt.backend.user);
    OK
}

#[no_mangle]
/// # Safety
/// The registered backend unload callback must release model resources without unwinding.
pub unsafe extern "C" fn koff_core_unload(handle: u64) -> i32 {
    let rt = match runtime(handle) {
        Ok(rt) => rt,
        Err(e) => return e,
    };
    let _lease = match rt.lease() {
        Ok(v) => v,
        Err(e) => return e,
    };
    rt.backend.unload.unwrap()(rt.backend.user);
    let result = match rt.model.lock() {
        Ok(mut m) => {
            *m = None;
            OK
        }
        Err(_) => INVALID,
    };
    result
}

#[no_mangle]
/// # Safety
/// The registered backend destroy callback must release its userdata exactly once
/// and must not unwind. BUSY means no ownership was released; cancel and retry.
pub unsafe extern "C" fn koff_core_close(handle: u64) -> i32 {
    let rt = match runtime(handle) {
        Ok(rt) => rt,
        Err(e) => return e,
    };
    let _lease = match rt.lease() {
        Ok(v) => v,
        Err(e) => return e,
    };
    rt.closed.store(true, Ordering::Release);
    match registry().lock() {
        Ok(mut r) => {
            r.remove(&handle);
            OK
        }
        Err(_) => INVALID,
    }
}
