use koffient_core::*;
use std::ffi::c_void;
use std::fs;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::os::fd::{BorrowedFd, FromRawFd, IntoRawFd};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

#[derive(Default)]
struct Counts {
    loads: AtomicUsize,
    unloads: AtomicUsize,
    cancels: AtomicUsize,
    destroys: AtomicUsize,
}
struct Fake {
    counts: Arc<Counts>,
    barrier: Option<Arc<Barrier>>,
}
unsafe extern "C" fn load(
    user: *mut c_void,
    fd: i64,
    offset: u64,
    length: u64,
    _path: *const u8,
    _path_len: usize,
    _options: *const LoadOptions,
    sink: Write,
    out: *mut c_void,
) -> i32 {
    assert!(fd >= 0);
    let owned = BorrowedFd::borrow_raw(fd as i32)
        .try_clone_to_owned()
        .unwrap();
    let mut file = fs::File::from_raw_fd(owned.into_raw_fd());
    assert_eq!(file.metadata().unwrap().len(), offset + length);
    file.seek(SeekFrom::Start(offset)).unwrap();
    let mut magic = [0; 4];
    file.read_exact(&mut magic).unwrap();
    assert_eq!(&magic, b"GGUF");
    let f = &*(user as *const Fake);
    f.counts.loads.fetch_add(1, Ordering::SeqCst);
    let result = b"{\"ok\":true}";
    sink.unwrap()(out, result.as_ptr(), result.len());
    OK
}
unsafe extern "C" fn run(
    user: *mut c_void,
    _operation: u32,
    _request: *const u8,
    _len: usize,
    _events: *const Events,
    sink: Write,
    out: *mut c_void,
) -> i32 {
    let f = &*(user as *const Fake);
    if let Some(b) = &f.barrier {
        b.wait();
        b.wait();
    }
    let result = b"{\"ok\":true,\"content\":\"done\"}";
    sink.unwrap()(out, result.as_ptr(), result.len());
    OK
}
unsafe extern "C" fn prepare(_: *mut c_void) {}
unsafe extern "C" fn cancel(user: *mut c_void) {
    (&*(user as *const Fake))
        .counts
        .cancels
        .fetch_add(1, Ordering::SeqCst);
}
unsafe extern "C" fn unload(user: *mut c_void) {
    (&*(user as *const Fake))
        .counts
        .unloads
        .fetch_add(1, Ordering::SeqCst);
}
unsafe extern "C" fn destroy(user: *mut c_void) {
    let f = Box::from_raw(user as *mut Fake);
    f.counts.destroys.fetch_add(1, Ordering::SeqCst);
}
unsafe extern "C" fn capture(user: *mut c_void, p: *const u8, n: usize) {
    let out = &mut *(user as *mut Vec<u8>);
    out.clear();
    out.extend_from_slice(std::slice::from_raw_parts(p, n));
}
fn new_runtime(barrier: Option<Arc<Barrier>>) -> (u64, Arc<Counts>) {
    let counts = Arc::new(Counts::default());
    let b = Backend {
        abi_version: 1,
        user: Box::into_raw(Box::new(Fake {
            counts: counts.clone(),
            barrier,
        })) as *mut c_void,
        load: Some(load),
        run: Some(run),
        prepare: Some(prepare),
        cancel: Some(cancel),
        unload: Some(unload),
        destroy: Some(destroy),
    };
    let handle = unsafe { koff_core_create(&b) };
    assert_ne!(handle, 0);
    (handle, counts)
}
fn fixture() -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "koff-core-{}-{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ));
    let mut header = b"GGUF\x03\x00\x00\x00".to_vec();
    header.extend_from_slice(&[0; 16]);
    fs::write(&path, header).unwrap();
    path.to_str().unwrap().to_string()
}
fn load_model(handle: u64, path: &str) -> (i32, String) {
    let options = LoadOptions {
        n_ctx: 4096,
        n_threads: 3,
        kv_q8: 1,
        reserved: 0,
        cpu_mask: 0,
    };
    let mut out = Vec::<u8>::new();
    let result = unsafe {
        koff_core_load(
            handle,
            path.as_ptr(),
            path.len(),
            &options,
            Some(capture),
            &mut out as *mut _ as *mut c_void,
        )
    };
    (result, String::from_utf8(out).unwrap())
}
fn invoke(handle: u64) -> i32 {
    let request = b"{}";
    let mut out = Vec::<u8>::new();
    let events = Events {
        progress: None,
        delta: None,
        user: ptr::null_mut(),
    };
    unsafe {
        koff_core_run(
            handle,
            2,
            request.as_ptr(),
            request.len(),
            &events,
            Some(capture),
            &mut out as *mut _ as *mut c_void,
        )
    }
}

#[test]
fn ownership_unload_reload_and_stale_handle() {
    let (h, c) = new_runtime(None);
    let p = fixture();
    assert_eq!(invoke(h), INVALID);
    assert_eq!(unsafe { koff_core_prepare(h) }, OK);
    assert_eq!(load_model(h, &p).0, OK);
    assert_eq!(invoke(h), OK);
    assert_eq!(unsafe { koff_core_unload(h) }, OK);
    assert_eq!(invoke(h), INVALID);
    assert_eq!(load_model(h, &p).0, OK);
    assert_eq!(unsafe { koff_core_close(h) }, OK);
    assert_eq!(c.destroys.load(Ordering::SeqCst), 1);
    assert_eq!(unsafe { koff_core_close(h) }, INVALID);
    assert_eq!(unsafe { koff_core_cancel(h) }, INVALID);
    assert_eq!(invoke(h), INVALID);
    assert_eq!(c.destroys.load(Ordering::SeqCst), 1);
    fs::remove_file(p).unwrap();
}

#[test]
fn cancel_before_load_survives_queue_and_invalid_model_is_not_executed() {
    let (h, c) = new_runtime(None);
    let p = fixture();
    assert_eq!(unsafe { koff_core_cancel(h) }, OK);
    assert_eq!(load_model(h, &p).0, CANCELLED);
    assert_eq!(c.loads.load(Ordering::SeqCst), 0);
    assert_eq!(unsafe { koff_core_prepare(h) }, OK);
    assert_eq!(load_model(h, &p).0, OK);
    fs::write(&p, b"not-a-model").unwrap();
    let (code, json) = load_model(h, &p);
    assert_eq!(code, INVALID);
    assert!(json.contains("expected KOFF or GGUF"));
    assert_eq!(invoke(h), INVALID);
    assert_eq!(c.loads.load(Ordering::SeqCst), 1);
    assert_eq!(unsafe { koff_core_close(h) }, OK);
    fs::remove_file(p).unwrap();
}

#[test]
fn concurrent_cancel_does_not_destroy_a_running_backend() {
    let barrier = Arc::new(Barrier::new(2));
    let (h, c) = new_runtime(Some(barrier.clone()));
    let p = fixture();
    assert_eq!(load_model(h, &p).0, OK);
    let worker = std::thread::spawn(move || invoke(h));
    barrier.wait();
    assert_eq!(unsafe { koff_core_close(h) }, BUSY);
    assert_eq!(unsafe { koff_core_unload(h) }, BUSY);
    assert_eq!(unsafe { koff_core_prepare(h) }, BUSY);
    assert_eq!(unsafe { koff_core_cancel(h) }, OK);
    assert_eq!(c.cancels.load(Ordering::SeqCst), 1);
    assert_eq!(c.destroys.load(Ordering::SeqCst), 0);
    barrier.wait();
    assert_eq!(worker.join().unwrap(), OK);
    assert_eq!(unsafe { koff_core_close(h) }, OK);
    assert_eq!(c.destroys.load(Ordering::SeqCst), 1);
    fs::remove_file(p).unwrap();
}

#[test]
fn malformed_container_fails_before_backend_and_without_leaking_handle() {
    let (h, c) = new_runtime(None);
    let p = fixture();
    fs::write(&p, b"KOFF\x00\x00\x03\x00").unwrap();
    assert_eq!(load_model(h, &p).0, INVALID);
    assert_eq!(c.loads.load(Ordering::SeqCst), 0);
    assert_eq!(unsafe { koff_core_close(h) }, OK);
    assert_eq!(c.destroys.load(Ordering::SeqCst), 1);
    fs::remove_file(p).unwrap();
}

#[test]
fn validated_container_passes_same_open_descriptor_at_payload_offset() {
    let (h, c) = new_runtime(None);
    let p = fixture();
    let original = fs::read(&p).unwrap();
    let mut source = Cursor::new(original.clone());
    let mut packed = Cursor::new(Vec::new());
    let index = koffient_format::pack_gguf(&mut source, &mut packed, "fixture", 4096).unwrap();
    let offset = index.payload().offset as usize;
    assert_eq!(&packed.get_ref()[offset..], original.as_slice());
    fs::write(&p, packed.get_ref()).unwrap();
    assert_eq!(load_model(h, &p).0, OK);
    assert_eq!(invoke(h), OK);
    assert_eq!(c.loads.load(Ordering::SeqCst), 1);
    // CRC failure anywhere in the payload prevents another backend load.
    packed.get_mut()[offset + 16] ^= 1;
    fs::write(&p, packed.get_ref()).unwrap();
    assert_eq!(load_model(h, &p).0, INVALID);
    assert_eq!(c.loads.load(Ordering::SeqCst), 1);
    assert_eq!(invoke(h), INVALID);
    assert_eq!(unsafe { koff_core_close(h) }, OK);
    fs::remove_file(p).unwrap();
}
