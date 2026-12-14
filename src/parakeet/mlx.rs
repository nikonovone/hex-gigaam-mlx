//! In-process GigaAM MLX. One thread owns all native model state, including
//! cache trimming and idle unmapping. The GGUF path remains available.
use crate::transcription::gguf_session::chunk_ranges;
use std::ffi::{CString, c_char, c_int, c_void};
use std::io;
use std::sync::OnceLock;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant};

const IDLE: Duration = Duration::from_secs(180);
const TRIM: Duration = Duration::from_secs(2);
type Open = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type Run = unsafe extern "C" fn(*mut c_void, *const f32, usize, *mut u8, usize) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void);
type Trim = unsafe extern "C" fn();

struct Api {
    open: Open,
    run: Run,
    close: Close,
    trim: Trim,
    weights: CString,
}

fn api() -> io::Result<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        let exe = std::env::current_exe().ok()?;
        let contents = exe.parent()?.parent()?;
        let path = CString::new(
            contents
                .join("Frameworks/libGigaMLX.dylib")
                .as_os_str()
                .as_encoded_bytes(),
        )
        .ok()?;
        let weights = CString::new(
            contents
                .join("Resources/GigaAM.q8")
                .as_os_str()
                .as_encoded_bytes(),
        )
        .ok()?;
        // SAFETY: Load only the library bundled with this executable. Do not
        // dlclose while MLX has process-wide Metal queues or cached functions.
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_LOCAL | libc::RTLD_NOW) };
        if handle.is_null() {
            return None;
        }
        macro_rules! function {
            ($name:expr, $ty:ty) => {{
                // SAFETY: These checked symbols match the C ABI in giga.cpp.
                let ptr = unsafe { libc::dlsym(handle, $name.as_ptr()) };
                if ptr.is_null() {
                    return None;
                }
                unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
            }};
        }
        Some(Api {
            open: function!(c"giga_open", Open),
            run: function!(c"giga_run", Run),
            trim: function!(c"giga_trim", Trim),
            close: function!(c"giga_close", Close),
            weights,
        })
    })
    .as_ref()
    .ok_or_else(|| io::Error::other("native MLX library unavailable"))
}

struct Model(&'static Api, *mut c_void);
impl Model {
    fn open() -> io::Result<Self> {
        let api = api()?;
        // SAFETY: nul-terminated, immutable path lives for the entire call.
        let ptr = unsafe { (api.open)(api.weights.as_ptr()) };
        if ptr.is_null() {
            return Err(io::Error::other("could not map GigaAM weights"));
        }
        tracing::info!("GigaAM native MLX mapped weights (Metal no-copy)");
        Ok(Self(api, ptr))
    }

    fn run(&self, audio: &[f32]) -> io::Result<String> {
        let mut output = vec![0u8; 65536];
        // SAFETY: the model is owned by this thread. C++ reads audio and
        // writes at most output.len() bytes, retaining neither slice.
        let length = unsafe {
            (self.0.run)(
                self.1,
                audio.as_ptr(),
                audio.len(),
                output.as_mut_ptr(),
                output.len(),
            )
        };
        if length < 0 || length as usize > output.len() {
            return Err(io::Error::other("native MLX inference failed"));
        }
        output.truncate(length as usize);
        String::from_utf8(output).map_err(io::Error::other)
    }
}
impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: sole owner, exactly one close per successful open.
        unsafe { (self.0.close)(self.1) }
    }
}

enum Job {
    Warm,
    Clip(Vec<f32>),
}
type Response = io::Result<String>;
type Request = (Job, SyncSender<Response>);

fn serve(rx: Receiver<Request>) {
    let mut model: Option<Model> = None;
    let mut last = Instant::now();
    let mut trimmed = false;
    loop {
        let (job, reply) = if let Some(active) = &model {
            let limit = if trimmed { IDLE } else { TRIM };
            match rx.recv_timeout(limit.saturating_sub(last.elapsed())) {
                Ok(v) => v,
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => {
                    if last.elapsed() >= IDLE {
                        model = None;
                        tracing::info!("GigaAM native MLX unloaded after 180s idle");
                    } else {
                        // SAFETY: no active inference on the owner thread.
                        unsafe { (active.0.trim)() };
                        trimmed = true;
                    }
                    continue;
                }
            }
        } else {
            let Ok(v) = rx.recv() else { return };
            v
        };
        let result = (|| {
            let cold = model.is_none();
            if cold {
                model = Some(Model::open()?);
            }
            let active = model.as_ref().unwrap();
            match job {
                Job::Warm if cold => active.run(&vec![0.0; 35200]),
                Job::Warm => Ok(String::new()),
                Job::Clip(audio) => active.run(&audio),
            }
        })();
        last = Instant::now();
        trimmed = false;
        if result.is_err() {
            model = None;
        }
        if reply.send(result).is_err() {
            return;
        }
    }
}

pub(super) struct Worker(SyncSender<Request>);
fn request(worker: &mut Option<Worker>, job: Job) -> Response {
    if worker.is_none() {
        let (tx, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("gigaam-mlx".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || serve(rx))?;
        *worker = Some(Worker(tx));
    }
    let (tx, rx) = mpsc::sync_channel(1);
    worker
        .as_ref()
        .unwrap()
        .0
        .try_send((job, tx))
        .map_err(|_| io::Error::other("native worker stopped"))?;
    rx.recv_timeout(Duration::from_secs(30))
        .map_err(io::Error::other)?
}

pub(super) fn warm(worker: &mut Option<Worker>) -> bool {
    if let Err(error) = request(worker, Job::Warm) {
        tracing::warn!(%error,"native MLX prewarm failed");
        *worker = None;
        return false;
    }
    true
}

pub(super) fn transcribe(worker: &mut Option<Worker>, audio: &[f32]) -> Option<String> {
    let start = Instant::now();
    let mut texts = Vec::new();
    for range in chunk_ranges(audio, 30 * 16000) {
        match request(worker, Job::Clip(audio[range].to_vec())) {
            Ok(text) => {
                if !text.is_empty() {
                    texts.push(text)
                }
            }
            Err(error) => {
                *worker = None;
                tracing::warn!(%error,"GigaAM MLX unavailable, retrying with GGUF");
                return None;
            }
        }
    }
    tracing::info!(
        elapsed_ms = start.elapsed().as_millis(),
        "GigaAM MLX inference complete (native)"
    );
    Some(texts.join(" "))
}
