//! Local UI for the native compressor. Only image bytes cross the loopback
//! connection. ZIP contents, filenames and downloads stay in the browser.
use slimdeer::{batch, Device, Settings};
use std::{
    fs::{File, OpenOptions},
    process::Command,
    sync::{Condvar, Mutex},
    thread,
};
use tiny_http::{Header, Method, Request, Response, Server};

#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

const HTML: &str = include_str!("../../../web/src/folder.html");
const MAX_BODY: usize = 128 * 1024 * 1024;
const MEMORY_BUSY: &str = "系统可用内存不足，已暂停这张图片。请等其他任务结束后重试。";
const COMMIT_HEADROOM_MIB: u64 = 1024;

struct Memory {
    ram: u64,
    commit: u64,
}

#[cfg(windows)]
fn memory() -> Memory {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: the struct is initialized with its required size and remains
    // exclusively borrowed until GlobalMemoryStatusEx returns.
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
        // The driver can charge GPU buffers to Windows' commit limit even
        // when free physical RAM alone would appear sufficient.
        Memory { ram: status.ullAvailPhys >> 20, commit: status.ullAvailPageFile >> 20 }
    } else {
        Memory { ram: 1024, commit: 4096 }
    }
}

#[cfg(not(windows))]
fn memory() -> Memory {
    Memory { ram: 1024, commit: u64::MAX }
}

// Only the lock is shared. No file names or image bytes are written. The OS
// releases it when the owning file handle closes, even if a process exits.
fn large_image_lock() -> std::io::Result<File> {
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(std::env::temp_dir().join("slimdeer-large-image.lock"))?;
    file.lock()?;
    Ok(file)
}

fn commit_cost(pixels: usize, jpeg: bool, device: Device) -> u64 {
    // Allow for host images, codec workspaces and the OpenCL pyramids. The
    // largest JPEGs use CPU strips and only one decoded candidate at a time.
    let per_pixel = match device {
        Device::Gpu if jpeg => 192,
        Device::Gpu => 288,
        Device::Cpu if jpeg && pixels > batch::LARGE_IMAGE_PIXELS => 56,
        Device::Cpu => 112,
    };
    32 + (pixels as u64 * per_pixel).div_ceil(1 << 20)
}

fn select_device(requested: Device, pixels: usize, jpeg: bool, available: u64) -> Option<Device> {
    let budget = available.saturating_sub(COMMIT_HEADROOM_MIB);
    [requested, Device::Cpu].into_iter().find(|&d| commit_cost(pixels, jpeg, d) <= budget)
}

struct App {
    host: String,
    origin: String,
    page: String,
    work: Scheduler,
}

#[derive(Default)]
struct Usage {
    jobs: usize,
    reserved: u64,
    committed: u64,
    budget: u64,
}

impl Usage {
    fn admit(&mut self, cost: u64, free: u64) -> bool {
        if self.jobs == 0 {
            // One image can use virtual memory once its commit check passes.
            self.budget = free.saturating_sub(256).min(4096);
        } else {
            // Let a long queue expand if another application frees memory.
            self.budget = self.budget.max(free.saturating_sub(256).min(4096));
            if cost > self.budget.saturating_sub(self.reserved) || cost > free.saturating_sub(192) {
                return false;
            }
        }
        self.jobs += 1;
        self.reserved += cost;
        true
    }
}

#[derive(Default)]
struct Scheduler {
    usage: Mutex<Usage>,
    changed: Condvar,
}

struct Permit<'a> {
    scheduler: &'a Scheduler,
    cost: u64,
    commit: u64,
    device: Device,
    _large_lock: Option<File>,
    active: usize,
}

impl Scheduler {
    fn acquire(&self, input: &[u8], pixels: usize, requested: Device) -> Result<Permit<'_>, &'static str> {
        let jpeg = input.starts_with(&[0xff, 0xd8, 0xff]);
        let exclusive = pixels > 8_000_000 || slimdeer::apng::is_animated(input);
        // Never wait for another process while holding our own scheduler mutex.
        let lock = if exclusive { Some(large_image_lock().map_err(|_| "无法协调大图任务，请检查系统临时目录后重试")?) } else { None };
        let mut state = self.usage.lock().unwrap();
        loop {
            let free = memory();
            if let Some(device) = select_device(requested, pixels, jpeg, free.commit.saturating_sub(state.committed)) {
                let per_pixel = if matches!(device, Device::Gpu) && jpeg { 48 } else { 96 };
                let cost = if exclusive { 4097 } else { 24 + (pixels as u64 * per_pixel).div_ceil(1 << 20) + (input.len() as u64).div_ceil(1 << 20) };
                if state.admit(cost, free.ram) {
                    let commit = commit_cost(pixels, jpeg, device);
                    state.committed += commit;
                    return Ok(Permit { scheduler: self, cost, commit, device, _large_lock: lock, active: state.jobs });
                }
            } else if state.jobs == 0 {
                return Err(MEMORY_BUSY);
            }
            state = self.changed.wait(state).unwrap();
        }
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut state = self.scheduler.usage.lock().unwrap();
        state.jobs -= 1;
        state.reserved -= self.cost;
        state.committed -= self.commit;
        self.scheduler.changed.notify_all();
    }
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap()
}

fn parse_options(url: &str) -> Option<(Device, &str, Option<f64>)> {
    let mut parts = url.strip_prefix("/compress/")?.split('/');
    let device = match parts.next()? {
        "cpu" => Device::Cpu,
        "gpu" => Device::Gpu,
        _ => return None,
    };
    let format = parts.next()?;
    let target = match parts.next()? {
        "auto" => None,
        value if format == "webp" => match value.parse::<u8>().ok()? {
            n @ 1..=100 => Some(f64::from(n)),
            _ => return None,
        },
        _ => return None,
    };
    (parts.next().is_none() && matches!(format, "png" | "jpeg" | "webp")).then_some((device, format, target))
}

fn encode(input: &[u8], format: &str, settings: &Settings) -> Result<Vec<u8>, slimdeer::codec::Error> {
    match format {
        "jpeg" => slimdeer::compress_jpeg(input, settings).map(|r| r.jpeg),
        "webp" => slimdeer::compress_webp(input, settings).map(|r| r.webp),
        _ => slimdeer::compress(input, settings).map(|r| r.png),
    }
}

fn validate_dimensions(w: usize, h: usize, format: &str) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err("图片宽高不能为零".into());
    }
    if format == "webp" && w.max(h) > 16383 {
        return Err(format!("原图 {w} × {h}，WebP 格式每边最多 16383 像素。请关闭「统一转为 WebP」以保留原尺寸。"));
    }
    if w.max(8).saturating_mul(h.max(8)) > batch::MAX_SCORING_PIXELS {
        return Err(format!("原图 {w} × {h}，超过画质评分引擎支持的 {} 像素", batch::MAX_SCORING_PIXELS));
    }
    Ok(())
}

fn handle(mut request: Request, app: &App) -> std::io::Result<()> {
    let has = |name: &'static str, value: &str| request.headers().iter().any(|h| h.field.equiv(name) && h.value.as_str() == value);
    if !has("Host", &app.host) {
        return request.respond(Response::empty(403));
    }
    if request.method() == &Method::Get && request.url() == "/" {
        return request.respond(
            Response::from_string(&app.page)
                .with_header(header("Content-Type", "text/html; charset=utf-8"))
                .with_header(header("Cache-Control", "no-store"))
                .with_header(header(
                    "Content-Security-Policy",
                    "frame-ancestors 'none'; connect-src 'self' blob:; img-src blob: data:; object-src 'none'; base-uri 'none'",
                )),
        );
    }
    if request.method() != &Method::Post || !has("Origin", &app.origin) || !has("X-Slimdeer", "1") {
        return request.respond(Response::empty(403));
    }
    let url = request.url().to_owned();
    let Some((device, format, target)) = parse_options(&url) else {
        return request.respond(Response::empty(400));
    };
    let Some(len @ 1..=MAX_BODY) = request.body_length() else {
        return request.respond(Response::from_string("单张文件须在 128 MB 以内").with_status_code(413));
    };
    let mut input = Vec::new();
    if memory().commit < COMMIT_HEADROOM_MIB + (len as u64).div_ceil(1 << 20) || input.try_reserve_exact(len).is_err() {
        return request.respond(Response::from_string(MEMORY_BUSY).with_status_code(503));
    }
    input.resize(len, 0);
    request.as_reader().read_exact(&mut input)?;
    let Some((w, h)) = batch::dimensions(&input) else {
        return request.respond(Response::from_string("图片格式无效或无法读取尺寸").with_status_code(422));
    };
    if let Err(reason) = validate_dimensions(w, h, format) {
        return request.respond(Response::from_string(reason).with_status_code(413));
    }
    let permit = match app.work.acquire(&input, w * h, device) {
        Ok(permit) => permit,
        Err(reason) => return request.respond(Response::from_string(reason).with_status_code(503)),
    };
    let device = permit.device;
    let run = || {
        let mut settings = Settings { device, target, ..Default::default() };
        match encode(&input, format, &settings) {
            Ok(bytes) => Ok((bytes, device)),
            Err(error) if matches!(device, Device::Gpu) => {
                if select_device(Device::Cpu, w * h, input.starts_with(&[0xff, 0xd8, 0xff]), memory().commit).is_none() {
                    return Err(MEMORY_BUSY.into());
                }
                eprintln!("OpenCL: {error}. Retrying on CPU.");
                settings.device = Device::Cpu;
                encode(&input, format, &settings).map(|bytes| (bytes, Device::Cpu))
            }
            Err(error) => Err(error),
        }
    };
    let active = permit.active;
    let result = run();
    drop(permit);
    match result {
        Ok((bytes, used)) => request.respond(
            Response::from_data(bytes)
                .with_header(header("X-Slimdeer-Active", &active.to_string()))
                .with_header(header("X-Slimdeer-Device", if matches!(used, Device::Gpu) { "gpu" } else { "cpu" }))
                .with_header(header("Cache-Control", "no-store"))
                .with_header(header("Content-Type", &format!("image/{format}"))),
        ),
        Err(error) => request.respond(Response::from_string(error.to_string()).with_status_code(422)),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let server = Server::http(("127.0.0.1", 0))?;
    let host = server.server_addr().to_string();
    let origin = format!("http://{host}");
    let gpu = Device::Gpu.name().unwrap_or_else(|error| {
        eprintln!("OpenCL unavailable: {error}. Using native CPU.");
        ""
    });
    let threads = rayon::current_num_threads();
    // Chromium multiplexes at most six HTTP/1.1 connections per origin.
    // Each request can use the entire shared Rayon pool for nested work.
    let jobs = threads.min(6);
    let escaped = gpu.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;");
    let meta = format!(r#"<meta name="slimdeer-native" data-threads="{threads}" data-jobs="{jobs}" data-gpu="{escaped}">"#);
    let page = HTML.replace("<!-- native-engine -->", &meta);
    println!("slimdeer | {threads} CPU threads | {gpu}\n{origin}/\nKeep this window open. Press Ctrl+C to stop.");
    if !std::env::args().any(|a| a == "--no-open") {
        #[cfg(windows)]
        let _ = Command::new("rundll32.exe").args(["url.dll,FileProtocolHandler", &origin]).spawn();
        #[cfg(not(windows))]
        let _ = Command::new(if cfg!(target_os = "macos") { "open" } else { "xdg-open" }).arg(&origin).spawn();
    }
    let app = App { host, origin, page, work: Scheduler::default() };
    thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                for request in server.incoming_requests() {
                    // Closing a tab or replacing a batch can disconnect a request.
                    let _ = handle(request, &app);
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_commit_before_starting_or_falling_back() {
        let n = 9450 * 5315;
        assert!(matches!(select_device(Device::Gpu, n, true, 16384), Some(Device::Gpu)));
        assert!(matches!(select_device(Device::Gpu, n, true, 6144), Some(Device::Cpu)));
        assert!(select_device(Device::Gpu, n, true, 2048).is_none());
        assert!(select_device(Device::Cpu, n, true, 1024).is_none());
        assert!(matches!(select_device(Device::Cpu, n, true, 16384), Some(Device::Cpu)));
    }

    #[test]
    fn releasing_permit_restores_both_budgets() {
        let scheduler = Scheduler::default();
        let permit = scheduler.acquire(&[0xff, 0xd8, 0xff], 1024, Device::Cpu).unwrap();
        assert!(scheduler.usage.lock().unwrap().committed > 0);
        drop(permit);
        let state = scheduler.usage.lock().unwrap();
        assert_eq!((state.jobs, state.reserved, state.committed), (0, 0, 0));
    }

    #[test]
    fn dimensions_follow_the_output_format_and_scorer() {
        for format in ["jpeg", "webp", "png"] {
            assert!(validate_dimensions(9450, 5315, format).is_ok());
            assert!(validate_dimensions(0, 5315, format).is_err());
            assert!(validate_dimensions(usize::MAX, 10, format).is_err());
        }
        assert!(validate_dimensions(16383, 16383, "webp").is_ok());
        assert!(validate_dimensions(16384, 3000, "webp").unwrap_err().contains("16383"));
        assert!(validate_dimensions(16384, 3000, "jpeg").is_ok());
        assert!(validate_dimensions(3000, 16384, "png").is_ok());
        assert!(validate_dimensions(30000, 30000, "png").is_err());
    }

    #[test]
    fn memory_admission_is_per_image() {
        let mut usage = Usage::default();
        for _ in 0..6 {
            assert!(usage.admit(48, 640));
        }
        assert!(!usage.admit(180, 640));
        assert!(!usage.admit(48, 200));
        assert!(usage.admit(180, 1200));
        let mut large = Usage::default();
        assert!(large.admit(220, 2048));
        assert!(large.admit(220, 1828));
        assert!(!large.admit(4097, 1828));
        let mut exclusive = Usage::default();
        assert!(exclusive.admit(4097, 128));
        assert!(!exclusive.admit(48, 8192));
    }

    #[test]
    fn settings_match_folder_controls() {
        assert!(matches!(parse_options("/compress/gpu/webp/85"), Some((Device::Gpu, "webp", Some(85.0)))));
        assert!(matches!(parse_options("/compress/cpu/png/auto"), Some((Device::Cpu, "png", None))));
        for path in ["gpu/webp/0", "gpu/webp/101", "cpu/jpeg/85", "cpu/png/auto/extra", "gpu/avif/auto"] {
            assert!(parse_options(&format!("/compress/{path}")).is_none());
        }
    }
}
