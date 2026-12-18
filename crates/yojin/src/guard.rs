//! Per-job memory guard: a job never runs the machine out of memory.
//!
//! A sampler thread checks every 2 ms that
//! - the process's VRAM use on the job's adapter stays within the limit (OS
//!   budget minus [`crate::gpu::Gpu::headroom`], or the user's cap): past
//!   the budget Windows moves GPU buffers into system RAM;
//! - the process's VRAM use stays [`BUDGET_MARGIN`] under the OS budget as it
//!   is now: another process taking VRAM shrinks this process's budget, and
//!   the job stops before Windows moves its buffers out;
//! - free physical RAM and free commit (RAM + page file) stay above
//!   [`RAM_FLOOR`]: below it Windows pages to disk or allocations fail.
//!
//! The sampler also records the highest VRAM use and the highest process
//! private commit ([`process_commit`]) it saw, for measuring what a model
//! really takes ([`MemoryGuard::take_vram_peak`], [`MemoryGuard::take_commit_peak`]).
//!
//! The first breach trips the guard: it records why and terminates the
//! in-flight ONNX Runtime call ([`MemoryGuard::run_options`]); ORT stops at the
//! next node. The engine checks [`MemoryGuard::check`] between model loads and
//! runs, so a tripped job stops within one node instead of after a whole run.
//!
//! A [`Stopper`] stops the job the same way from another thread (a user's
//! cancel): the run ends within a node and [`MemoryGuard::check`] fails with
//! [`Stopped`] instead of a trip ([`Tripped`]).

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

use anyhow::{Context, Result};
use ort::session::RunOptions;

pub(crate) const GIB: u64 = 1024 * 1024 * 1024;

/// Bytes for messages: GB with one decimal, MB below 1 GB (a 49 MB stage would
/// read "0.0 GB").
pub fn gib(bytes: u64) -> String {
    if bytes < GIB { format!("{} MB", bytes >> 20) } else { format!("{:.1} GB", bytes as f64 / GIB as f64) }
}

/// Free physical RAM and free commit a job never goes below.
pub const RAM_FLOOR: u64 = 4 * GIB;

/// How far under the current OS VRAM budget a job's use must stay.
pub const BUDGET_MARGIN: u64 = 256 << 20;

const POLL: Duration = Duration::from_millis(2);

/// See the module docs. Dropping it stops the sampler.
pub struct MemoryGuard {
    shared: Arc<Shared>,
    sampler: Option<JoinHandle<()>>,
    /// The VRAM limit of a GPU job, bytes.
    pub vram_limit: Option<u64>,
}

struct Shared {
    run: RunOptions,
    /// Ends the sampler (the guard is dropped).
    stop: AtomicBool,
    tripped: AtomicBool,
    /// A [`Stopper`] stopped the job.
    cancelled: AtomicBool,
    reason: Mutex<Option<String>>,
    /// Highest VRAM use since the last [`MemoryGuard::take_vram_peak`].
    vram_peak: AtomicU64,
    /// Highest process private commit since the last [`MemoryGuard::take_commit_peak`].
    commit_peak: AtomicU64,
}

impl Shared {
    fn trip(&self, reason: String) {
        let mut r = self.reason.lock().unwrap_or_else(|e| e.into_inner());
        if r.is_none() {
            *r = Some(reason);
            self.tripped.store(true, Ordering::SeqCst);
            // Stops the in-flight run at its next node; later runs with these
            // options fail at once.
            let _ = self.run.terminate();
        }
    }
}

/// What the sampler reads; opened on the thread that uses it (DXGI COM
/// pointers stay on their thread).
struct Probe {
    #[cfg(any(windows, target_os = "linux"))]
    gpu: Option<(crate::gpu::Gpu, u64)>,
    /// The adapter's reset sentinel: a reset terminates the in-flight run at
    /// once, and the session's own check after it (or before the next run)
    /// records the lost device. The guard does not trip on it, so the job
    /// reaches that check instead of stopping before it.
    #[cfg(windows)]
    sentinel: Option<Arc<crate::gpu::Sentinel>>,
    /// The sentinel saw a reset (the run was terminated).
    #[cfg(windows)]
    reset: std::cell::Cell<bool>,
}

impl Probe {
    fn open(vram: Option<(u32, u64)>) -> Result<Self> {
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = vram;
        Ok(Self {
            #[cfg(any(windows, target_os = "linux"))]
            gpu: vram.map(|(adapter, limit)| crate::gpu::Gpu::open(adapter).map(|g| (g, limit))).transpose()?,
            #[cfg(windows)]
            sentinel: vram.map(|(adapter, _)| crate::gpu::sentinel(adapter)).transpose()?,
            #[cfg(windows)]
            reset: std::cell::Cell::new(false),
        })
    }

    fn sample(&self, shared: &Shared) {
        #[cfg(windows)]
        if !self.reset.get() && self.sentinel.as_ref().is_some_and(|s| crate::safety::ResetWatch::removed_reason(&**s) < 0) {
            self.reset.set(true);
            let _ = shared.run.terminate();
        }
        #[cfg(any(windows, target_os = "linux"))]
        if let Some((gpu, limit)) = &self.gpu
            && let Ok(s) = gpu.state()
        {
            shared.vram_peak.fetch_max(s.usage, Ordering::Relaxed);
            if s.usage > *limit {
                shared.trip(format!(
                    "VRAM use reached {}, over the {} limit (OS budget minus the headroom, or your cap)",
                    gib(s.usage),
                    gib(*limit)
                ));
            } else if s.usage.saturating_add(BUDGET_MARGIN) > s.budget {
                shared.trip(format!(
                    "the OS VRAM budget fell to {} (other programs took VRAM), within {} of this job's {}",
                    gib(s.budget),
                    gib(BUDGET_MARGIN),
                    gib(s.usage)
                ));
            }
        }
        if let Some(c) = process_commit() {
            shared.commit_peak.fetch_max(c, Ordering::Relaxed);
        }
        if let Some((phys, commit)) = free_ram()
            && phys.min(commit) < RAM_FLOOR
        {
            shared.trip(format!("free RAM {} / free commit {} fell under the {} floor", gib(phys), gib(commit), gib(RAM_FLOOR)));
        }
    }
}

/// The error of [`MemoryGuard::check`] once the guard tripped: memory ran short.
#[derive(Debug)]
pub struct Tripped(String);

impl std::fmt::Display for Tripped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "stopped to protect memory: {}; use a smaller segment size, a lower-memory setting or another backend", self.0)
    }
}

impl std::error::Error for Tripped {}

/// The error of [`MemoryGuard::check`] once a [`Stopper`] stopped the job.
#[derive(Debug)]
pub struct Stopped;

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Stopped {}

/// Stops a guarded job from any thread (see [`MemoryGuard::stopper`]).
#[derive(Clone)]
pub struct Stopper(Arc<Shared>);

impl Stopper {
    /// Terminates the in-flight ONNX Runtime run (it ends at its next node);
    /// later runs with the guard's options fail at once and
    /// [`MemoryGuard::check`] fails with [`Stopped`] (a trip still wins).
    pub fn stop(&self) {
        // Under the reason lock, like a trip, so the two never interleave.
        let _r = self.0.reason.lock().unwrap_or_else(|e| e.into_inner());
        self.0.cancelled.store(true, Ordering::SeqCst);
        let _ = self.0.run.terminate();
    }
}

impl Shared {
    fn check(&self) -> Result<()> {
        if self.tripped.load(Ordering::SeqCst) {
            let reason = self.reason.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
            return Err(Tripped(reason).into());
        }
        if self.cancelled.load(Ordering::SeqCst) {
            return Err(Stopped.into());
        }
        Ok(())
    }
}

impl MemoryGuard {
    /// Starts guarding. `vram`: the adapter (DXGI index) and VRAM limit of a
    /// GPU job. Fails at once if memory is already past a limit, so a job
    /// never starts without its margins.
    pub fn start(vram: Option<(u32, u64)>) -> Result<Self> {
        let shared = Arc::new(Shared {
            run: RunOptions::new().context("creating ONNX Runtime run options")?,
            stop: AtomicBool::new(false),
            tripped: AtomicBool::new(false),
            reason: Mutex::new(None),
            cancelled: AtomicBool::new(false),
            vram_peak: AtomicU64::new(0),
            commit_peak: AtomicU64::new(0),
        });
        Probe::open(vram)?.sample(&shared);
        shared.check().context("not enough free memory to start")?;
        let sampler = {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("memory-guard".into())
                .spawn(move || {
                    let Ok(probe) = Probe::open(vram) else {
                        shared.trip("the memory guard could not open the GPU".into());
                        return;
                    };
                    while !shared.stop.load(Ordering::Relaxed) {
                        probe.sample(&shared);
                        std::thread::sleep(POLL);
                    }
                })
                .context("starting the memory guard")?
        };
        Ok(Self { shared, sampler: Some(sampler), vram_limit: vram.map(|(_, l)| l) })
    }

    /// Run options for every ONNX Runtime call of the job.
    pub fn run_options(&self) -> &RunOptions {
        &self.shared.run
    }

    /// A handle that stops this job from another thread.
    pub fn stopper(&self) -> Stopper {
        Stopper(self.shared.clone())
    }

    /// Fails once the guard has tripped ([`Tripped`], with the reason) or a
    /// [`Stopper`] stopped the job ([`Stopped`]).
    pub fn check(&self) -> Result<()> {
        self.shared.check()
    }

    /// `err`, or the guard's error when the guard caused it (a terminated run).
    /// A lost device ([`crate::safety::DeviceLost`]) stays: it carries the
    /// recorded fault, and the guard terminates runs on an adapter reset too.
    pub fn explain(&self, err: anyhow::Error) -> anyhow::Error {
        if err.is::<crate::safety::DeviceLost>() {
            return err;
        }
        self.check().err().unwrap_or(err)
    }

    /// Highest VRAM use since the last call (or the start); the next window
    /// starts from `current`.
    pub fn take_vram_peak(&self, current: u64) -> u64 {
        self.shared.vram_peak.swap(current, Ordering::Relaxed).max(current)
    }

    /// Highest process private commit ([`process_commit`]) since the last call
    /// (or the start); the next window starts from `current`. Sampled every
    /// 2 ms, so a spike shorter than that can be missed.
    pub fn take_commit_peak(&self, current: u64) -> u64 {
        self.shared.commit_peak.swap(current, Ordering::Relaxed).max(current)
    }
}

impl Drop for MemoryGuard {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.sampler.take() {
            let _ = t.join();
        }
    }
}

/// Free memory a job can plan with: the smaller of free physical RAM and free
/// commit, bytes (`None` where the platform has no reading).
pub fn free_memory() -> Option<u64> {
    free_ram().map(|(phys, commit)| phys.min(commit))
}

/// Free physical RAM and free commit, bytes.
#[cfg(windows)]
fn free_ram() -> Option<(u64, u64)> {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut s = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `s` is a valid, sized MEMORYSTATUSEX for the duration of the call.
    unsafe { GlobalMemoryStatusEx(&mut s) }.ok()?;
    Some((s.ullAvailPhys, s.ullAvailPageFile))
}

/// The process's private commit, bytes: memory it allocated that RAM or the
/// page file must back (Windows `PrivateUsage`). `None` where the platform
/// has no reading.
#[cfg(windows)]
pub fn process_commit() -> Option<u64> {
    use windows::Win32::System::{
        ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX},
        Threading::GetCurrentProcess,
    };
    let mut c = PROCESS_MEMORY_COUNTERS_EX { cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32, ..Default::default() };
    // SAFETY: `c` is a valid, sized PROCESS_MEMORY_COUNTERS_EX (which starts with
    // PROCESS_MEMORY_COUNTERS) for the duration of the call; the pseudo handle needs no closing.
    if !unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast::<PROCESS_MEMORY_COUNTERS>(), c.cb) }.as_bool() {
        return None;
    }
    Some(c.PrivateUsage as u64)
}

/// Linux has no private-commit counter; resident plus swapped-out memory
/// (`VmRSS + VmSwap` in /proc/self/status) approximates it. It misses
/// allocated pages never touched, which overcommit leaves unbacked anyway.
#[cfg(target_os = "linux")]
pub fn process_commit() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    Some(proc_kb(&text, "VmRSS:")? + proc_kb(&text, "VmSwap:").unwrap_or(0))
}

/// Bytes of a `Key:  N kB` line of a /proc file.
#[cfg(target_os = "linux")]
fn proc_kb(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with(key))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|v| v * 1024)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn process_commit() -> Option<u64> {
    None
}

/// Free memory from /proc/meminfo: `MemAvailable`, and commit headroom
/// `CommitLimit - Committed_AS`.
#[cfg(target_os = "linux")]
fn free_ram() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let available = proc_kb(&text, "MemAvailable:")?;
    let commit = proc_kb(&text, "CommitLimit:")?.saturating_sub(proc_kb(&text, "Committed_AS:")?);
    // Linux overcommits by default; only an enforced limit (mode 2) bounds commit.
    let enforced = std::fs::read_to_string("/proc/sys/vm/overcommit_memory").is_ok_and(|m| m.trim() == "2");
    Some((available, if enforced { commit } else { available }))
}

/// Free memory from the Mach host statistics: free plus inactive pages (what the kernel can hand out without
/// swapping). macOS has no commit limit, so the same figure serves as both.
#[cfg(target_os = "macos")]
fn free_ram() -> Option<(u64, u64)> {
    use std::sync::LazyLock;

    const HOST_VM_INFO64: i32 = 4;
    /// `vm_statistics64` is 152 bytes, 8-aligned; it starts with the 32-bit `free_count`, `active_count`,
    /// `inactive_count`, `wire_count`.
    const WORDS: usize = 19;
    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, size: *mut usize) -> i32;
        fn host_statistics64(host: u32, flavor: i32, info: *mut u64, count: *mut u32) -> i32;
    }
    /// Host port and page size; `mach_host_self` hands out a port right per call, so it is taken once.
    static HOST: LazyLock<Option<(u32, u64)>> = LazyLock::new(|| {
        let mut page = 0usize;
        // SAFETY: plain Mach calls; `page` is a valid out pointer.
        let host = unsafe { mach_host_self() };
        (unsafe { host_page_size(host, &mut page) } == 0).then_some((host, page as u64))
    });
    let (host, page) = (*HOST)?;
    let mut info = [0u64; WORDS];
    let mut count = (WORDS * 2) as u32; // in 32-bit words
    // SAFETY: `info` holds `count` 32-bit words, 8-aligned as `vm_statistics64` requires.
    if unsafe { host_statistics64(host, HOST_VM_INFO64, info.as_mut_ptr(), &mut count) } != 0 {
        return None;
    }
    let free_count = info[0] & 0xffff_ffff;
    let inactive_count = info[1] & 0xffff_ffff;
    let free = (free_count + inactive_count) * page;
    Some((free, free))
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn free_ram() -> Option<(u64, u64)> {
    None
}
