//! ONNX Runtime bootstrap. A session runs on exactly the [`Backend`] it was
//! asked for: a missing device or an operator the backend cannot run fails the
//! load. Nothing is silently moved to the CPU. GPU sessions pass the
//! [`crate::safety`] gate and run through [`Model`].

use std::{
    fmt,
    ops::Deref,
    path::{Path, PathBuf},
    str::FromStr,
};

use anyhow::{Context, Result, anyhow, bail};
use ort::{
    environment::Environment,
    ep,
    memory::MemoryInfo,
    session::{IoBinding, RunOptions, Session, SessionInputs, SessionOutputs},
};
use serde::{Deserialize, Serialize};

use crate::safety::{Device, Safety, Watch};

use ort::session::builder::GraphOptimizationLevel;

/// Execution provider for a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// DirectML (D3D12). Windows only; the fastest GPU path there.
    Directml,
    /// WebGPU through Dawn (the ONNX Runtime plugin EP): D3D12 on Windows,
    /// Vulkan on Linux, Metal on macOS.
    Webgpu,
    /// ONNX Runtime's CPU kernels; thread count from [`SessionConfig::cpu_threads`].
    Cpu,
}

impl Backend {
    pub const ALL: [Backend; 3] = [Backend::Directml, Backend::Webgpu, Backend::Cpu];

    pub fn id(self) -> &'static str {
        match self {
            Backend::Directml => "directml",
            Backend::Webgpu => "webgpu",
            Backend::Cpu => "cpu",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Backend::Directml => "DirectML",
            Backend::Webgpu => "WebGPU",
            Backend::Cpu => "CPU",
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for Backend {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Backend::ALL
            .into_iter()
            .find(|b| b.id().eq_ignore_ascii_case(s))
            .ok_or_else(|| anyhow!("unknown backend {s:?}; expected directml, webgpu or cpu"))
    }
}

/// How one session is built. Resource knobs that ONNX Runtime owns live here.
#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub backend: Backend,
    /// DXGI adapter index for DirectML (`device_id`), Dawn adapter index for WebGPU.
    pub adapter: u32,
    /// Intra-op threads for the CPU backend.
    pub cpu_threads: usize,
    /// DirectML only: fuse the graph into one compiled operator. Faster, but
    /// keeps more intermediate buffers alive; some exports only run one way.
    pub dml_graph_fusion: bool,
    /// WebGPU on Windows only: Dawn runs on Vulkan instead of Direct3D 12
    /// (~10% faster on a large transformer). Needs a Vulkan driver, loads the machine's
    /// implicit Vulkan layers (overlays) into the process, and is refused with
    /// several GPUs: Dawn numbers Vulkan adapters in Vulkan's order, and the
    /// memory guard must watch the adapter the session runs on.
    pub webgpu_vulkan: bool,
    /// Pins symbolic input dimensions (e.g. `batch`) so GPU EPs can plan
    /// static buffers; one ONNX file then serves several segment/batch sizes.
    pub dimension_overrides: Vec<(String, i64)>,
    /// GPU backends only: directory for ONNX Runtime's optimized copy of each
    /// graph (see [`Runtime::session`]). `None` optimizes the graph at every load.
    pub optimized_cache: Option<PathBuf>,
    /// The GPU safety gate ([`crate::safety`]); GPU sessions fail without it.
    pub safety: Option<Safety>,
}

impl SessionConfig {
    pub fn new(backend: Backend) -> Self {
        Self {
            backend,
            adapter: 0,
            cpu_threads: default_cpu_threads(),
            dml_graph_fusion: true,
            webgpu_vulkan: false,
            dimension_overrides: Vec::new(),
            optimized_cache: None,
            safety: None,
        }
    }
}

/// A loaded session. Metadata through `Deref`; runs only through
/// [`Model::run`] and [`Model::run_binding`], which on a GPU backend keep the
/// [`crate::safety`] ledger: a first run that ends records a proof, a lost
/// device records a fault and locks GPU work ([`crate::safety::DeviceLost`]).
pub struct Model {
    session: Session,
    /// `None` on the CPU backend. Boxed: callers keep models in enums.
    watch: Option<Box<Watch>>,
}

impl Deref for Model {
    type Target = Session;

    fn deref(&self) -> &Session {
        &self.session
    }
}

impl Model {
    /// `Session::run_with_options`, gated.
    pub fn run<'r, 's: 'r, 'i, 'v: 'i, const N: usize>(
        &'s mut self,
        inputs: impl Into<SessionInputs<'i, 'v, N>>,
        options: &'r RunOptions,
    ) -> Result<SessionOutputs<'r>> {
        let Model { session, watch } = self;
        match watch {
            None => Ok(session.run_with_options(inputs, options)?),
            Some(w) => {
                w.before()?;
                w.after(session.run_with_options(inputs, options))
            }
        }
    }

    /// `Session::run_binding_with_options`, gated.
    pub fn run_binding<'b, 's: 'b>(&'s mut self, binding: &'b IoBinding, options: &RunOptions) -> Result<SessionOutputs<'b>> {
        let Model { session, watch } = self;
        match watch {
            None => Ok(session.run_binding_with_options(binding, options)?),
            Some(w) => {
                w.before()?;
                w.after(session.run_binding_with_options(binding, options))
            }
        }
    }

    /// Set when no proof of this graph on this backend comes from this GPU's
    /// vendor (e.g. "proven on DirectML only on NVIDIA GeForce RTX 3060").
    pub fn advisory(&self) -> Option<&str> {
        self.watch.as_ref().and_then(|w| w.advisory.as_deref())
    }
}

/// The reset watch of a GPU session on `cfg`'s adapter: the process's
/// Direct3D 12 sentinel of that DXGI adapter (DirectML's device; WebGPU's
/// Direct3D 12 and single-GPU Vulkan paths run on the same adapter).
#[cfg(windows)]
fn reset_watch(cfg: &SessionConfig) -> Result<Option<std::sync::Arc<dyn crate::safety::ResetWatch>>> {
    let sentinel: std::sync::Arc<dyn crate::safety::ResetWatch> = crate::gpu::sentinel(cfg.adapter)?;
    Ok(Some(sentinel))
}

/// No reset watch outside Windows: Vulkan and Metal have no cross-process
/// device-removed query; a lost device is caught only when the backend reports it.
#[cfg(not(windows))]
fn reset_watch(_cfg: &SessionConfig) -> Result<Option<std::sync::Arc<dyn crate::safety::ResetWatch>>> {
    Ok(None)
}

/// Logical cores available to this process.
pub fn default_cpu_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

#[cfg(windows)]
mod lib_names {
    pub const ORT: &str = "onnxruntime.dll";
    pub const WEBGPU_EP: &str = "onnxruntime_providers_webgpu.dll";
}
#[cfg(target_os = "linux")]
mod lib_names {
    pub const ORT: &str = "libonnxruntime.so";
    pub const WEBGPU_EP: &str = "libonnxruntime_providers_webgpu.so";
}
#[cfg(target_os = "macos")]
mod lib_names {
    pub const ORT: &str = "libonnxruntime.dylib";
    pub const WEBGPU_EP: &str = "libonnxruntime_providers_webgpu.dylib";
}

const WEBGPU_EP_NAME: &str = "WebGpuExecutionProvider";

/// An execution-provider device ONNX Runtime discovered.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EpDevice {
    pub ep: String,
    pub vendor: String,
    pub kind: String,
    pub device_id: u32,
}

/// Sets `ORT_DISABLE_TELEMETRY=1` on Linux to prevent the WebGPU plugin EP's
/// teardown telemetry upload from stalling process exit.
///
/// # Safety
/// Must be called at the start of `main` before spawning any threads (POSIX
/// `setenv` is not thread-safe).
#[cfg(target_os = "linux")]
pub unsafe fn disable_telemetry() {
    unsafe { std::env::set_var("ORT_DISABLE_TELEMETRY", "1") };
}
/// The process-wide ONNX Runtime environment. ONNX Runtime allows one per
/// process; create it once and share it.
pub struct Runtime {
    env: Environment,
    dir: PathBuf,
}

impl Runtime {
    /// Loads ONNX Runtime and the WebGPU plugin EP from `dir`, with
    /// telemetry off.
    ///
    /// The WebGPU plugin EP carries ONNX Runtime's 1DS telemetry client: it
    /// queues events in a SQLite file under
    /// `%LOCALAPPDATA%\Microsoft\DeveloperTools\.onnxruntime`, keeps a device
    /// ID in `HKCU\SOFTWARE\Microsoft\DeveloperTools\.onnxruntime` and
    /// uploads at teardown. A process whose exit-time upload is still in
    /// flight cannot finish terminating: a TCP socket stays bound, the last
    /// (thread-pool) thread waits in the kernel and `taskkill` fails until a
    /// reboot. `ORT_DISABLE_TELEMETRY` turns that client off; core ONNX
    /// Runtime's ETW events are switched off as well.
    pub fn new(dir: &Path) -> Result<Self> {
        #[cfg(windows)]
        // SAFETY: Windows guards the process environment block itself
        // (SetEnvironmentVariableW), so setting a variable while other threads
        // read the environment is sound.
        unsafe {
            std::env::set_var("ORT_DISABLE_TELEMETRY", "1")
        };
        let ort_lib = dir.join(lib_names::ORT);
        let env = ort::init_from(&ort_lib)
            .with_context(|| format!("loading {}", ort_lib.display()))?
            .with_name("yojin")
            .with_telemetry(false)
            .build()
            .map_err(|e| anyhow!("creating ONNX Runtime environment: {e}"))?;
        let webgpu = dir.join(lib_names::WEBGPU_EP);
        env.register_ep_library("webgpu", &webgpu)
            .map_err(|e| anyhow!("registering the WebGPU execution provider {}: {e}", webgpu.display()))?;
        Ok(Self { env, dir: dir.to_owned() })
    }

    /// Loads the runtime libraries staged next to the running executable.
    pub fn beside_exe() -> Result<Self> {
        Self::new(&runtime_dir()?)
    }

    /// Directory the runtime libraries were loaded from.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn devices(&self) -> Vec<EpDevice> {
        self.env
            .devices()
            .map(|d| {
                let hw = d.hardware_device();
                EpDevice {
                    ep: d.ep().unwrap_or("?").to_owned(),
                    vendor: hw.vendor().unwrap_or("?").to_owned(),
                    kind: format!("{:?}", hw.ty()),
                    device_id: hw.id(),
                }
            })
            .collect()
    }

    /// Device memory for tensors one session writes and a later session on
    /// the same backend reads without a trip through host memory (bind an
    /// output there with `IoBinding::bind_output_to_device`, feed the value to
    /// the next session). WebGPU only: every WebGPU session shares the EP's
    /// device, so its buffers are valid in any of them. `None` on DirectML and
    /// CPU.
    pub fn device_memory(&self, backend: Backend) -> Option<MemoryInfo<'static>> {
        match backend {
            Backend::Webgpu => {
                self.env.devices().find(|d| d.ep().is_ok_and(|ep| ep == WEBGPU_EP_NAME)).map(|d| d.memory_info(false).to_owned())
            }
            Backend::Directml | Backend::Cpu => None,
        }
    }

    /// Builds a session for `model` on `cfg.backend`.
    ///
    /// With [`SessionConfig::optimized_cache`] on a GPU backend, the first load
    /// also saves ONNX Runtime's optimized graph into the cache (weights in a
    /// side `.data` file) and later loads read that copy with graph
    /// optimization off. The copy is the graph ONNX Runtime would build anyway,
    /// so outputs stay bit-identical; loads skip the graph transformers, which
    /// dominate GPU load time on large exports (a 0.6 GB transformer on
    /// DirectML 7.6 to 4.4 s, a 517-step GRU on WebGPU 34 to 12.6 s). An entry is keyed by the model
    /// file (folder name, size, mtime), the runtime libraries, the adapter and
    /// every session option that changes the optimized graph; a changed input
    /// gets a new entry. The CPU backend ignores the cache: its optimized
    /// graphs carry CPU-specific layouts.
    ///
    /// GPU backends pass [`SessionConfig::safety`]'s gate first: a lockout
    /// fails with [`crate::safety::GpuLockout`], a graph no proof admits with
    /// [`crate::safety::Unproven`] (unless the policy is `Prove`). A device
    /// lost during the load (reported, or an adapter reset the session's
    /// [`crate::safety::ResetWatch`] sees) is recorded like one lost during a run.
    pub fn session(&self, model: &Path, cfg: &SessionConfig) -> Result<Model> {
        let what = || format!("loading {} on {}", model.display(), cfg.backend);
        let mut watch = match cfg.backend {
            Backend::Cpu => None,
            Backend::Directml | Backend::Webgpu => {
                Some(Box::new(Watch::gate(model, cfg, self.device(cfg)?, reset_watch(cfg)?).with_context(what)?))
            }
        };
        match self.build_session(model, cfg) {
            Ok(session) => {
                if let Some(w) = &mut watch {
                    w.check_reset("during the load").with_context(what)?;
                }
                Ok(Model { session, watch })
            }
            Err(e) => match &mut watch {
                Some(w) if crate::safety::is_device_lost(&e) => Err(w.lost(e).context(what())),
                Some(w) => {
                    w.check_reset("during the load").with_context(|| format!("{}: {e}", what()))?;
                    Err(anyhow!("{}: {e}", what()))
                }
                None => Err(anyhow!("{}: {e}", what())),
            },
        }
    }

    /// The GPU `cfg` runs on (what a proof records).
    #[cfg(any(windows, target_os = "linux"))]
    pub fn device(&self, cfg: &SessionConfig) -> Result<Device> {
        Device::of(cfg)
    }

    /// The GPU `cfg` runs on: the WebGPU EP's device `cfg.adapter` as ONNX
    /// Runtime describes it (no driver version).
    #[cfg_attr(any(windows, target_os = "linux"), allow(dead_code))]
    fn ep_device(&self, cfg: &SessionConfig) -> Result<Device> {
        use ort::AsPointer;
        let d = self
            .env
            .devices()
            .filter(|d| d.ep().is_ok_and(|ep| ep == WEBGPU_EP_NAME))
            .nth(cfg.adapter as usize)
            .with_context(|| format!("no WebGPU device {}", cfg.adapter))?;
        let hw = d.hardware_device();
        // SAFETY: `hw` is a live device of the environment.
        let vendor_id = unsafe { (ort::api().HardwareDevice_VendorId)(hw.ptr()) };
        Ok(Device { vendor_id, adapter: format!("{} {:04x}", hw.vendor().unwrap_or("?"), hw.id()), driver: String::new() })
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    pub fn device(&self, cfg: &SessionConfig) -> Result<Device> {
        self.ep_device(cfg)
    }

    /// Builds one session per `(model, config)` on up to `threads` threads and
    /// returns them in input order. Session creation is mostly single-threaded
    /// CPU work inside ONNX Runtime (graph partitioning, kernel creation, the
    /// DirectML compiler), so a staged model loads several sessions at once:
    /// ten WebGPU stages of one model 10.3 to 3.8 s, three DirectML sessions
    /// 9.9 to 7.2 s; the sessions are the same as built one by one. Fused
    /// DirectML sessions still initialize one at a time ([`Self::session`]).
    /// `check` runs after every session (pass the memory guard's check); its
    /// first error or the first load error stops the loads not yet started
    /// and is returned, the earliest model's error first.
    pub fn sessions(
        &self,
        models: &[(PathBuf, SessionConfig)],
        threads: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<Model>> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
        let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
        let worker = || {
            let mut built = Vec::new();
            while !failed.load(Relaxed) {
                let i = next.fetch_add(1, Relaxed);
                let Some((model, cfg)) = models.get(i) else { break };
                let session = self.session(model, cfg).and_then(|s| check().map(|()| s));
                failed.fetch_or(session.is_err(), Relaxed);
                built.push((i, session));
            }
            built
        };
        let built: Vec<(usize, Result<Model>)> = std::thread::scope(|s| {
            let workers: Vec<_> = (0..threads.clamp(1, models.len().max(1))).map(|_| s.spawn(worker)).collect();
            workers.into_iter().flat_map(|w| w.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
        });
        let mut slots: Vec<Option<Model>> = models.iter().map(|_| None).collect();
        let mut error: Option<(usize, anyhow::Error)> = None;
        for (i, session) in built {
            match session {
                Ok(s) => slots[i] = Some(s),
                Err(e) if error.as_ref().is_none_or(|(j, _)| i < *j) => error = Some((i, e)),
                Err(_) => {}
            }
        }
        if let Some((_, e)) = error {
            return Err(e);
        }
        Ok(slots.into_iter().map(|s| s.expect("every model was loaded")).collect())
    }

    /// The cache entry for `model` under `cfg`: `<dir>/<stem>-<key>.onnx`.
    fn cache_entry(&self, dir: &Path, model: &Path, cfg: &SessionConfig) -> Result<PathBuf> {
        let mut key = Fnv::default();
        let mut file = |path: &Path| -> Result<()> {
            let meta = std::fs::metadata(path).with_context(|| path.display().to_string())?;
            let mtime = meta.modified()?.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            key.write(&meta.len().to_le_bytes());
            key.write(&mtime.as_nanos().to_le_bytes());
            Ok(())
        };
        file(model)?;
        file(&self.dir.join(lib_names::ORT))?;
        file(&self.dir.join(lib_names::WEBGPU_EP))?;
        // The export folder's name (often a hash) tells apart
        // same-named graphs; the rest of the path may move with a portable install.
        key.write(model.parent().and_then(Path::file_name).unwrap_or_default().as_encoded_bytes());
        key.write(ort::info().as_bytes());
        key.write(cfg.backend.id().as_bytes());
        key.write(&cfg.adapter.to_le_bytes());
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(a) = crate::gpu::adapters()?.into_iter().find(|a| a.index == cfg.adapter) {
            key.write(a.name.as_bytes());
        }
        key.write(&[u8::from(cfg.dml_graph_fusion), u8::from(cfg.webgpu_vulkan)]);
        let mut overrides = cfg.dimension_overrides.clone();
        overrides.sort();
        for (name, size) in &overrides {
            key.write(name.as_bytes());
            key.write(&size.to_le_bytes());
        }
        let stem = model.file_stem().context("model path has no file name")?.to_string_lossy();
        Ok(dir.join(format!("{stem}-{:016x}.onnx", key.0)))
    }

    fn build_session(&self, model: &Path, cfg: &SessionConfig) -> Result<Session, String> {
        fn e(err: impl fmt::Display) -> String {
            err.to_string()
        }
        let cache = match (&cfg.optimized_cache, cfg.backend) {
            (Some(dir), Backend::Directml | Backend::Webgpu) => Some(self.cache_entry(dir, model, cfg).map_err(e)?),
            _ => None,
        };
        let cached = cache.as_ref().filter(|c| c.is_file());
        let level = if cached.is_some() { GraphOptimizationLevel::Disable } else { GraphOptimizationLevel::All };
        let mut b = Session::builder(&self.env).map_err(e)?.with_optimization_level(level).map_err(e)?;
        for (name, size) in &cfg.dimension_overrides {
            b = b.with_dimension_override(name, *size).map_err(e)?;
        }
        // A new entry is written into a private folder and moved into the
        // cache only after the session built, so the cache never holds a
        // partial graph.
        let staging = match (&cache, cached) {
            (Some(entry), None) => {
                let name = entry.file_name().unwrap_or_default().to_string_lossy().into_owned();
                static STAGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let n = STAGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let staging = entry.with_extension(format!("tmp{}-{n}", std::process::id()));
                std::fs::create_dir_all(&staging).map_err(|err| format!("creating {}: {err}", staging.display()))?;
                b = b
                    .with_optimized_model_path(staging.join(&name))
                    .map_err(e)?
                    .with_config_entry("session.optimized_model_external_initializers_file_name", format!("{name}.data"))
                    .map_err(e)?
                    .with_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
                    .map_err(e)?;
                Some((staging, name))
            }
            _ => None,
        };
        let mut b = match cfg.backend {
            #[cfg(windows)]
            Backend::Directml => b
                .with_config_entry("ep.dml.disable_graph_fusion", if cfg.dml_graph_fusion { "0" } else { "1" })
                .map_err(e)?
                .with_disable_cpu_fallback()
                .map_err(e)?
                // DirectML requires sequential execution without memory patterns.
                .with_memory_pattern(false)
                .map_err(e)?
                .with_parallel_execution(false)
                .map_err(e)?
                .with_execution_providers([ep::DirectML::default().with_device_id(cfg.adapter as i32).build().error_on_failure()])
                .map_err(e)?,
            #[cfg(not(windows))]
            Backend::Directml => return Err("DirectML is only available on Windows".into()),
            Backend::Webgpu => {
                // Plugin EPs attach through the device API.
                let devices: Vec<_> = self.env.devices().filter(|d| d.ep().is_ok_and(|ep| ep == WEBGPU_EP_NAME)).collect();
                if devices.is_empty() {
                    return Err("no WebGPU device found".into());
                }
                let mut options = vec![(format!("{WEBGPU_EP_NAME}.adapterIndex"), cfg.adapter.to_string())];
                #[cfg(windows)]
                if cfg.webgpu_vulkan {
                    let gpus = crate::gpu::adapters().map_err(e)?.iter().filter(|a| !a.software).count();
                    if gpus > 1 {
                        return Err(format!(
                            "WebGPU on Vulkan is not available with {gpus} GPUs: the Vulkan adapter order is not tied to the adapter the memory guard watches; use Direct3D 12"
                        ));
                    }
                    options.push((format!("{WEBGPU_EP_NAME}.dawnBackendType"), "Vulkan".to_owned()));
                }
                // EP buffer caching stays at its default (bucketed reuse): staged
                // graphs with intermediates under 128 MB fit its buckets and peak
                // lowest that way (BS-Roformer: 3.0 GB vs 3.2-4.7 GB with the
                // other cache modes, measured).
                b.with_disable_cpu_fallback()
                    .map_err(e)?
                    .with_memory_pattern(false)
                    .map_err(e)?
                    .with_devices(devices, Some(&options))
                    .map_err(e)?
            }
            // No spin-waiting: idle workers sleep instead of burning cores. With
            // spinning on and one worker per logical core, any other busy
            // thread (Dawn's, the DSP pool's) stalls the run for seconds.
            Backend::Cpu => b
                .with_intra_threads(cfg.cpu_threads)
                .map_err(e)?
                .with_inter_threads(1)
                .map_err(e)?
                .with_intra_op_spinning(false)
                .map_err(e)?,
        };
        // DirectML's graph fusion is not safe to initialize from two threads at once: concurrent fused
        // sessions fail in DmlGraphFusionHelper (80070057 / 8000FFFF; HTDemucs' stages 6 of 10 loads,
        // 0 of 10 one at a time or unfused). Fused DirectML sessions initialize one at a time.
        static DML_FUSION: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let fusing = (cfg.backend == Backend::Directml && cfg.dml_graph_fusion)
            .then(|| DML_FUSION.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let session = b.commit_from_file(cached.map_or(model, PathBuf::as_path)).map_err(e);
        drop(fusing);
        if let (Some((staging, name)), Some(entry)) = (staging, &cache) {
            if session.is_err() {
                // The load error is the one to report; the folder holds nothing worth keeping.
                let _ = std::fs::remove_dir_all(&staging);
                return session;
            }
            publish(&staging, &name, entry)
                .and_then(|()| std::fs::remove_dir(&staging))
                .map_err(|err| format!("caching the optimized graph as {}: {err}", entry.display()))?;
        }
        session
    }
}

/// Moves a staged optimized graph and its weights file (when ONNX Runtime
/// wrote one) into the cache; the graph goes last, so its presence marks a
/// complete entry.
fn publish(staging: &Path, name: &str, entry: &Path) -> std::io::Result<()> {
    let data = format!("{name}.data");
    if staging.join(&data).is_file() {
        std::fs::rename(staging.join(&data), entry.with_file_name(&data))?;
    }
    std::fs::rename(staging.join(name), entry)
}

/// 64-bit FNV-1a: a cache key that stays the same across builds and toolchains.
struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    /// Hashes `bytes` followed by a separator, so field boundaries count.
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes.iter().chain(&[0xff]) {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// Directory holding the runtime libraries: the executable's directory, or
/// its parent for cargo test/bench binaries, which live in `target/<profile>/deps`.
fn runtime_dir() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locating executable")?;
    let dir = exe.parent().context("executable has no parent dir")?;
    let dir = if dir.file_name().is_some_and(|n| n == "deps") { dir.parent().unwrap_or(dir) } else { dir };
    if !dir.join(lib_names::ORT).exists() {
        bail!("{} not found in {}", lib_names::ORT, dir.display());
    }
    Ok(dir.to_owned())
}
