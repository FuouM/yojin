//! GPU safety: a GPU backend runs only graphs that already ran on it.
//!
//! Some graphs hang or crash the GPU driver (a TDR: DirectML's
//! `DXGI_ERROR_DEVICE_HUNG`), and on some machines a hang lasts until a
//! reboot. Nothing outside the driver predicts one, so:
//!
//! - A [`Proof`] records that a graph (the sha256 of its `.onnx` file) ran to
//!   the end on a backend, with the adapter, driver and session settings it
//!   ran with. A proof from any machine admits the graph on that backend
//!   everywhere; without one from this machine's GPU vendor the session
//!   carries an advisory note ([`crate::runtime::Model::advisory`]).
//! - An unproven graph loads on a GPU backend only under [`Policy::Prove`].
//!   Until its first run ends, the [`Ledger`] holds a pending record; a pending
//!   record whose process ended is a fault.
//! - The first fault (a lost device, or a process that ended during a first
//!   run) locks all GPU work ([`GpuLockout`]) until a person clears it
//!   ([`Ledger::clear`]). A device lost in this process also stops this
//!   process's GPU work for good: its device is gone.
//! - A device can be lost without the backend reporting it: ONNX Runtime may
//!   return outputs from a run during which the driver reset the adapter (a
//!   TDR). On Windows each GPU session therefore watches its adapter through a
//!   [`ResetWatch`] (a Direct3D 12 device, [`crate::gpu::Sentinel`]) before
//!   and after every load and run; a reset is a lost device, whatever the run
//!   returned, and the run records no proof.
//!
//! The ledger is one JSON file the app chooses; processes share it under a
//! lock file (`<ledger>.lock`) and replace it whole (temp file + rename).

use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, OpenOptions},
    io::{ErrorKind, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::runtime::{Backend, SessionConfig};

/// Whether a GPU session may load a graph no proof admits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Policy {
    /// Unproven graphs fail with [`Unproven`].
    #[default]
    Proven,
    /// Unproven graphs load; the first run that ends records a proof. The
    /// caller accepts that this run may hang the GPU.
    Prove,
}

/// The gate settings of GPU sessions ([`SessionConfig::safety`]).
#[derive(Debug, Clone)]
pub struct Safety {
    pub ledger: Ledger,
    pub policy: Policy,
    /// Proofs the app ships with its graphs (e.g. a file beside them).
    pub shipped: Arc<[Proof]>,
}

impl Safety {
    pub fn new(ledger: Ledger) -> Self {
        Self { ledger, policy: Policy::Proven, shipped: Arc::from([]) }
    }
}

/// The GPU a session runs on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Device {
    /// PCI vendor ID.
    pub vendor_id: u32,
    pub adapter: String,
    /// Driver version; empty when unknown.
    pub driver: String,
}

impl Device {
    /// The DXGI adapter `cfg.adapter` (DirectML's device and the adapter
    /// WebGPU's Direct3D 12 and single-GPU Vulkan paths run on).
    #[cfg(windows)]
    pub(crate) fn of(cfg: &SessionConfig) -> Result<Self> {
        let a = crate::gpu::adapters()?
            .into_iter()
            .find(|a| a.index == cfg.adapter)
            .with_context(|| format!("no GPU adapter {}", cfg.adapter))?;
        Ok(Self { vendor_id: a.vendor_id, adapter: a.name, driver: a.driver })
    }

    /// PCI vendor name for messages.
    pub fn vendor(&self) -> &'static str {
        match self.vendor_id {
            0x10de => "NVIDIA",
            0x1002 | 0x1022 => "AMD",
            0x8086 => "Intel",
            0x5143 => "Qualcomm",
            0x106b => "Apple",
            _ => "other vendor",
        }
    }
}

/// A graph ran to the end on a backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Proof {
    /// sha256 of the `.onnx` file, lowercase hex.
    pub graph: String,
    /// The graph's file name, for people.
    pub file: String,
    pub backend: Backend,
    #[serde(flatten)]
    pub device: Device,
    /// ONNX Runtime build (`ort::info()`'s branch and commit).
    pub ort: String,
    pub dml_graph_fusion: bool,
    pub webgpu_vulkan: bool,
    /// Dimension overrides of the session.
    pub dims: BTreeMap<String, i64>,
    /// Unix seconds.
    pub time: u64,
}

impl Proof {
    /// Same graph, backend, machine and settings (any time).
    fn same_run(&self, o: &Proof) -> bool {
        (&self.graph, self.backend, &self.device, &self.ort, self.dml_graph_fusion, self.webgpu_vulkan, &self.dims)
            == (&o.graph, o.backend, &o.device, &o.ort, o.dml_graph_fusion, o.webgpu_vulkan, &o.dims)
    }
}

/// A proof list: the file an app ships beside its graphs, and a contribution
/// ([`Ledger::local_proofs`]).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Proofs {
    pub proofs: Vec<Proof>,
}

impl Proofs {
    /// Drops the proofs of `graphs` (sha256); returns how many were dropped.
    pub fn forget(&mut self, graphs: &[String]) -> usize {
        forget(&mut self.proofs, graphs)
    }

    /// Reads `path`; a missing file is an empty list.
    pub fn read(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes).with_context(|| format!("{}: not a proof list", path.display())),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// Writes `path` whole (temp file + rename).
    pub fn write(&self, path: &Path) -> Result<()> {
        replace(path, &serde_json::to_vec_pretty(self)?)
    }

    /// Adds the proofs not already listed (a listed one keeps the later
    /// time); returns how many were added.
    pub fn merge(&mut self, new: impl IntoIterator<Item = Proof>) -> usize {
        merge(&mut self.proofs, new)
    }
}

fn forget(proofs: &mut Vec<Proof>, graphs: &[String]) -> usize {
    let before = proofs.len();
    proofs.retain(|p| !graphs.contains(&p.graph));
    before - proofs.len()
}

fn merge(into: &mut Vec<Proof>, new: impl IntoIterator<Item = Proof>) -> usize {
    let mut added = 0;
    for p in new {
        match into.iter_mut().find(|o| o.same_run(&p)) {
            Some(o) => o.time = o.time.max(p.time),
            None => {
                into.push(p);
                added += 1;
            }
        }
    }
    added
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FaultKind {
    /// The backend reported a lost device (driver reset, hang, removal).
    DeviceLost,
    /// A process ended during the first run of a graph (a crash, a kill, a
    /// reboot after a hang).
    ProcessEnded,
}

/// A GPU fault the ledger recorded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fault {
    pub kind: FaultKind,
    /// sha256 of the graph.
    pub graph: String,
    pub file: String,
    pub backend: Backend,
    pub adapter: String,
    /// The backend's error, or what was found.
    pub message: String,
    pub pid: u32,
    /// Unix seconds.
    pub time: u64,
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = match self.kind {
            FaultKind::DeviceLost => "the GPU device was lost",
            FaultKind::ProcessEnded => "a process ended during a first GPU run",
        };
        write!(f, "{what} at {} running {} on {} ({}): {}", utc(self.time), self.file, self.backend, self.adapter, self.message)
    }
}

/// A first run in progress: a graph no proof from this machine admits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Pending {
    /// Unique within the process.
    pub id: u64,
    pub graph: String,
    pub file: String,
    pub backend: Backend,
    pub adapter: String,
    pub pid: u32,
    /// The process's start time (OS ticks): tells a reused pid apart.
    pub started: u64,
    /// Unix seconds.
    pub time: u64,
}

/// The ledger as [`Ledger::state`] reads it.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LedgerState {
    pub path: PathBuf,
    /// The fault that locked GPU work.
    pub lockout: Option<Fault>,
    /// Every recorded fault, oldest first.
    pub faults: Vec<Fault>,
    pub pending: Vec<Pending>,
    /// Proofs recorded on this machine.
    pub proofs: Vec<Proof>,
}

/// The file's content.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct Book {
    lockout: Option<Fault>,
    faults: Vec<Fault>,
    pending: Vec<Pending>,
    proofs: Vec<Proof>,
    /// Graph hashes by file identity: each file is hashed once.
    hashes: Vec<Hashed>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Hashed {
    path: String,
    size: u64,
    /// Modification time, nanoseconds since the Unix epoch.
    mtime: u64,
    sha256: String,
}

/// GPU work stopped: a fault is on record (or this process lost its device).
#[derive(Debug)]
pub struct GpuLockout {
    pub fault: Fault,
    pub ledger: PathBuf,
    /// This process lost its GPU device: it runs no GPU work until it restarts.
    pub restart: bool,
}

impl fmt::Display for GpuLockout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.restart {
            write!(
                f,
                "GPU work is stopped in this process: {}. Restart the app; GPU work stays locked until the lockout is cleared",
                self.fault
            )
        } else {
            write!(
                f,
                "GPU work is locked: {}. The GPU or its driver may be unstable until a reboot; check it, then clear the lockout (ledger {})",
                self.fault,
                self.ledger.display()
            )
        }
    }
}

impl std::error::Error for GpuLockout {}

/// A graph no proof admits on a GPU backend, under [`Policy::Proven`].
#[derive(Debug)]
pub struct Unproven {
    pub file: String,
    pub graph: String,
    pub backend: Backend,
}

impl fmt::Display for Unproven {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} has never run on {}: no proof that it runs there without a GPU fault (graph sha256 {}); prove it first, one graph at a time (its first run may hang the GPU)",
            self.file,
            self.backend,
            &self.graph[..self.graph.len().min(12)]
        )
    }
}

impl std::error::Error for Unproven {}

/// The backend lost its device during a load or run; the fault is recorded
/// and GPU work is locked.
#[derive(Debug)]
pub struct DeviceLost {
    pub fault: Fault,
}

impl fmt::Display for DeviceLost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}; GPU work is locked until the lockout is cleared", self.fault)
    }
}

impl std::error::Error for DeviceLost {}

/// Lowercase markers of a lost device in a backend error:
/// - DirectML: the DXGI HRESULTs DEVICE_REMOVED, DEVICE_HUNG, DEVICE_RESET and
///   DRIVER_INTERNAL_ERROR (ONNX Runtime prints them as hex, e.g. `887A0006`)
///   and their names;
/// - WebGPU (Dawn in `onnxruntime_providers_webgpu.dll`): `Device lost` /
///   `DeviceLost` (the error type), `%s is lost.` (a lost device used),
///   `WebGPU device lost (` (ONNX Runtime's device-lost callback),
///   `VK_ERROR_DEVICE_LOST` (Vulkan), `Device removed reason: %s (0x%08X)`
///   and the DXGI names above (Direct3D 12).
const DEVICE_LOST: [&str; 12] = [
    "887a0005",
    "887a0006",
    "887a0007",
    "887a0020",
    "dxgi_error_device_removed",
    "dxgi_error_device_hung",
    "dxgi_error_device_reset",
    "dxgi_error_driver_internal_error",
    "device lost",
    "devicelost",
    "is lost.",
    "device removed reason",
];

/// Whether a backend error says the GPU device was lost.
pub fn is_device_lost(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    DEVICE_LOST.iter().any(|k| m.contains(k)) || m.contains("vk_error_device_lost")
}

/// Watches a GPU session's adapter for a reset that the backend may not
/// report ([`crate::gpu::Sentinel`] on Windows).
pub trait ResetWatch: Send + Sync + fmt::Debug {
    /// The adapter's device-removed reason: `S_OK` (0) while it works, a DXGI
    /// error HRESULT once it was reset or removed.
    fn removed_reason(&self) -> i32;
}

/// The lost-device message of a removed reason; `None` while the adapter works
/// (a non-negative HRESULT). `when` says when it was found, e.g. "during the run".
pub(crate) fn reset_message(reason: i32, when: &str) -> Option<String> {
    if reason >= 0 {
        return None;
    }
    let name = match reason as u32 {
        0x887A_0005 => "DXGI_ERROR_DEVICE_REMOVED",
        0x887A_0006 => "DXGI_ERROR_DEVICE_HUNG",
        0x887A_0007 => "DXGI_ERROR_DEVICE_RESET",
        0x887A_0020 => "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
        _ => "device removed",
    };
    Some(format!("the GPU adapter was reset {when}: Direct3D 12 device removed reason 0x{:08X} ({name})", reason as u32))
}

/// The fault that stopped this process's GPU work.
static POISON: Mutex<Option<Fault>> = Mutex::new(None);

/// The device fault this process hit, if any: it then runs no GPU work.
pub fn poisoned() -> Option<Fault> {
    POISON.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn poison(fault: &Fault) {
    POISON.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(|| fault.clone());
}

/// What a GPU session may do with a graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Admission {
    /// A proof from this adapter and driver admits it.
    Proven,
    /// It loads, but its first run records a pending entry and then a proof.
    /// `advisory`: no proof comes from this GPU's vendor.
    FirstRun { advisory: Option<String> },
}

/// The gate: `None` when nothing admits the graph.
pub(crate) fn admit<'a>(
    proofs: impl IntoIterator<Item = &'a Proof>,
    graph: &str,
    backend: Backend,
    device: &Device,
    policy: Policy,
) -> Option<Admission> {
    let matching: Vec<&Proof> = proofs.into_iter().filter(|p| p.graph == graph && p.backend == backend).collect();
    if matching.iter().any(|p| p.device == *device) {
        return Some(Admission::Proven);
    }
    if matching.is_empty() {
        return (policy == Policy::Prove).then_some(Admission::FirstRun { advisory: None });
    }
    let advisory = (!matching.iter().any(|p| p.device.vendor_id == device.vendor_id)).then(|| {
        let mut names: Vec<&str> = matching.iter().map(|p| p.device.adapter.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        format!("proven on {} only on {}", backend, names.join(", "))
    });
    Some(Admission::FirstRun { advisory })
}

/// The shared ledger file (see the module docs).
#[derive(Debug, Clone)]
pub struct Ledger {
    path: PathBuf,
}

/// How long a ledger operation waits for another process's lock.
const LOCK_TIMEOUT: Duration = Duration::from_secs(30);

/// A lock file whose holder tag cannot be read is stale after this long (its
/// holder died between creating and writing it).
const UNTAGGED_STALE: Duration = Duration::from_secs(5);

impl Ledger {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The ledger, after turning pending records of ended processes into faults.
    pub fn state(&self) -> Result<LedgerState> {
        self.transact(|b| {
            Ok(LedgerState {
                path: self.path.clone(),
                lockout: b.lockout.clone(),
                faults: b.faults.clone(),
                pending: b.pending.clone(),
                proofs: b.proofs.clone(),
            })
        })
    }

    /// Clears the lockout and/or the recorded faults. A process that lost its
    /// own device stays stopped ([`poisoned`]) until it restarts.
    pub fn clear(&self, lockout: bool, faults: bool) -> Result<()> {
        self.transact(|b| {
            if lockout {
                b.lockout = None;
            }
            if faults {
                b.faults.clear();
            }
            Ok(())
        })
    }

    /// Drops the local proofs of `graphs` (sha256), e.g. a proof recorded by a
    /// run during which the GPU failed unnoticed; returns how many were dropped.
    /// Those graphs then need a new proof (or a shipped one) to run on a GPU.
    pub fn forget(&self, graphs: &[String]) -> Result<usize> {
        self.transact(|b| Ok(forget(&mut b.proofs, graphs)))
    }

    /// The proofs recorded on this machine, as a contribution.
    pub fn local_proofs(&self) -> Result<Proofs> {
        Ok(Proofs { proofs: self.state()?.proofs })
    }

    /// Adds proofs (e.g. a contribution from another machine) to the local
    /// ones; returns how many were new.
    pub fn import(&self, proofs: &Proofs) -> Result<usize> {
        self.transact(|b| Ok(merge(&mut b.proofs, proofs.proofs.iter().cloned())))
    }

    /// sha256 of `model`'s bytes, lowercase hex; hashed once per file
    /// (canonical path, size, modification time).
    pub fn graph_hash(&self, model: &Path) -> Result<String> {
        let path = fs::canonicalize(model).with_context(|| format!("{}", model.display()))?;
        let meta = fs::metadata(&path).with_context(|| format!("{}", path.display()))?;
        let mtime = meta.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
        let key = path.to_string_lossy().into_owned();
        let size = meta.len();
        let known =
            self.transact(|b| Ok(b.hashes.iter().find(|h| h.path == key && h.size == size && h.mtime == mtime).map(|h| h.sha256.clone())))?;
        if let Some(sha) = known {
            return Ok(sha);
        }
        let sha = sha256_file(&path)?;
        self.transact(|b| {
            b.hashes.retain(|h| h.path != key && Path::new(&h.path).is_file());
            b.hashes.push(Hashed { path: key.clone(), size, mtime, sha256: sha.clone() });
            Ok(())
        })?;
        Ok(sha)
    }

    /// The gate of a GPU session: fails with [`GpuLockout`] or [`Unproven`];
    /// a first run gets a pending record (its id is returned).
    pub(crate) fn admit(&self, shipped: &[Proof], ticket: &Ticket, policy: Policy) -> Result<(Admission, Option<u64>)> {
        self.transact(|b| {
            if let Some(fault) = &b.lockout {
                return Err(GpuLockout { fault: fault.clone(), ledger: self.path.clone(), restart: false }.into());
            }
            let admission = admit(shipped.iter().chain(&b.proofs), &ticket.graph, ticket.backend, &ticket.device, policy)
                .ok_or_else(|| Unproven { file: ticket.file.clone(), graph: ticket.graph.clone(), backend: ticket.backend })?;
            let pending = match admission {
                Admission::Proven => None,
                Admission::FirstRun { .. } => Some(push_pending(b, ticket)),
            };
            Ok((admission, pending))
        })
    }

    /// Whether a proof (shipped or local) of `graph` on `backend` comes from
    /// `device` itself: the graph then loads without a first run.
    pub fn proven_on(&self, shipped: &[Proof], graph: &str, backend: Backend, device: &Device) -> Result<bool> {
        self.transact(|b| Ok(admit(shipped.iter().chain(&b.proofs), graph, backend, device, Policy::Proven) == Some(Admission::Proven)))
    }

    /// A pending record for another first-run attempt.
    pub(crate) fn pend(&self, ticket: &Ticket) -> Result<u64> {
        self.transact(|b| Ok(push_pending(b, ticket)))
    }

    /// The first run ended: the proof replaces the pending record.
    pub(crate) fn proved(&self, proof: Proof, pending: Option<u64>) -> Result<()> {
        self.transact(|b| {
            drop_pending(b, pending);
            merge(&mut b.proofs, [proof]);
            Ok(())
        })
    }

    /// The first run failed without a fault (or never ran).
    pub(crate) fn release(&self, pending: u64) -> Result<()> {
        self.transact(|b| {
            drop_pending(b, Some(pending));
            Ok(())
        })
    }

    /// Records `fault` and locks GPU work (an existing lockout stays).
    pub(crate) fn fault(&self, fault: &Fault, pending: Option<u64>) -> Result<()> {
        self.transact(|b| {
            drop_pending(b, pending);
            b.faults.push(fault.clone());
            b.lockout.get_or_insert_with(|| fault.clone());
            Ok(())
        })
    }

    /// Runs `f` on the ledger under the lock; writes the file when it changed
    /// (also when `f` fails after the pending records were converted).
    fn transact<T>(&self, f: impl FnOnce(&mut Book) -> Result<T>) -> Result<T> {
        self.transact_within(LOCK_TIMEOUT, f)
    }

    fn transact_within<T>(&self, timeout: Duration, f: impl FnOnce(&mut Book) -> Result<T>) -> Result<T> {
        // Threads of one process queue here instead of polling the lock file.
        static IN_PROCESS: Mutex<()> = Mutex::new(());
        let _thread = IN_PROCESS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(dir) = self.path.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let _lock = LockFile::acquire(&self.lock_path(), timeout)?;
        let (mut book, before) = match fs::read(&self.path) {
            Ok(bytes) => (
                serde_json::from_slice::<Book>(&bytes)
                    .with_context(|| format!("{}: not a GPU safety ledger; fix or delete it", self.path.display()))?,
                bytes,
            ),
            Err(e) if e.kind() == ErrorKind::NotFound => (Book::default(), Vec::new()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", self.path.display())),
        };
        convert_ended(&mut book);
        let out = f(&mut book);
        let after = serde_json::to_vec_pretty(&book)?;
        if after != before {
            replace(&self.path, &after)?;
        }
        out
    }

    fn lock_path(&self) -> PathBuf {
        let mut name = self.path.file_name().unwrap_or_default().to_owned();
        name.push(".lock");
        self.path.with_file_name(name)
    }
}

/// What a gated session runs: its graph, backend and GPU.
#[derive(Debug, Clone)]
pub(crate) struct Ticket {
    pub graph: String,
    pub file: String,
    pub backend: Backend,
    pub device: Device,
}

fn push_pending(b: &mut Book, t: &Ticket) -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    b.pending.push(Pending {
        id,
        graph: t.graph.clone(),
        file: t.file.clone(),
        backend: t.backend,
        adapter: t.device.adapter.clone(),
        pid: std::process::id(),
        started: own_start(),
        time: now(),
    });
    id
}

fn drop_pending(b: &mut Book, id: Option<u64>) {
    let pid = std::process::id();
    b.pending.retain(|p| Some(p.id) != id || p.pid != pid);
}

/// Pending records of processes that are gone become faults; the first one
/// locks GPU work.
fn convert_ended(b: &mut Book) {
    let (alive, ended): (Vec<_>, Vec<_>) = std::mem::take(&mut b.pending).into_iter().partition(|p| alive(p.pid, p.started));
    b.pending = alive;
    for p in ended {
        let fault = Fault {
            kind: FaultKind::ProcessEnded,
            message: format!("process {} ended during the first {} run of {} (started {})", p.pid, p.backend, p.file, utc(p.time)),
            graph: p.graph,
            file: p.file,
            backend: p.backend,
            adapter: p.adapter,
            pid: p.pid,
            time: now(),
        };
        b.lockout.get_or_insert_with(|| fault.clone());
        b.faults.push(fault);
    }
}

/// The ledger's lock: a file created exclusively, tagged `<pid> <start>`;
/// removed on drop. A holder that ended no longer holds it.
struct LockFile(PathBuf);

impl LockFile {
    fn acquire(path: &Path, timeout: Duration) -> Result<Self> {
        let tag = format!("{} {}", std::process::id(), own_start());
        let deadline = Instant::now() + timeout;
        loop {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(mut f) => {
                    let lock = Self(path.to_owned());
                    f.write_all(tag.as_bytes()).with_context(|| format!("writing {}", path.display()))?;
                    return Ok(lock);
                }
                // Windows reports a file pending deletion as access denied.
                Err(e) if matches!(e.kind(), ErrorKind::AlreadyExists | ErrorKind::PermissionDenied) => {
                    if stale(path) {
                        match fs::remove_file(path) {
                            Ok(()) => continue,
                            Err(e) if e.kind() == ErrorKind::NotFound => continue,
                            Err(_) => {}
                        }
                    }
                    if Instant::now() >= deadline {
                        let holder = fs::read_to_string(path).unwrap_or_default();
                        bail!("{} is held by process {:?}; delete it if no Sabitori/yojin process runs", path.display(), holder);
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => return Err(e).with_context(|| format!("creating {}", path.display())),
            }
        }
    }
}

impl Drop for LockFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Whether the lock file's holder is gone.
fn stale(path: &Path) -> bool {
    let Ok(tag) = fs::read_to_string(path) else { return false };
    let holder = tag.split_once(' ').and_then(|(pid, start)| Some((pid.parse::<u32>().ok()?, start.trim().parse::<u64>().ok()?)));
    match holder {
        Some((pid, start)) => !alive(pid, start),
        None => fs::metadata(path).and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|age| age >= UNTAGGED_STALE)),
    }
}

/// Writes `path` whole: a temp file beside it, then a rename over it.
fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(format!(".tmp{}", std::process::id()));
    let tmp = path.with_file_name(name);
    fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).with_context(|| format!("reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Unix seconds now.
pub(crate) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

/// `YYYY-MM-DD HH:MM UTC` of Unix seconds.
pub fn utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02} {:02}:{:02} UTC", rem / 3_600, rem % 3_600 / 60)
}

/// The ONNX Runtime build a proof names: `ort::info()`'s branch and commit.
pub(crate) fn ort_build() -> String {
    let info = ort::info();
    let fields: Vec<&str> = info.split(',').map(str::trim).filter(|f| f.contains("git-branch") || f.contains("git-commit")).collect();
    if fields.is_empty() { info.to_owned() } else { fields.join(", ") }
}

/// This process's start time.
fn own_start() -> u64 {
    static START: LazyLock<u64> = LazyLock::new(|| process_start(std::process::id()).unwrap_or(0));
    *START
}

/// Whether process `pid` runs and started at `start`.
fn alive(pid: u32, start: u64) -> bool {
    process_start(pid) == Some(start)
}

/// A running process's start time (`None`: no such process).
#[cfg(windows)]
fn process_start(pid: u32) -> Option<u64> {
    use windows::Win32::{
        Foundation::{CloseHandle, FILETIME},
        System::Threading::{GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION},
    };
    const STILL_ACTIVE: u32 = 259;
    // SAFETY: the handle is checked, queried with valid out-pointers and closed.
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut code = 0u32;
        let running = GetExitCodeProcess(h, &mut code).is_ok() && code == STILL_ACTIVE;
        let (mut created, mut exited, mut kernel, mut user) =
            (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
        let timed = GetProcessTimes(h, &mut created, &mut exited, &mut kernel, &mut user).is_ok();
        let _ = CloseHandle(h);
        (running && timed).then(|| (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
    }
}

/// A running process's start time from `/proc/<pid>/stat` (field 22, clock ticks since boot).
#[cfg(target_os = "linux")]
fn process_start(pid: u32) -> Option<u64> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // Fields after the parenthesised command name, which may hold spaces: state is field 3.
    let mut fields = stat.get(stat.rfind(')')? + 2..)?.split(' ');
    if matches!(fields.next()?, "Z" | "X") {
        return None;
    }
    fields.nth(18)?.parse().ok()
}

/// Without a process table reading, only this process counts as running:
/// other processes' pending records become faults (the safe direction).
#[cfg(not(any(windows, target_os = "linux")))]
fn process_start(pid: u32) -> Option<u64> {
    (pid == std::process::id()).then_some(0)
}

/// The gate's state in one GPU session ([`crate::runtime::Model`]).
#[derive(Debug)]
pub(crate) struct Watch {
    ledger: Ledger,
    ticket: Ticket,
    /// The proof the first run that ends records; `None` once proven here.
    proof: Option<Proof>,
    pending: Option<u64>,
    pub advisory: Option<String>,
    /// The adapter's reset watch; `None` where the platform has none.
    reset: Option<Arc<dyn ResetWatch>>,
}

impl Watch {
    /// Gates a GPU session of `model` on `cfg` (see the module docs).
    pub fn gate(model: &Path, cfg: &SessionConfig, device: Device, reset: Option<Arc<dyn ResetWatch>>) -> Result<Self> {
        let safety =
            cfg.safety.as_ref().ok_or_else(|| anyhow!("{} sessions need a GPU safety ledger (SessionConfig::safety)", cfg.backend))?;
        if let Some(fault) = poisoned() {
            return Err(GpuLockout { fault, ledger: safety.ledger.path.clone(), restart: true }.into());
        }
        let ticket = Ticket {
            graph: safety.ledger.graph_hash(model)?,
            file: model.file_name().unwrap_or_default().to_string_lossy().into_owned(),
            backend: cfg.backend,
            device,
        };
        let (admission, pending) = safety.ledger.admit(&safety.shipped, &ticket, safety.policy)?;
        let (proof, advisory) = match admission {
            Admission::Proven => (None, None),
            Admission::FirstRun { advisory } => {
                let proof = Proof {
                    graph: ticket.graph.clone(),
                    file: ticket.file.clone(),
                    backend: cfg.backend,
                    device: ticket.device.clone(),
                    ort: ort_build(),
                    dml_graph_fusion: cfg.dml_graph_fusion,
                    webgpu_vulkan: cfg.webgpu_vulkan,
                    dims: cfg.dimension_overrides.iter().cloned().collect(),
                    time: 0,
                };
                (Some(proof), advisory)
            }
        };
        let mut watch = Self { ledger: safety.ledger.clone(), ticket, proof, pending, advisory, reset };
        watch.check_reset("before the load")?;
        Ok(watch)
    }

    /// A reset of the adapter (see [`ResetWatch`]) is a lost device: fault,
    /// lockout, this process stopped.
    pub fn check_reset(&mut self, when: &str) -> Result<()> {
        match self.reset_message(when) {
            Some(message) => Err(self.lost(message)),
            None => Ok(()),
        }
    }

    fn reset_message(&self, when: &str) -> Option<String> {
        self.reset.as_ref().and_then(|r| reset_message(r.removed_reason(), when))
    }

    /// Before a run: refuses in a process that lost its device or whose
    /// adapter was reset since the last check; a first run gets its pending
    /// record.
    pub fn before(&mut self) -> Result<()> {
        if let Some(fault) = poisoned() {
            return Err(GpuLockout { fault, ledger: self.ledger.path.clone(), restart: true }.into());
        }
        self.check_reset("before the run")?;
        if self.proof.is_some() && self.pending.is_none() {
            self.pending = Some(self.ledger.pend(&self.ticket)?);
        }
        Ok(())
    }

    /// After a run: an adapter reset or a lost device records a fault and
    /// locks GPU work (a reset fails the run even when it returned outputs);
    /// otherwise a first run that ended records its proof.
    pub fn after<T>(&mut self, result: ort::Result<T>) -> Result<T> {
        if let Some(message) = self.reset_message("during the run") {
            let message = match &result {
                Ok(_) => format!("{message}; the run returned outputs, which are discarded"),
                Err(e) => format!("{message}; the run failed: {e}"),
            };
            return Err(self.lost(message));
        }
        match result {
            Ok(v) => {
                if let Some(mut proof) = self.proof.take() {
                    proof.time = now();
                    self.ledger.proved(proof, self.pending.take())?;
                }
                Ok(v)
            }
            Err(e) => {
                let message = e.to_string();
                if is_device_lost(&message) {
                    return Err(self.lost(message));
                }
                if let Some(id) = self.pending.take() {
                    self.ledger.release(id)?;
                }
                Err(e.into())
            }
        }
    }

    /// Records a lost device: fault, lockout, this process stopped.
    pub fn lost(&mut self, message: String) -> anyhow::Error {
        let fault = Fault {
            kind: FaultKind::DeviceLost,
            graph: self.ticket.graph.clone(),
            file: self.ticket.file.clone(),
            backend: self.ticket.backend,
            adapter: self.ticket.device.adapter.clone(),
            message,
            pid: std::process::id(),
            time: now(),
        };
        poison(&fault);
        let recorded = self.ledger.fault(&fault, self.pending.take());
        let err = anyhow::Error::new(DeviceLost { fault });
        match recorded {
            Ok(()) => err,
            Err(e) => err.context(format!("recording the fault in {} failed: {e:#}", self.ledger.path.display())),
        }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        // A session dropped before its first run ended: nothing is in flight.
        if let Some(id) = self.pending.take() {
            let _ = self.ledger.release(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-safety").join(name);
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn device(vendor_id: u32, adapter: &str) -> Device {
        Device { vendor_id, adapter: adapter.into(), driver: "32.0.15.6094".into() }
    }

    fn proof(graph: &str, backend: Backend, device: Device) -> Proof {
        Proof {
            graph: graph.into(),
            file: "stage.onnx".into(),
            backend,
            device,
            ort: "git-branch=rel-1.24.4".into(),
            dml_graph_fusion: true,
            webgpu_vulkan: false,
            dims: BTreeMap::new(),
            time: 1,
        }
    }

    fn ticket(graph: &str, backend: Backend, device: Device) -> Ticket {
        Ticket { graph: graph.into(), file: "stage.onnx".into(), backend, device }
    }

    fn fault(graph: &str) -> Fault {
        Fault {
            kind: FaultKind::DeviceLost,
            graph: graph.into(),
            file: "stage.onnx".into(),
            backend: Backend::Directml,
            adapter: "NVIDIA GeForce RTX 3060".into(),
            message: "887A0006".into(),
            pid: 1,
            time: 0,
        }
    }

    #[test]
    fn device_lost_messages() {
        for m in [
            "Non-zero status code returned while running MatMul node. Status Message: D:\\a\\_work\\1\\s\\onnxruntime\\core\\providers\\dml\\DmlExecutionProvider\\src\\DmlCommandRecorder.cpp(371)\\onnxruntime.dll!00007FF: (caller: 00007FF) Exception(3) tid(1a2c) 887A0006 The GPU will not respond to more commands",
            "error 0x887a0005",
            "887A0007",
            "HRESULT 887A0020",
            "Failed to download data from buffer: Device lost",
            "[Device] is lost.",
            "Device removed reason: DXGI_ERROR_DEVICE_HUNG (0x887A0006)",
            "VK_ERROR_DEVICE_LOST",
            "WebGPU device lost (2): D3D12 device removed",
            "error type DeviceLost",
        ] {
            assert!(is_device_lost(m), "{m}");
        }
        for m in [
            "Exiting due to terminate flag being set to true.",
            "Failed to create GPU buffer: size=1, usage=128.",
            "887A0001",
            "DXGI_ERROR_INVALID_CALL",
            "Got invalid dimensions for input: x",
        ] {
            assert!(!is_device_lost(m), "{m}");
        }
    }

    #[test]
    fn gate_decisions() {
        let rtx = device(0x10de, "NVIDIA GeForce RTX 3060");
        let radeon = device(0x1002, "AMD Radeon RX 7800 XT");
        let dml = Backend::Directml;
        let here = [proof("g", dml, rtx.clone())];
        assert_eq!(admit(&here, "g", dml, &rtx, Policy::Proven), Some(Admission::Proven));
        // Same GPU, newer driver: admitted, proven again on the first run, no advisory.
        let updated = Device { driver: "32.0.15.7000".into(), ..rtx.clone() };
        assert_eq!(admit(&here, "g", dml, &updated, Policy::Proven), Some(Admission::FirstRun { advisory: None }));
        // Another vendor's proof: admitted with an advisory.
        let advisory = Some("proven on DirectML only on NVIDIA GeForce RTX 3060".to_owned());
        assert_eq!(admit(&here, "g", dml, &radeon, Policy::Proven), Some(Admission::FirstRun { advisory }));
        // No proof for this graph or backend.
        assert_eq!(admit(&here, "other", dml, &rtx, Policy::Proven), None);
        assert_eq!(admit(&here, "g", Backend::Webgpu, &rtx, Policy::Proven), None);
        assert_eq!(admit(&here, "g", Backend::Webgpu, &rtx, Policy::Prove), Some(Admission::FirstRun { advisory: None }));
    }

    #[test]
    fn ledger_gate_with_shipped_local_lockout() {
        let d = dir("gate");
        let ledger = Ledger::new(d.join(".gpu-safety.json"));
        let rtx = device(0x10de, "NVIDIA GeForce RTX 3060");
        let t = ticket("g", Backend::Directml, rtx.clone());
        // Unproven: refused, nothing pending.
        let err = ledger.admit(&[], &t, Policy::Proven).unwrap_err();
        assert!(err.is::<Unproven>(), "{err:#}");
        // A shipped proof admits it.
        let shipped = [proof("g", Backend::Directml, rtx.clone())];
        assert_eq!(ledger.admit(&shipped, &t, Policy::Proven).unwrap(), (Admission::Proven, None));
        // Prove: a pending record, then the proof replaces it.
        let (a, pending) = ledger.admit(&[], &t, Policy::Prove).unwrap();
        assert_eq!(a, Admission::FirstRun { advisory: None });
        assert_eq!(ledger.state().unwrap().pending.len(), 1);
        ledger.proved(proof("g", Backend::Directml, rtx.clone()), pending).unwrap();
        let s = ledger.state().unwrap();
        assert!(s.pending.is_empty());
        assert_eq!(s.proofs.len(), 1);
        assert_eq!(ledger.admit(&[], &t, Policy::Proven).unwrap(), (Admission::Proven, None));
        // A fault locks everything, proven graphs too, until cleared.
        ledger.fault(&fault("g"), None).unwrap();
        let err = ledger.admit(&shipped, &t, Policy::Prove).unwrap_err();
        assert!(err.downcast_ref::<GpuLockout>().is_some_and(|l| l.fault.graph == "g"), "{err:#}");
        ledger.clear(true, false).unwrap();
        let s = ledger.state().unwrap();
        assert!(s.lockout.is_none());
        assert_eq!(s.faults.len(), 1);
        assert_eq!(ledger.admit(&[], &t, Policy::Proven).unwrap(), (Admission::Proven, None));
        ledger.clear(false, true).unwrap();
        assert!(ledger.state().unwrap().faults.is_empty());
    }

    #[test]
    fn pending_of_an_ended_process_becomes_a_lockout() {
        let d = dir("ended");
        let ledger = Ledger::new(d.join("ledger.json"));
        let rtx = device(0x10de, "NVIDIA GeForce RTX 3060");
        let (_, mine) = ledger.admit(&[], &ticket("live", Backend::Webgpu, rtx.clone()), Policy::Prove).unwrap();
        // Another process's record: this pid with another start time (a reused pid), and a pid no process has.
        ledger
            .transact(|b| {
                for (pid, started) in [(std::process::id(), own_start().wrapping_add(1)), (u32::MAX - 1, 7)] {
                    b.pending.push(Pending {
                        id: 99,
                        graph: "hung".into(),
                        file: "freq.onnx".into(),
                        backend: Backend::Directml,
                        adapter: rtx.adapter.clone(),
                        pid,
                        started,
                        time: 0,
                    });
                }
                Ok(())
            })
            .unwrap();
        let s = ledger.state().unwrap();
        assert_eq!(s.pending.iter().map(|p| p.id).collect::<Vec<_>>(), vec![mine.unwrap()], "this process's record stays");
        assert_eq!(s.faults.len(), 2);
        let lockout = s.lockout.unwrap();
        assert_eq!((lockout.kind, lockout.file.as_str()), (FaultKind::ProcessEnded, "freq.onnx"));
        assert!(ledger.admit(&[], &ticket("other", Backend::Directml, rtx), Policy::Prove).unwrap_err().is::<GpuLockout>());
    }

    #[test]
    fn lock_waits_for_live_holders_and_breaks_dead_ones() {
        let d = dir("lock");
        let ledger = Ledger::new(d.join("ledger.json"));
        let lock = ledger.lock_path();
        // A live holder (this process): the lock is not taken.
        fs::write(&lock, format!("{} {}", std::process::id(), own_start())).unwrap();
        let err = ledger.transact_within(Duration::from_millis(50), |_| Ok(())).unwrap_err();
        assert!(format!("{err:#}").contains("is held by"), "{err:#}");
        // A dead holder: taken over.
        fs::write(&lock, format!("{} 7", u32::MAX - 1)).unwrap();
        ledger.transact_within(Duration::from_millis(50), |_| Ok(())).unwrap();
        assert!(!lock.exists(), "released after the transaction");
        // Threads add proofs concurrently; none is lost.
        std::thread::scope(|s| {
            for i in 0..8 {
                let ledger = &ledger;
                s.spawn(move || {
                    let p = proof(&format!("g{i}"), Backend::Directml, device(0x10de, "RTX"));
                    ledger.import(&Proofs { proofs: vec![p] }).unwrap();
                });
            }
        });
        assert_eq!(ledger.state().unwrap().proofs.len(), 8);
    }

    #[test]
    fn merging_proofs_dedupes_runs() {
        let rtx = device(0x10de, "RTX");
        let mut list = Proofs { proofs: vec![proof("g", Backend::Directml, rtx.clone())] };
        let mut later = proof("g", Backend::Directml, rtx.clone());
        later.time = 9;
        let mut unfused = proof("g", Backend::Directml, rtx.clone());
        unfused.dml_graph_fusion = false;
        assert_eq!(list.merge([later, unfused, proof("g", Backend::Webgpu, rtx)]), 2);
        assert_eq!(list.proofs.len(), 3);
        assert_eq!(list.proofs[0].time, 9);
        let d = dir("merge");
        let path = d.join("gpu-proofs.json");
        assert!(Proofs::read(&path).unwrap().proofs.is_empty());
        list.write(&path).unwrap();
        assert_eq!(Proofs::read(&path).unwrap().proofs, list.proofs);
    }

    #[test]
    fn graph_hash_is_memoised_per_file() {
        let d = dir("hash");
        let ledger = Ledger::new(d.join("ledger.json"));
        let g = d.join("a.onnx");
        fs::write(&g, b"abc").unwrap();
        let sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(ledger.graph_hash(&g).unwrap(), sha);
        assert_eq!(ledger.transact(|b| Ok(b.hashes.len())).unwrap(), 1);
        assert_eq!(ledger.graph_hash(&g).unwrap(), sha);
        assert_eq!(ledger.transact(|b| Ok(b.hashes.len())).unwrap(), 1);
    }

    /// A reset watch whose removed reason the test sets.
    #[derive(Debug, Default)]
    struct FakeReset(std::sync::atomic::AtomicI32);

    impl ResetWatch for FakeReset {
        fn removed_reason(&self) -> i32 {
            self.0.load(Ordering::SeqCst)
        }
    }

    fn watch(ledger: &Ledger, graph: &str, reset: &Arc<FakeReset>) -> Watch {
        let t = ticket(graph, Backend::Directml, device(0x10de, "NVIDIA GeForce RTX 3060"));
        Watch {
            ledger: ledger.clone(),
            proof: Some(proof(graph, t.backend, t.device.clone())),
            ticket: t,
            pending: None,
            advisory: None,
            reset: Some(reset.clone() as Arc<dyn ResetWatch>),
        }
    }

    #[test]
    fn reset_reasons() {
        assert_eq!(reset_message(0, "during the run"), None);
        assert_eq!(reset_message(1, "during the run"), None, "S_FALSE is no failure");
        let hung = reset_message(0x887A_0006_u32 as i32, "during the run").unwrap();
        assert_eq!(hung, "the GPU adapter was reset during the run: Direct3D 12 device removed reason 0x887A0006 (DXGI_ERROR_DEVICE_HUNG)");
        assert!(is_device_lost(&hung));
        let other = reset_message(0x8007_000E_u32 as i32, "before the run").unwrap();
        assert!(other.contains("0x8007000E (device removed)"), "{other}");
    }

    /// One test: a lost device poisons this process for every later run.
    #[test]
    fn an_adapter_reset_is_a_lost_device_even_when_the_run_succeeds() {
        let d = dir("reset");
        let ledger = Ledger::new(d.join("ledger.json"));
        let fine = Arc::new(FakeReset::default());
        // No reset: the first run records its proof.
        let mut ok = watch(&ledger, "ok", &fine);
        ok.before().unwrap();
        ok.after(Ok(())).unwrap();
        assert_eq!(ledger.state().unwrap().proofs.len(), 1);
        // The adapter reset during the run, which returned outputs: no proof, a fault, a lockout.
        let reset = Arc::new(FakeReset::default());
        let mut hit = watch(&ledger, "hit", &reset);
        hit.before().unwrap();
        reset.0.store(0x887A_0006_u32 as i32, Ordering::SeqCst);
        let err = hit.after(Ok(())).unwrap_err();
        let lost = err.downcast_ref::<DeviceLost>().expect("DeviceLost");
        assert!(lost.fault.message.contains("0x887A0006") && lost.fault.message.contains("returned outputs"), "{}", lost.fault.message);
        let s = ledger.state().unwrap();
        assert!(s.pending.is_empty());
        assert_eq!(s.proofs.iter().map(|p| p.graph.as_str()).collect::<Vec<_>>(), vec!["ok"]);
        assert_eq!(s.lockout.as_ref().map(|f| (f.kind, f.graph.as_str())), Some((FaultKind::DeviceLost, "hit")));
        // A reset found between runs (the check `before` and loads make) fails the same way.
        let mut next = watch(&ledger, "next", &reset);
        let err = next.check_reset("before the run").unwrap_err();
        assert!(err.downcast_ref::<DeviceLost>().is_some_and(|l| l.fault.message.contains("reset before the run")), "{err:#}");
        assert_eq!(ledger.state().unwrap().faults.len(), 2);
        // This process runs nothing on the GPU any more.
        assert!(ok.before().unwrap_err().downcast_ref::<GpuLockout>().is_some_and(|l| l.restart));
    }

    #[test]
    fn forget_drops_proofs_of_the_graphs() {
        let d = dir("forget");
        let ledger = Ledger::new(d.join("ledger.json"));
        let rtx = device(0x10de, "RTX");
        let proofs = Proofs {
            proofs: vec![
                proof("a", Backend::Directml, rtx.clone()),
                proof("a", Backend::Webgpu, rtx.clone()),
                proof("b", Backend::Directml, rtx),
            ],
        };
        ledger.import(&proofs).unwrap();
        assert_eq!(ledger.forget(&["a".into(), "c".into()]).unwrap(), 2);
        assert_eq!(ledger.state().unwrap().proofs.iter().map(|p| p.graph.as_str()).collect::<Vec<_>>(), vec!["b"]);
        assert_eq!(ledger.forget(&["a".into()]).unwrap(), 0);
        let mut shipped = proofs;
        assert_eq!(shipped.forget(&["b".into()]), 1);
        assert_eq!(shipped.proofs.len(), 2);
    }

    #[test]
    fn utc_dates() {
        assert_eq!(utc(0), "1970-01-01 00:00 UTC");
        assert_eq!(utc(1_797_249_600), "2026-12-14 12:00 UTC");
    }
}
