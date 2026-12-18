//! Adapter enumeration and video-memory accounting: DXGI on Windows,
//! sysfs/fdinfo (AMD, Intel) and NVML (NVIDIA) on Linux.
//!
//! `budget` is what the OS currently lets this process use in the adapter's
//! dedicated segment; `usage` is what the process holds. Past the budget,
//! buffers page to shared system memory and inference stalls, so a job's
//! limit is the budget minus [`Gpu::headroom`]; a user cap may go past that
//! up to [`Gpu::ceiling`] (the budget minus [`Gpu::MIN_HEADROOM`]). The guard
//! also stops a job when another process shrinks the budget under what the
//! job holds ([`crate::guard`]).

use anyhow::{Result, ensure};
use serde::Serialize;

use crate::guard::{GIB, gib};

#[derive(Debug, Clone, Serialize)]
pub struct AdapterInfo {
    /// Enumeration index (DXGI / DirectML `device_id` on Windows; DRM card order on Linux).
    pub index: u32,
    pub name: String,
    /// PCI vendor ID (0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel).
    pub vendor_id: u32,
    /// Driver version when reported; empty otherwise.
    pub driver: String,
    pub dedicated: u64,
    /// Software rasterizer (e.g. WARP / Basic Render Driver).
    pub software: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct VramState {
    pub budget: u64,
    pub usage: u64,
}

/// Every GPU adapter on the system.
pub fn adapters() -> Result<Vec<AdapterInfo>> {
    platform::adapters()
}

/// One adapter's live memory view.
pub struct Gpu {
    inner: platform::Inner,
    pub info: AdapterInfo,
}

impl Gpu {
    pub fn open(index: u32) -> Result<Self> {
        let (inner, info) = platform::open(index)?;
        Ok(Self { inner, info })
    }

    pub fn state(&self) -> Result<VramState> {
        platform::state(&self.inner)
    }

    /// The least VRAM a job leaves free for the rest of the system.
    pub const MIN_HEADROOM: u64 = GIB;

    /// VRAM a job leaves free under an OS budget: a quarter of it, at least
    /// [`Self::MIN_HEADROOM`].
    pub fn headroom(budget: u64) -> u64 {
        (budget / 4).max(Self::MIN_HEADROOM)
    }

    /// The most a user cap may give a job under an OS budget: the budget
    /// minus [`Self::MIN_HEADROOM`].
    pub fn ceiling(budget: u64) -> u64 {
        budget.saturating_sub(Self::MIN_HEADROOM)
    }

    /// The VRAM a job may use: the OS budget minus [`Self::headroom`], or the
    /// user's cap, never above [`Self::ceiling`].
    pub fn limit(&self, cap: Option<u64>) -> Result<u64> {
        Self::limit_under(self.state()?.budget, cap)
    }

    fn limit_under(budget: u64, cap: Option<u64>) -> Result<u64> {
        let headroom = Self::headroom(budget);
        let default = budget.saturating_sub(headroom);
        ensure!(default > 0, "the OS VRAM budget ({}) leaves nothing above the {} headroom", gib(budget), gib(headroom));
        Ok(cap.map_or(default, |c| c.min(Self::ceiling(budget))))
    }
}

/// Parses a `0x`-prefixed or plain hexadecimal u32 (Linux sysfs `vendor`/`device`).
#[allow(dead_code)]
fn parse_hex_u32(s: &str) -> Option<u32> {
    let s = s.trim();
    u32::from_str_radix(s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s), 16).ok()
}

/// Parses `<number> [KiB|MiB|GiB|KB|MB|GB|B]` from Linux `fdinfo` memory lines.
#[allow(dead_code)]
fn parse_size_bytes(s: &str) -> Option<u64> {
    let mut parts = s.split_whitespace();
    let num: u64 = parts.next()?.parse().ok()?;
    let unit = parts.next().unwrap_or("B");
    let mult = match unit {
        "B" => 1,
        "KiB" | "KB" | "kB" => 1024,
        "MiB" | "MB" => 1024 * 1024,
        "GiB" | "GB" => 1024 * 1024 * 1024,
        _ => return None,
    };
    num.checked_mul(mult)
}

/// Sums dedicated VRAM held by the process on `pci_slot` from one `/proc/self/fdinfo/<fd>` text.
#[allow(dead_code)]
fn parse_fdinfo_vram(text: &str, pci_slot: &str) -> u64 {
    let mut matches_pdev = false;
    let mut vram = 0u64;
    for line in text.lines() {
        let Some((key, val)) = line.split_once(':') else { continue };
        let val = val.trim();
        match key.trim() {
            "drm-pdev" => matches_pdev = val.eq_ignore_ascii_case(pci_slot),
            "drm-memory-vram" | "drm-memory-local0" => {
                if let Some(b) = parse_size_bytes(val) {
                    vram = vram.saturating_add(b);
                }
            }
            _ => {}
        }
    }
    if matches_pdev { vram } else { 0 }
}

/// Budget available to this process: total VRAM minus what other processes hold.
#[allow(dead_code)]
fn vram_budget(total: u64, used_all: u64, self_usage: u64) -> u64 {
    let others = used_all.saturating_sub(self_usage);
    total.saturating_sub(others)
}

#[cfg(windows)]
mod platform {
    use std::sync::{Arc, Mutex};

    use anyhow::{Context, Result};
    use windows::{
        Win32::Graphics::{
            Direct3D::D3D_FEATURE_LEVEL_11_0,
            Direct3D12::{D3D12CreateDevice, ID3D12Device},
            Dxgi::{
                CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
                IDXGIAdapter1, IDXGIAdapter3, IDXGIDevice, IDXGIFactory1,
            },
        },
        core::Interface,
    };

    use super::{AdapterInfo, VramState};
    use crate::safety::ResetWatch;

    pub(super) type Inner = IDXGIAdapter3;

    pub(super) fn adapters() -> Result<Vec<AdapterInfo>> {
        // SAFETY: plain DXGI factory/adapter queries; returned COM pointers are owned.
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.context("creating DXGI factory")?;
        let mut out = Vec::new();
        for index in 0.. {
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else { break };
            out.push(describe(index, &adapter)?);
        }
        Ok(out)
    }

    fn describe(index: u32, adapter: &IDXGIAdapter1) -> Result<AdapterInfo> {
        let desc = unsafe { adapter.GetDesc1() }.context("reading adapter description")?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        // SAFETY: a plain query; DXGI answers it for IDXGIDevice with the UMD version.
        let driver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
            .map(|v| {
                let v = v as u64;
                format!("{}.{}.{}.{}", v >> 48, (v >> 32) & 0xffff, (v >> 16) & 0xffff, v & 0xffff)
            })
            .unwrap_or_default();
        Ok(AdapterInfo {
            index,
            name: String::from_utf16_lossy(&desc.Description[..len]),
            vendor_id: desc.VendorId,
            driver,
            dedicated: desc.DedicatedVideoMemory as u64,
            software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        })
    }

    pub(super) fn open(index: u32) -> Result<(Inner, AdapterInfo)> {
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.context("creating DXGI factory")?;
        let adapter = unsafe { factory.EnumAdapters1(index) }.with_context(|| format!("no DXGI adapter {index}"))?;
        let info = describe(index, &adapter)?;
        let adapter = adapter.cast().context("adapter lacks IDXGIAdapter3 (Windows 10+ required)")?;
        Ok((adapter, info))
    }

    pub(super) fn state(adapter: &Inner) -> Result<VramState> {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: `info` is a valid out-pointer for the duration of the call.
        unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.context("querying video memory")?;
        Ok(VramState { budget: info.Budget, usage: info.CurrentUsage })
    }

    /// A Direct3D 12 device on one adapter that runs no work: its removed reason
    /// turns from `S_OK` to a DXGI error once the adapter is reset (a TDR caused
    /// by any process) or the device is removed. Direct3D 12 devices are
    /// singletons per adapter and process, so this is also the device DirectML
    /// (and Dawn on Direct3D 12) run on in this process.
    pub struct Sentinel {
        device: ID3D12Device,
        adapter: String,
    }

    impl std::fmt::Debug for Sentinel {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Sentinel({})", self.adapter)
        }
    }

    impl ResetWatch for Sentinel {
        fn removed_reason(&self) -> i32 {
            // SAFETY: a plain query on a live device.
            match unsafe { self.device.GetDeviceRemovedReason() } {
                Ok(()) => 0,
                Err(e) => e.code().0,
            }
        }
    }

    /// The process's [`Sentinel`] of DXGI adapter `index`: created on first use,
    /// one per adapter (by LUID) for the life of the process.
    pub fn sentinel(index: u32) -> Result<Arc<Sentinel>> {
        static ALL: Mutex<Vec<(i64, Arc<Sentinel>)>> = Mutex::new(Vec::new());
        // SAFETY: plain DXGI factory/adapter queries; returned COM pointers are owned.
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.context("creating DXGI factory")?;
        let adapter = unsafe { factory.EnumAdapters1(index) }.with_context(|| format!("no DXGI adapter {index}"))?;
        let desc = unsafe { adapter.GetDesc1() }.context("reading adapter description")?;
        let luid = (i64::from(desc.AdapterLuid.HighPart) << 32) | i64::from(desc.AdapterLuid.LowPart);
        let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, s)) = all.iter().find(|(l, _)| *l == luid) {
            return Ok(s.clone());
        }
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: `adapter` is a live DXGI adapter and `device` a valid out-pointer.
        unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }
            .with_context(|| format!("creating the Direct3D 12 reset sentinel on adapter {index}"))?;
        let device = device.context("D3D12CreateDevice returned no device")?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let s = Arc::new(Sentinel { device, adapter: String::from_utf16_lossy(&desc.Description[..len]) });
        all.push((luid, s.clone()));
        Ok(s)
    }
}

#[cfg(windows)]
pub use platform::{Sentinel, sentinel};

#[cfg(target_os = "linux")]
mod platform {
    use std::{
        ffi::{CStr, CString, c_char, c_int, c_uint, c_ulonglong, c_void},
        fs,
        path::{Path, PathBuf},
        sync::OnceLock,
    };

    use anyhow::{Context, Result, bail};

    use super::{AdapterInfo, VramState, parse_fdinfo_vram, parse_hex_u32, vram_budget};

    pub(super) struct Inner {
        vendor_id: u32,
        sysfs_device: PathBuf,
        pci_slot: String,
    }

    struct Card {
        card_num: u32,
        sysfs_device: PathBuf,
        pci_slot: String,
        vendor_id: u32,
        device_id: u32,
    }

    fn scan_cards() -> Result<Vec<Card>> {
        let mut cards = Vec::new();
        let Ok(entries) = fs::read_dir("/sys/class/drm") else {
            return Ok(cards);
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let Some(rest) = name.strip_prefix("card") else { continue };
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let Ok(card_num) = rest.parse::<u32>() else { continue };
            let dev = entry.path().join("device");
            let Ok(vendor) = fs::read_to_string(dev.join("vendor")) else { continue };
            let Ok(device) = fs::read_to_string(dev.join("device")) else { continue };
            let Some(vendor_id) = parse_hex_u32(&vendor) else { continue };
            let Some(device_id) = parse_hex_u32(&device) else { continue };
            let pci_slot = fs::read_to_string(dev.join("uevent"))
                .ok()
                .and_then(|u| u.lines().find_map(|l| l.strip_prefix("PCI_SLOT_NAME=")).map(str::to_owned))
                .unwrap_or_default();
            cards.push(Card { card_num, sysfs_device: dev, pci_slot, vendor_id, device_id });
        }
        cards.sort_by_key(|c| c.card_num);
        Ok(cards)
    }

    fn read_u64(path: &Path) -> Option<u64> {
        fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
    }

    fn process_fdinfo_vram(pci_slot: &str) -> u64 {
        if pci_slot.is_empty() {
            return 0;
        }
        let Ok(entries) = fs::read_dir("/proc/self/fdinfo") else { return 0 };
        let mut total = 0u64;
        for entry in entries.flatten() {
            if let Ok(text) = fs::read_to_string(entry.path()) {
                total = total.saturating_add(parse_fdinfo_vram(&text, pci_slot));
            }
        }
        total
    }

    fn describe(index: u32, c: &Card) -> AdapterInfo {
        let mut name = format!("GPU {:04x}:{:04x}", c.vendor_id, c.device_id);
        let mut driver = String::new();
        let mut dedicated = read_u64(&c.sysfs_device.join("mem_info_vram_total")).unwrap_or(0);
        if c.vendor_id == 0x10de
            && !c.pci_slot.is_empty()
            && let Some(nv) = Nvml::get()
            && let Ok(info) = nv.adapter_info(&c.pci_slot)
        {
            if !info.0.is_empty() {
                name = info.0;
            }
            driver = info.1;
            dedicated = info.2;
        }
        AdapterInfo { index, name, vendor_id: c.vendor_id, driver, dedicated, software: false }
    }

    pub(super) fn adapters() -> Result<Vec<AdapterInfo>> {
        let cards = scan_cards()?;
        Ok(cards.iter().enumerate().map(|(i, c)| describe(i as u32, c)).collect())
    }

    pub(super) fn open(index: u32) -> Result<(Inner, AdapterInfo)> {
        let cards = scan_cards()?;
        let card = cards.into_iter().nth(index as usize).with_context(|| format!("no DRM GPU adapter {index}"))?;
        let info = describe(index, &card);
        Ok((Inner { vendor_id: card.vendor_id, sysfs_device: card.sysfs_device, pci_slot: card.pci_slot }, info))
    }

    pub(super) fn state(inner: &Inner) -> Result<VramState> {
        if inner.vendor_id == 0x10de {
            if let Some(nv) = Nvml::get() {
                return nv.vram_state(&inner.pci_slot);
            }
            bail!("NVIDIA GPU VRAM guard requires libnvidia-ml.so.1");
        }
        if let Some(total) = read_u64(&inner.sysfs_device.join("mem_info_vram_total")) {
            let used_all = read_u64(&inner.sysfs_device.join("mem_info_vram_used")).unwrap_or(0);
            let self_usage = process_fdinfo_vram(&inner.pci_slot);
            return Ok(VramState { budget: vram_budget(total, used_all, self_usage), usage: self_usage });
        }
        bail!("no VRAM accounting available for GPU {} (vendor 0x{:04x})", inner.pci_slot, inner.vendor_id)
    }

    /// Minimal dynamic NVML bindings via `dlopen("libnvidia-ml.so.1")`.
    struct Nvml {
        init: unsafe extern "C" fn() -> c_int,
        by_pci: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int,
        mem_info: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
        dev_name: unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int,
        driver_ver: unsafe extern "C" fn(*mut c_char, c_uint) -> c_int,
        procs_v3: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut NvmlProcessInfo) -> c_int>,
    }

    #[repr(C)]
    #[derive(Default)]
    struct NvmlMemory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvmlProcessInfo {
        pid: c_uint,
        used_gpu_memory: c_ulonglong,
        gpu_instance_id: c_uint,
        compute_instance_id: c_uint,
    }

    // SAFETY: function pointers to a process-wide loaded shared library.
    unsafe impl Send for Nvml {}
    // SAFETY: NVML calls are thread-safe after `nvmlInit_v2`.
    unsafe impl Sync for Nvml {}

    const RTLD_LAZY: c_int = 1;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    impl Nvml {
        fn get() -> Option<&'static Self> {
            static INSTANCE: OnceLock<Option<Nvml>> = OnceLock::new();
            INSTANCE.get_or_init(Self::load).as_ref()
        }

        fn load() -> Option<Self> {
            let lib = CString::new("libnvidia-ml.so.1").ok()?;
            // SAFETY: standard POSIX dlopen for an optional system library.
            let handle = unsafe { dlopen(lib.as_ptr(), RTLD_LAZY) };
            if handle.is_null() {
                return None;
            }
            unsafe fn sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
                let c = CString::new(name).ok()?;
                let p = unsafe { dlsym(handle, c.as_ptr()) };
                if p.is_null() { None } else { Some(unsafe { std::mem::transmute_copy(&p) }) }
            }
            // SAFETY: symbol signatures match NVIDIA's NVML C ABI.
            let nv = unsafe {
                Self {
                    init: sym(handle, "nvmlInit_v2")?,
                    by_pci: sym(handle, "nvmlDeviceGetHandleByPciBusId_v2")?,
                    mem_info: sym(handle, "nvmlDeviceGetMemoryInfo")?,
                    dev_name: sym(handle, "nvmlDeviceGetName")?,
                    driver_ver: sym(handle, "nvmlSystemGetDriverVersion")?,
                    procs_v3: sym(handle, "nvmlDeviceGetComputeRunningProcesses_v3"),
                }
            };
            // SAFETY: initializes NVML for the process.
            if unsafe { (nv.init)() } != 0 {
                return None;
            }
            Some(nv)
        }

        fn handle(&self, pci_slot: &str) -> Result<*mut c_void> {
            let c = CString::new(pci_slot)?;
            let mut dev = std::ptr::null_mut();
            // SAFETY: `c` is a valid NUL-terminated PCI bus ID string.
            let rc = unsafe { (self.by_pci)(c.as_ptr(), &mut dev) };
            if rc != 0 || dev.is_null() {
                bail!("NVML could not open device {pci_slot} (rc={rc})");
            }
            Ok(dev)
        }

        fn adapter_info(&self, pci_slot: &str) -> Result<(String, String, u64)> {
            let dev = self.handle(pci_slot)?;
            let mut name_buf = [0 as c_char; 96];
            // SAFETY: fixed-size output buffer.
            let name = if unsafe { (self.dev_name)(dev, name_buf.as_mut_ptr(), name_buf.len() as c_uint) } == 0 {
                unsafe { CStr::from_ptr(name_buf.as_ptr()) }.to_string_lossy().into_owned()
            } else {
                String::new()
            };
            let mut drv_buf = [0 as c_char; 80];
            // SAFETY: fixed-size output buffer.
            let driver = if unsafe { (self.driver_ver)(drv_buf.as_mut_ptr(), drv_buf.len() as c_uint) } == 0 {
                unsafe { CStr::from_ptr(drv_buf.as_ptr()) }.to_string_lossy().into_owned()
            } else {
                String::new()
            };
            let mut mem = NvmlMemory::default();
            // SAFETY: valid out pointer.
            let total = if unsafe { (self.mem_info)(dev, &mut mem) } == 0 { mem.total } else { 0 };
            Ok((name, driver, total))
        }

        fn vram_state(&self, pci_slot: &str) -> Result<VramState> {
            let dev = self.handle(pci_slot)?;
            let mut mem = NvmlMemory::default();
            // SAFETY: valid out pointer.
            let rc = unsafe { (self.mem_info)(dev, &mut mem) };
            if rc != 0 {
                bail!("nvmlDeviceGetMemoryInfo failed (rc={rc})");
            }
            let pid = std::process::id();
            let mut self_usage = 0u64;
            if let Some(procs_fn) = self.procs_v3 {
                let mut count: c_uint = 64;
                let mut infos = vec![NvmlProcessInfo::default(); count as usize];
                // SAFETY: `infos` has `count` elements.
                let rc = unsafe { procs_fn(dev, &mut count, infos.as_mut_ptr()) };
                // NVML_ERROR_INSUFFICIENT_SIZE = 7
                if rc == 7 && count > 0 {
                    infos.resize(count as usize, NvmlProcessInfo::default());
                    // SAFETY: resized to requested `count`.
                    let _ = unsafe { procs_fn(dev, &mut count, infos.as_mut_ptr()) };
                }
                for p in infos.iter().take(count as usize) {
                    if p.pid == pid && p.used_gpu_memory != u64::MAX {
                        self_usage = self_usage.saturating_add(p.used_gpu_memory);
                    }
                }
            }
            Ok(VramState { budget: vram_budget(mem.total, mem.used, self_usage), usage: self_usage })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headroom_is_a_quarter_of_the_budget_but_at_least_1_gib() {
        assert_eq!(Gpu::headroom(3 * GIB), GIB);
        assert_eq!(Gpu::headroom(4 * GIB), GIB);
        assert_eq!(Gpu::headroom(12 * GIB), 3 * GIB);
        assert_eq!(Gpu::headroom(0), GIB);
    }

    #[test]
    fn a_cap_may_pass_the_headroom_up_to_the_ceiling() {
        let budget = 12 * GIB;
        assert_eq!(Gpu::limit_under(budget, None).unwrap(), 9 * GIB);
        assert_eq!(Gpu::limit_under(budget, Some(6 * GIB)).unwrap(), 6 * GIB);
        assert_eq!(Gpu::limit_under(budget, Some(10 * GIB + GIB / 2)).unwrap(), 10 * GIB + GIB / 2);
        assert_eq!(Gpu::limit_under(budget, Some(16 * GIB)).unwrap(), 11 * GIB);
    }

    #[test]
    fn parses_linux_hex_and_fdinfo_vram() {
        assert_eq!(parse_hex_u32("0x10de\n"), Some(0x10de));
        assert_eq!(parse_hex_u32("1002"), Some(0x1002));
        assert_eq!(parse_size_bytes("4096 KiB"), Some(4 * 1024 * 1024));
        assert_eq!(parse_size_bytes("512 MiB"), Some(512 * 1024 * 1024));
        assert_eq!(parse_size_bytes("2 GiB"), Some(2 * 1024 * 1024 * 1024));

        let amd_fdinfo = "pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-memory-vram:\t1536 MiB\n";
        assert_eq!(parse_fdinfo_vram(amd_fdinfo, "0000:03:00.0"), 1536 * 1024 * 1024);
        assert_eq!(parse_fdinfo_vram(amd_fdinfo, "0000:04:00.0"), 0);

        let intel_fdinfo = "drm-driver:\ti915\ndrm-pdev:\t0000:00:02.0\ndrm-memory-local0:\t2048 KiB\n";
        assert_eq!(parse_fdinfo_vram(intel_fdinfo, "0000:00:02.0"), 2048 * 1024);

        assert_eq!(vram_budget(12 * GIB, 4 * GIB, 3 * GIB), 11 * GIB);
    }
}
