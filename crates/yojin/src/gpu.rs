//! Adapter enumeration and video-memory accounting through DXGI (Windows).
//! DirectML and Dawn both allocate through D3D12 on the chosen adapter, so
//! DXGI sees every model buffer and activation.
//!
//! `budget` is what the OS currently lets this process use in the adapter's
//! dedicated segment; `usage` is what the process holds. Past the budget,
//! Windows pages buffers to shared system memory and inference stalls, so a
//! job's limit is the budget minus [`Gpu::headroom`]; a user cap may go past
//! that up to [`Gpu::ceiling`] (the budget minus [`Gpu::MIN_HEADROOM`]). The
//! guard also stops a job when another process shrinks the budget under what
//! the job holds ([`crate::guard`]).

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::{
    guard::{GIB, gib},
    safety::ResetWatch,
};
use windows::{
    Win32::Graphics::{
        Direct3D::D3D_FEATURE_LEVEL_11_0,
        Direct3D12::{D3D12CreateDevice, ID3D12Device},
        Dxgi::{
            CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1,
            IDXGIAdapter3, IDXGIDevice, IDXGIFactory1,
        },
    },
    core::Interface,
};

#[derive(Debug, Clone, Serialize)]
pub struct AdapterInfo {
    /// DXGI enumeration index; DirectML's `device_id`.
    pub index: u32,
    pub name: String,
    /// PCI vendor ID (0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel).
    pub vendor_id: u32,
    /// The user-mode driver version (`a.b.c.d`); empty when DXGI does not report it.
    pub driver: String,
    pub dedicated: u64,
    /// WARP / Basic Render Driver.
    pub software: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct VramState {
    pub budget: u64,
    pub usage: u64,
}

/// Every DXGI adapter, in DirectML `device_id` order.
pub fn adapters() -> Result<Vec<AdapterInfo>> {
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

/// One adapter's live memory view.
pub struct Gpu {
    adapter: IDXGIAdapter3,
    pub info: AdapterInfo,
}

impl Gpu {
    pub fn open(index: u32) -> Result<Self> {
        let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.context("creating DXGI factory")?;
        let adapter = unsafe { factory.EnumAdapters1(index) }.with_context(|| format!("no DXGI adapter {index}"))?;
        let info = describe(index, &adapter)?;
        let adapter = adapter.cast().context("adapter lacks IDXGIAdapter3 (Windows 10+ required)")?;
        Ok(Self { adapter, info })
    }

    pub fn state(&self) -> Result<VramState> {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: `info` is a valid out-pointer for the duration of the call.
        unsafe { self.adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.context("querying video memory")?;
        Ok(VramState { budget: info.Budget, usage: info.CurrentUsage })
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
}
