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

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::guard::{GIB, gib};
use windows::{
    Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1,
        IDXGIAdapter3, IDXGIFactory1,
    },
    core::Interface,
};

#[derive(Debug, Clone, Serialize)]
pub struct AdapterInfo {
    /// DXGI enumeration index; DirectML's `device_id`.
    pub index: u32,
    pub name: String,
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
    Ok(AdapterInfo {
        index,
        name: String::from_utf16_lossy(&desc.Description[..len]),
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
