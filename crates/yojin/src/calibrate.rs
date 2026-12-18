//! Measures a model's pool factor ([`crate::plan::Factor`]): per point (a set
//! of pinned dimensions) the static peak live memory
//! ([`crate::memory::Graph::peak_live`]) against what loading and running
//! the model really takes, under the same memory guard as a probe.
//!
//! GPU backends measure the process's VRAM use on the adapter (Windows,
//! DXGI); the CPU backend the process's private commit
//! ([`crate::guard::process_commit`]). Both are sampled every 2 ms by the
//! guard, from right before the load to the end of the second run.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow};
use serde::Serialize;

use crate::{
    guard::{MemoryGuard, RAM_FLOOR, free_memory, gib, process_commit},
    memory::Graph,
    plan::{DoesNotFit, Factor, base_memory},
    probe::{feeds, job_vram},
    runtime::{Backend, Runtime, SessionConfig},
};

/// One measured point.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationPoint {
    /// The pinned dimensions (name -> size).
    pub dims: BTreeMap<String, i64>,
    /// Peak live memory of the graph at these dims, bytes.
    pub live: u64,
    /// VRAM use (GPU) or private commit (CPU) right before the load, bytes.
    pub baseline: u64,
    /// Highest reading during load and two runs, bytes.
    pub peak: u64,
    /// `peak - baseline`.
    pub delta: u64,
    /// `(delta - base - weights) / live`: the pool factor this point needs.
    pub ratio: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationReport {
    pub model: PathBuf,
    pub backend: Backend,
    /// [`base_memory`] of the backend, bytes.
    pub base: u64,
    /// The model file's size, bytes.
    pub weights: u64,
    pub points: Vec<CalibrationPoint>,
    /// The largest ratio rounded up to 0.25 (`None` without points).
    pub factor: Option<f64>,
    /// How far bounds at `factor` stay above each measured peak.
    pub margin: String,
    /// Why calibration stopped early (a guard trip, a point that does not
    /// fit, a failed load or run); `points` holds what was measured before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Measures `model` on `cfg` at every point (dimension name, size) in turn,
/// each in a fresh session under a fresh memory guard. The first failure
/// ends calibration: the report keeps the points measured so far and the
/// error; nothing runs after a guard trip.
pub fn calibrate(rt: &Runtime, model: &Path, cfg: &SessionConfig, points: &[Vec<(String, i64)>]) -> Result<CalibrationReport> {
    let graph = Graph::read(model)?;
    let weights = std::fs::metadata(model).with_context(|| format!("{}", model.display()))?.len();
    let base = base_memory(cfg.backend);
    let mut report = CalibrationReport {
        model: model.to_owned(),
        backend: cfg.backend,
        base,
        weights,
        points: Vec::with_capacity(points.len()),
        factor: None,
        margin: String::new(),
        error: None,
    };
    for dims in points {
        match measure(rt, model, cfg, &graph, weights, dims) {
            Ok(p) => report.points.push(p),
            Err(e) => {
                report.error = Some(format!("{e:#}"));
                break;
            }
        }
    }
    let worst = report.points.iter().map(|p| p.ratio).reduce(f64::max);
    report.factor = worst.map(|r| (r.max(0.0) * 4.0).ceil() / 4.0);
    report.margin = match report.factor {
        None => "no point measured".into(),
        Some(f) => {
            // A quarter-step factor as an exact ratio.
            let factor = Factor::new((f * 4.0) as u64, 4);
            let (headroom, at) = report
                .points
                .iter()
                .map(|p| {
                    let bound = base + weights + factor.apply(p.live);
                    ((bound as f64 / p.delta.max(1) as f64 - 1.0) * 100.0, p)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .expect("a factor comes with points");
            format!(
                "factor {f} (largest ratio {:.3}, rounded up to 0.25): bounds exceed every measured peak, by at least {headroom:.1}% (at {}); \
                 a factor for planning needs points across sizes and models, plus the margin the app keeps",
                worst.unwrap_or_default(),
                at.dims.iter().map(|(n, v)| format!("{n}={v}")).collect::<Vec<_>>().join(" ")
            )
        }
    };
    Ok(report)
}

fn measure(
    rt: &Runtime,
    model: &Path,
    cfg: &SessionConfig,
    graph: &Graph,
    weights: u64,
    dims: &[(String, i64)],
) -> Result<CalibrationPoint> {
    let pins: Vec<(&str, i64)> = dims.iter().map(|(n, v)| (n.as_str(), *v)).collect();
    let live = graph.peak_live(&pins)?;
    let mut cfg = cfg.clone();
    cfg.dimension_overrides.retain(|(n, _)| !dims.iter().any(|(d, _)| d == n));
    cfg.dimension_overrides.extend(dims.iter().cloned());
    let vram = job_vram(&cfg)?;
    // What the point may take: the VRAM limit above the current use, or the
    // free memory above the guard's floor.
    let (baseline, room) = match vram {
        #[cfg(any(windows, target_os = "linux"))]
        Some((adapter, limit)) => {
            let usage = crate::gpu::Gpu::open(adapter)?.state()?.usage;
            (usage, limit.saturating_sub(usage))
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        Some(_) => unreachable!("VRAM limits come from Windows DXGI or Linux DRM/NVML"),
        None => {
            if cfg.backend != Backend::Cpu {
                anyhow::bail!("measuring {} needs VRAM readings (Windows or Linux)", cfg.backend);
            }
            let commit = process_commit().context("this platform has no process commit reading")?;
            (commit, free_memory().unwrap_or(0).saturating_sub(RAM_FLOOR))
        }
    };
    // Not even a factor of 1 fits: refuse before loading.
    let least = base_memory(cfg.backend) + weights + live;
    if least > room {
        let need = anyhow!("the point needs at least {} (base, weights, live tensors); only {} is available", gib(least), gib(room));
        return Err(need.context(DoesNotFit(model.to_owned())));
    }
    let guard = MemoryGuard::start(vram)?;
    {
        let mut session = rt.session(model, &cfg).map_err(|e| guard.explain(e))?;
        guard.check()?;
        let feeds = feeds(&session, &[])?;
        for label in ["first", "second"] {
            session
                .run(feeds.iter().map(|(n, v)| (n.as_str(), v)).collect::<Vec<_>>(), guard.run_options())
                .with_context(|| format!("{label} run on {}", cfg.backend))
                .map_err(|e| guard.explain(e))?;
            guard.check()?;
        }
    }
    let peak = if vram.is_some() { guard.take_vram_peak(0) } else { guard.take_commit_peak(0) };
    let delta = peak.saturating_sub(baseline);
    let ratio = (delta as f64 - (base_memory(cfg.backend) + weights) as f64) / live.max(1) as f64;
    Ok(CalibrationPoint { dims: dims.iter().cloned().collect(), live, baseline, peak, delta, ratio })
}
