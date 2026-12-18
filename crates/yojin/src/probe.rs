//! Loads a model on a backend and runs it on zeros (a first run, then timed
//! warm runs): proves the backend accepts every operator in the graph and
//! measures load and run time.
//! Correctness of the numbers is the parity runner's job, not this one; for
//! bisecting a backend's wrong numbers, [`ProbeIo`] feeds real inputs and
//! dumps every output.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use ort::{
    session::Session,
    value::{Tensor, ValueType},
};
use serde::Serialize;

use crate::{
    guard::MemoryGuard,
    runtime::{Backend, Runtime, SessionConfig},
    safety::Policy,
};

/// Optional probe inputs and outputs: raw little-endian f32 files.
#[derive(Debug, Clone, Default)]
pub struct ProbeIo {
    /// Input name -> file with exactly the input's (pinned) element count; others get zeros.
    pub feeds: Vec<(String, PathBuf)>,
    /// Writes `<backend>_<output>.f32` per output and `<backend>_shapes.json`.
    pub dump: Option<PathBuf>,
    /// Warm runs after the first, timed for [`ProbeReport::run_ms`]; 0 means 1.
    pub runs: usize,
    /// GPU backends: load the graph even when no proof admits it
    /// ([`Policy::Prove`]); its first run that ends records a proof.
    pub prove: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    /// `-1` marks a dimension the graph leaves free.
    pub shape: Vec<i64>,
    /// Symbolic names of the dimensions (`""` when unnamed); pin free ones with
    /// a dimension override.
    pub symbols: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProbeReport {
    pub backend: Backend,
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    pub load_ms: f64,
    /// First run; includes GPU shader/kernel compilation.
    pub first_run_ms: f64,
    /// Median of the warm runs ([`ProbeIo::runs`]).
    pub run_ms: f64,
    /// Fastest warm run.
    pub run_ms_min: f64,
    pub outputs_finite: bool,
    /// Highest process VRAM use during load and every run, bytes (GPU backends, Windows).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_peak: Option<u64>,
    /// [`crate::runtime::Model::advisory`] of the session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub advisory: Option<String>,
}

fn tensor_info(name: &str, dtype: &ValueType) -> TensorInfo {
    match dtype {
        ValueType::Tensor { ty, shape, dimension_symbols } => TensorInfo {
            name: name.to_owned(),
            dtype: ty.to_string(),
            shape: shape.iter().copied().collect(),
            symbols: dimension_symbols.iter().map(|s| s.to_string()).collect(),
        },
        other => TensorInfo { name: name.to_owned(), dtype: other.to_string(), shape: Vec::new(), symbols: Vec::new() },
    }
}

/// The memory guard limits of a job on `cfg`: the adapter and its default
/// VRAM limit for GPU backends (Windows and Linux).
pub(crate) fn job_vram(cfg: &SessionConfig) -> Result<Option<(u32, u64)>> {
    #[cfg(any(windows, target_os = "linux"))]
    return Ok(if cfg.backend == Backend::Cpu { None } else { Some((cfg.adapter, crate::gpu::Gpu::open(cfg.adapter)?.limit(None)?)) });
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = cfg;
        Ok(None)
    }
}

/// One f32 tensor per session input: from the raw f32 file `files` names
/// for it, else zeros. Every input must be f32 with its dimensions pinned.
pub(crate) fn feeds(session: &Session, files: &[(String, PathBuf)]) -> Result<Vec<(String, Tensor<f32>)>> {
    let mut feeds = Vec::with_capacity(session.inputs().len());
    for input in session.inputs() {
        let i = tensor_info(input.name(), input.dtype());
        if i.dtype != "f32" {
            bail!("input {} is {}; only f32 inputs can be fed", i.name, i.dtype);
        }
        if let Some(d) = i.shape.iter().position(|&d| d < 0) {
            bail!(
                "input {} dimension {d} is free (symbol {:?}); pin it with a dimension override",
                i.name,
                i.symbols.get(d).map_or("", String::as_str)
            );
        }
        let len = i.shape.iter().product::<i64>() as usize;
        let data = match files.iter().find(|(n, _)| *n == i.name) {
            Some((_, path)) => {
                let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
                ensure!(bytes.len() == len * 4, "{}: {} bytes, input {} needs {len} f32", path.display(), bytes.len(), i.name);
                bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
            }
            None => vec![0f32; len],
        };
        feeds.push((i.name, Tensor::from_array((i.shape, data))?));
    }
    Ok(feeds)
}

pub fn probe(rt: &Runtime, model: &Path, cfg: &SessionConfig, io: &ProbeIo) -> Result<ProbeReport> {
    let mut cfg = cfg.clone();
    if io.prove
        && let Some(safety) = &mut cfg.safety
    {
        safety.policy = Policy::Prove;
    }
    let cfg = &cfg;
    // Same memory guard as a job: VRAM over the default limit or RAM under the
    // floor stops the probe.
    let guard = MemoryGuard::start(job_vram(cfg)?)?;
    let t = Instant::now();
    let mut session = rt.session(model, cfg).map_err(|e| guard.explain(e))?;
    guard.check()?;
    let load_ms = ms(t);

    let inputs: Vec<_> = session.inputs().iter().map(|o| tensor_info(o.name(), o.dtype())).collect();
    let outputs: Vec<_> = session.outputs().iter().map(|o| tensor_info(o.name(), o.dtype())).collect();
    let feeds = feeds(&session, &io.feeds)?;

    // `dump`: write the outputs (the last run only).
    let mut run = |label: &str, dump: bool| -> Result<(f64, bool)> {
        let t = Instant::now();
        let out = session
            .run(feeds.iter().map(|(n, v)| (n.as_str(), v)).collect::<Vec<_>>(), guard.run_options())
            .with_context(|| format!("{label} run on {}", cfg.backend))
            .map_err(|e| guard.explain(e))?;
        let elapsed = ms(t);
        let mut finite = true;
        let mut shapes = BTreeMap::new();
        let dump = io.dump.as_ref().filter(|_| dump);
        for (name, value) in out.iter() {
            if let Ok((shape, data)) = value.try_extract_tensor::<f32>() {
                finite &= data.iter().all(|v| v.is_finite());
                if let Some(dir) = dump {
                    std::fs::create_dir_all(dir)?;
                    let file = format!("{}_{}.f32", cfg.backend.id(), name.replace(['/', '\\', ':'], "_"));
                    std::fs::write(dir.join(&file), data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    shapes.insert(name.to_owned(), (file, shape.to_vec()));
                }
            }
        }
        if let Some(dir) = dump {
            std::fs::write(dir.join(format!("{}_shapes.json", cfg.backend.id())), serde_json::to_vec_pretty(&shapes)?)?;
        }
        Ok((elapsed, finite))
    };
    let (first_run_ms, _) = run("first", false)?;
    guard.check()?;
    let warm = io.runs.max(1);
    let mut times = Vec::with_capacity(warm);
    let mut outputs_finite = true;
    for k in 0..warm {
        let (t, finite) = run(&format!("warm run {}", k + 1), k + 1 == warm)?;
        guard.check()?;
        times.push(t);
        outputs_finite &= finite;
    }
    times.sort_by(f64::total_cmp);
    let mid = times.len() / 2;
    let run_ms = if times.len() % 2 == 1 { times[mid] } else { (times[mid - 1] + times[mid]) / 2.0 };
    let run_ms_min = times[0];

    let vram_peak = guard.vram_limit.map(|_| guard.take_vram_peak(0));
    let advisory = session.advisory().map(str::to_owned);
    Ok(ProbeReport {
        backend: cfg.backend,
        inputs,
        outputs,
        load_ms,
        first_run_ms,
        run_ms,
        run_ms_min,
        outputs_finite,
        vram_peak,
        advisory,
    })
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}
