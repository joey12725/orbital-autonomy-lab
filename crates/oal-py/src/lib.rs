//! `oal_engine`: the batched Python environment over the engine (build with maturin).
//!
//! A thin binding over [`oal_batch::BatchEnv`]. Every call that advances episodes or fills a
//! batch runs with the GIL released, on the environment's own rayon pool. Batch arrays are
//! handed to numpy without a copy: the core fills flat buffers once from `to_tensors`, and the
//! buffers become the arrays' memory. Every block shape comes from `oal_batch::layout::shapes`,
//! which reads the contract's tensor constants.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{Element, IntoPyArray, PyReadonlyArray1};
use oal_batch::generate::GeneratedEpisode;
use oal_batch::{layout, Batch, BatchEnv, BatchError, Controlled, EpisodeOutcome};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn to_py(e: BatchError) -> PyErr {
    match e {
        BatchError::Invalid(m) => PyValueError::new_err(m),
        BatchError::State(m) => PyRuntimeError::new_err(m),
        e @ BatchError::Episodes(_) => PyRuntimeError::new_err(format!(
            "{e}. The failed slots are done and have no outcome; the other episodes advanced. \
             Call observe() for the current batch and reset_episodes() to reuse a failed slot."
        )),
    }
}

fn shape_of(name: &str) -> Vec<usize> {
    layout::shapes()
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, s)| s)
        .expect("known block")
}

fn array<T: Element>(py: Python<'_>, v: Vec<T>, shape: Vec<usize>) -> PyResult<Py<PyAny>> {
    let a = ArrayD::from_shape_vec(IxDyn(&shape), v)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py).into_any().unbind())
}

fn block<T: Element>(py: Python<'_>, rows: usize, name: &str, v: Vec<T>) -> PyResult<Py<PyAny>> {
    let mut shape = vec![rows];
    shape.extend(shape_of(name));
    array(py, v, shape)
}

/// One decision batch in the contract's tensor layout (`OBS_SCHEMA`), plus `time_us`, the node-local observation time
/// of each row in microseconds (harness metadata, not a model input).
#[pyclass(module = "oal_engine", name = "Batch", frozen)]
struct PyBatch {
    rows: usize,
    #[pyo3(get)]
    keys: Py<PyAny>,
    #[pyo3(get)]
    self_job: Py<PyAny>,
    #[pyo3(get)]
    peers: Py<PyAny>,
    #[pyo3(get)]
    history: Py<PyAny>,
    #[pyo3(get)]
    candidates: Py<PyAny>,
    #[pyo3(get)]
    valid: Py<PyAny>,
    #[pyo3(get)]
    time_us: Py<PyAny>,
}

#[pymethods]
impl PyBatch {
    fn __len__(&self) -> usize {
        self.rows
    }

    fn __repr__(&self) -> String {
        format!("Batch(rows={})", self.rows)
    }
}

fn wrap(py: Python<'_>, b: Batch) -> PyResult<PyBatch> {
    let n = b.rows;
    Ok(PyBatch {
        rows: n,
        keys: block(py, n, "keys", b.keys)?,
        self_job: block(py, n, "self_job", b.self_job)?,
        peers: block(py, n, "peers", b.peers)?,
        history: block(py, n, "history", b.history)?,
        candidates: block(py, n, "candidates", b.candidates)?,
        valid: block(py, n, "valid", b.valid)?,
        time_us: array(py, b.time_us, vec![n])?,
    })
}

/// A one-dimensional integer array from any array-like, as `i64`.
fn int_vector(py: Python<'_>, obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<i64>> {
    let np = py.import("numpy")?;
    let a = np.call_method1("asarray", (obj,))?;
    let ndim: usize = a.getattr("ndim")?.extract()?;
    let size: usize = a.getattr("size")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "{what} must be one-dimensional, got {ndim} dimensions"
        )));
    }
    if size == 0 {
        return Ok(Vec::new());
    }
    let kind: String = a.getattr("dtype")?.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" {
        return Err(PyValueError::new_err(format!(
            "{what} must be integers, got dtype kind {kind:?}"
        )));
    }
    if kind == "u" {
        let max: u64 = a.call_method0("max")?.extract()?;
        if max > i64::MAX as u64 {
            return Err(PyValueError::new_err(format!(
                "{what} holds a value above 2**63"
            )));
        }
    }
    let a = a.call_method1("astype", ("int64",))?;
    let ro: PyReadonlyArray1<'_, i64> = a.extract()?;
    Ok(ro.as_array().to_vec())
}

fn seed_vector(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(ro) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        return Ok(ro
            .as_slice()
            .map_or_else(|_| ro.as_array().to_vec(), |s| s.to_vec()));
    }
    let np = py.import("numpy")?;
    let a = np.call_method1("asarray", (obj,))?;
    let size: usize = a.getattr("size")?.extract()?;
    let ndim: usize = a.getattr("ndim")?.extract()?;
    if ndim != 1 && size != 0 {
        return Err(PyValueError::new_err("seeds must be one-dimensional"));
    }
    if size == 0 {
        return Ok(Vec::new());
    }
    let kind: String = a.getattr("dtype")?.getattr("kind")?.extract()?;
    match kind.as_str() {
        "u" => {}
        "i" => {
            let min: i64 = a.call_method0("min")?.extract()?;
            if min < 0 {
                return Err(PyValueError::new_err("seeds must be non-negative"));
            }
        }
        // Python ints above 2**63 arrive as an object array.
        "O" => {
            let v: Vec<u64> = obj.extract()?;
            return Ok(v);
        }
        k => {
            return Err(PyValueError::new_err(format!(
                "seeds must be integers, got dtype kind {k:?}"
            )))
        }
    }
    let a = a.call_method1("astype", ("uint64",))?;
    let ro: PyReadonlyArray1<'_, u64> = a.extract()?;
    Ok(ro.as_array().to_vec())
}

fn choice_vector(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<i16>> {
    if let Ok(ro) = obj.extract::<PyReadonlyArray1<'_, i16>>() {
        return Ok(ro
            .as_slice()
            .map_or_else(|_| ro.as_array().to_vec(), |s| s.to_vec()));
    }
    int_vector(py, obj, "choices")?
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            i16::try_from(c).map_err(|_| {
                PyValueError::new_err(format!("row {i}: choice {c} is not -1 or a menu index"))
            })
        })
        .collect()
}

fn index_vector(py: Python<'_>, obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<usize>> {
    if let Ok(ro) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return ro
            .as_array()
            .iter()
            .map(|&i| {
                usize::try_from(i)
                    .map_err(|_| PyValueError::new_err(format!("{what}: {i} is negative")))
            })
            .collect();
    }
    int_vector(py, obj, what)?
        .into_iter()
        .map(|i| {
            usize::try_from(i)
                .map_err(|_| PyValueError::new_err(format!("{what}: {i} is negative")))
        })
        .collect()
}

fn controlled_of(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Controlled> {
    let Some(obj) = obj else {
        return Ok(Controlled::All);
    };
    if obj.is_none() {
        return Ok(Controlled::All);
    }
    if let Ok(s) = obj.cast::<PyString>() {
        let s = s.to_str()?;
        return if s == "all" {
            Ok(Controlled::All)
        } else {
            Err(PyValueError::new_err(format!(
                "controlled must be \"all\" or a list of roles, got {s:?}"
            )))
        };
    }
    let roles: Vec<String> = obj
        .extract()
        .map_err(|_| PyValueError::new_err("controlled must be \"all\" or a list of role names"))?;
    Ok(Controlled::Roles(
        roles.into_iter().collect::<BTreeSet<_>>(),
    ))
}

fn overrides_of(obj: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<String>> {
    let mut out = Vec::new();
    if let Some(d) = obj {
        for (k, v) in d.iter() {
            let key: String = k.extract()?;
            let value = if v.is_instance_of::<PyBool>() {
                if v.extract::<bool>()? {
                    "true"
                } else {
                    "false"
                }
                .to_string()
            } else {
                v.str()?.to_str()?.to_string()
            };
            out.push(format!("{key}={value}"));
        }
    }
    out.sort();
    Ok(out)
}

/// Many independent episodes of one manifest behind one decision batch.
///
/// `BatchEnv(manifest, num_episodes, controlled="all", workers=0, overrides=None)`.
/// `manifest` is a path or TOML text, or a list of `num_episodes` of them, one per slot (slot
/// `i` then runs exactly as the single slot of `BatchEnv(manifest[i], 1, ...)` would, with
/// episode `i` in its keys and outcome; `overrides` apply to every one); `controlled` is "all" or a list of roles (an empty list
/// leaves every node to the manifest's rule policy); `workers=0` uses every logical CPU;
/// `overrides` maps dotted manifest keys to values, for example
/// `{"scenario.params.return_window_s": 12, "policy.default": "local_only"}`.
#[pyclass(module = "oal_engine", name = "BatchEnv")]
struct PyBatchEnv {
    inner: Mutex<BatchEnv>,
    rust_ns: Mutex<u128>,
    num_episodes: usize,
    workers: usize,
}

impl PyBatchEnv {
    /// Runs `f` on the core with the GIL released and adds its time to `rust_seconds`.
    fn detached<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut BatchEnv) -> T + Send,
    ) -> PyResult<T> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("this BatchEnv is in use by another thread"))?;
        let env: &mut BatchEnv = &mut guard;
        let (out, ns) = py.detach(move || {
            let t = Instant::now();
            let out = f(env);
            (out, t.elapsed().as_nanos())
        });
        if let Ok(mut total) = self.rust_ns.lock() {
            *total += ns;
        }
        Ok(out)
    }

    fn held<T>(&self, f: impl FnOnce(&mut BatchEnv) -> T) -> PyResult<T> {
        let mut guard = self
            .inner
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("this BatchEnv is in use by another thread"))?;
        Ok(f(&mut guard))
    }
}

#[pymethods]
impl PyBatchEnv {
    #[new]
    #[pyo3(signature = (manifest, num_episodes, controlled = None, workers = 0, overrides = None))]
    fn new(
        py: Python<'_>,
        manifest: &Bound<'_, PyAny>,
        num_episodes: usize,
        controlled: Option<&Bound<'_, PyAny>>,
        workers: usize,
        overrides: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let sets = overrides_of(overrides)?;
        let controlled = controlled_of(controlled)?;
        let env = if let Ok(one) = manifest.cast::<PyString>() {
            let loaded =
                oal_batch::load_manifest(one.to_str()?, &sets).map_err(PyValueError::new_err)?;
            BatchEnv::new(loaded, num_episodes, controlled, workers).map_err(to_py)?
        } else if let Ok(ep) = manifest.extract::<PyRef<'_, PySplitEpisode>>() {
            BatchEnv::new_arc(
                Arc::clone(&ep.inner.loaded),
                num_episodes,
                controlled,
                workers,
            )
            .map_err(to_py)?
        } else if let Ok(eps) = extract_episodes(manifest) {
            if eps.len() != num_episodes {
                return Err(PyValueError::new_err(format!(
                    "{} manifests for {num_episodes} episodes",
                    eps.len()
                )));
            }
            BatchEnv::new_mixed_arc(eps, controlled, workers).map_err(to_py)?
        } else {
            let texts: Vec<String> = manifest.extract().map_err(|_| {
                PyValueError::new_err("manifest must be a path, TOML text, or a list of them")
            })?;
            if texts.len() != num_episodes {
                return Err(PyValueError::new_err(format!(
                    "{} manifests for {num_episodes} episodes",
                    texts.len()
                )));
            }
            let loaded = py
                .detach(|| {
                    texts
                        .iter()
                        .map(|t| oal_batch::load_manifest(t, &sets))
                        .collect::<Result<Vec<_>, _>>()
                })
                .map_err(PyValueError::new_err)?;
            BatchEnv::new_mixed(loaded, controlled, workers).map_err(to_py)?
        };
        Ok(PyBatchEnv {
            workers: env.workers(),
            num_episodes,
            inner: Mutex::new(env),
            rust_ns: Mutex::new(0),
        })
    }

    /// Starts every slot from `seeds` (u64[E]) and advances each to its first barrier.
    fn reset(&self, py: Python<'_>, seeds: &Bound<'_, PyAny>) -> PyResult<PyBatch> {
        let seeds = seed_vector(py, seeds)?;
        let b = self
            .detached(py, move |e| e.reset(&seeds))?
            .map_err(to_py)?;
        wrap(py, b)
    }

    /// Replaces every slot's manifest from pre-resolved `SplitEpisode` objects (reusing the
    /// thread pool) and starts every slot from `seeds` (u64[E]).
    fn reset_mixed(
        &self,
        py: Python<'_>,
        episodes: &Bound<'_, PyAny>,
        seeds: &Bound<'_, PyAny>,
    ) -> PyResult<PyBatch> {
        let loaded = extract_episodes(episodes)?;
        let seeds = seed_vector(py, seeds)?;
        let b = self
            .detached(py, move |e| e.reset_mixed(loaded, &seeds))?
            .map_err(to_py)?;
        wrap(py, b)
    }

    /// Restarts the listed slots from new seeds and returns the whole current batch.
    fn reset_episodes(
        &self,
        py: Python<'_>,
        indices: &Bound<'_, PyAny>,
        seeds: &Bound<'_, PyAny>,
    ) -> PyResult<PyBatch> {
        let idx = index_vector(py, indices, "indices")?;
        let seeds = seed_vector(py, seeds)?;
        let b = self
            .detached(py, move |e| e.reset_episodes(&idx, &seeds))?
            .map_err(to_py)?;
        wrap(py, b)
    }

    /// Applies one choice (i16, -1 to abstain) per row of the previous batch, then advances
    /// every unfinished episode to its next barrier or its end.
    fn step(&self, py: Python<'_>, choices: &Bound<'_, PyAny>) -> PyResult<PyBatch> {
        let choices = choice_vector(py, choices)?;
        let b = self
            .detached(py, move |e| e.step(&choices))?
            .map_err(to_py)?;
        wrap(py, b)
    }

    /// The current batch without advancing. Required after `restore`.
    fn observe(&self, py: Python<'_>) -> PyResult<PyBatch> {
        let b = self.detached(py, |e| e.observe())?;
        wrap(py, b)
    }

    /// Outcomes of the episodes that ended since the last call, as numpy arrays by key.
    fn outcomes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = self.detached(py, |e| e.outcomes())?;
        outcome_dict(py, &out)
    }

    /// Compact outcomes for fork continuations: for each ended slot `ep`, returns
    /// `(episode, split_share, hard_violations, digest, Option<(qualifying, crossed)>)`
    /// looking up only `focal_keys[ep]` instead of building a Python dict for every decision.
    #[allow(clippy::type_complexity)]
    fn fork_outcomes(
        &self,
        py: Python<'_>,
        focal_keys: Vec<(u32, u32)>,
    ) -> PyResult<Vec<(usize, f64, u64, String, Option<(bool, bool)>)>> {
        let out = self.detached(py, |e| e.outcomes())?;
        let mut rows = Vec::with_capacity(out.len());
        for o in out {
            let label = focal_keys.get(o.episode).and_then(|&(node, seq)| {
                o.decision_outcomes
                    .iter()
                    .find(|d| d.node.0 == node && d.seq == seq)
                    .map(|d| (d.qualifying, d.executor_crossed_reserve))
            });
            rows.push((o.episode, o.split_share, o.hard_violations, o.digest, label));
        }
        Ok(rows)
    }

    /// Canonical JSON of the local records of the current batch, one string per row.
    #[pyo3(signature = (rows = None))]
    fn records_json(
        &self,
        py: Python<'_>,
        rows: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let rows = match rows {
            Some(r) if !r.is_none() => Some(index_vector(py, r, "rows")?),
            _ => None,
        };
        self.held(|e| e.records_json(rows.as_deref()))?
            .map_err(to_py)
    }

    /// What a rule policy chooses on each row of the current batch (i16), `name` or, when
    /// omitted, the manifest's policy for the row's role.
    #[pyo3(signature = (name = None))]
    fn rule_choices(&self, py: Python<'_>, name: Option<&str>) -> PyResult<Py<PyAny>> {
        let v = self.held(|e| e.rule_choices(name))?.map_err(to_py)?;
        let n = v.len();
        array(py, v, vec![n])
    }

    /// Steps every unfinished slot to terminal with `name` (or the manifest's rule policy)
    /// inside Rust without building intermediate observation batches. Returns total decisions.
    #[pyo3(signature = (name = None))]
    fn run_to_end_with_rule(&self, py: Python<'_>, name: Option<String>) -> PyResult<u64> {
        self.detached(py, move |e| e.run_to_end_with_rule(name.as_deref()))?
            .map_err(to_py)
    }

    /// Restores and reseeds multiple slots from a list of unique snapshot blobs and a plan of
    /// `(episode, blob_index, salt)` tuples in one native call.
    fn restore_many(
        &self,
        py: Python<'_>,
        blobs: Vec<Vec<u8>>,
        plan: Vec<(usize, usize, u64)>,
    ) -> PyResult<()> {
        self.detached(py, move |e| e.restore_many(&blobs, &plan))?
            .map_err(to_py)
    }

    /// The serialized engine of one slot.
    fn snapshot<'py>(&self, py: Python<'py>, episode: usize) -> PyResult<Bound<'py, PyBytes>> {
        let blob = self.held(|e| e.snapshot(episode))?.map_err(to_py)?;
        Ok(PyBytes::new(py, &blob))
    }

    /// Replaces one slot by a snapshot. Call `observe()` before the next `step`.
    fn restore(&self, py: Python<'_>, episode: usize, blob: &Bound<'_, PyBytes>) -> PyResult<()> {
        let blob = blob.as_bytes().to_vec();
        self.detached(py, move |e| e.restore(episode, &blob))?
            .map_err(to_py)
    }

    /// Re-keys every exogenous random draw one slot makes from now on. Salt 0 is the episode's
    /// own future; the same salt gives the same future.
    fn reseed_future(&self, episode: usize, salt: u64) -> PyResult<()> {
        self.held(|e| e.reseed_future(episode, salt))?
            .map_err(to_py)
    }

    /// Values every candidate of one eligible row of slot `episode` by forks and picks one,
    /// without changing the slot (`oal_batch::placement`). `row` indexes the slot's own rows of
    /// the current batch; `fixed` is a list of (row, choice) of earlier rows of the barrier;
    /// `salts` is the block (never 0); `eligible` lists the asset IDs whose rows are planned;
    /// `depth` 1 values candidates by the rule to the end, 2 by one-step lookahead to the end;
    /// `reuse=False` runs every continuation even when another salt's run stands for it (the
    /// values are the same; it exists to check that). Returns a dict: `candidates`, `rule`, `shares` and `hard` ([candidate][salt]),
    /// `digests`, `means`, `unsafe`, `pick`, `empty_safe` and `stats`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (episode, row, fixed, rule, salts, eligible, depth, reuse = true))]
    fn plan_row<'py>(
        &self,
        py: Python<'py>,
        episode: usize,
        row: usize,
        fixed: Vec<(usize, i16)>,
        rule: &str,
        salts: Vec<u64>,
        eligible: Vec<u32>,
        depth: u8,
        reuse: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rule = rule.to_string();
        let (plan, stats) = self
            .detached(py, move |e| {
                e.plan_row(episode, row, &fixed, &rule, &salts, &eligible, depth, reuse)
            })?
            .map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("candidates", plan.candidates.clone())?;
        d.set_item("rule", plan.rule)?;
        let shares: Vec<Vec<f64>> = plan
            .leaves
            .iter()
            .map(|v| v.iter().map(|l| l.split_share).collect())
            .collect();
        let hard: Vec<Vec<u64>> = plan
            .leaves
            .iter()
            .map(|v| v.iter().map(|l| l.hard_violations).collect())
            .collect();
        let digests: Vec<Vec<String>> = plan
            .leaves
            .iter()
            .map(|v| v.iter().map(|l| l.digest.clone()).collect())
            .collect();
        d.set_item("shares", shares)?;
        d.set_item("hard", hard)?;
        d.set_item("digests", digests)?;
        d.set_item("means", plan.means.clone())?;
        d.set_item("unsafe", plan.unsafe_.clone())?;
        d.set_item("pick", plan.pick)?;
        d.set_item("empty_safe", plan.empty_safe)?;
        let st = PyDict::new(py);
        st.set_item("rule_rollouts", stats.rule_rollouts)?;
        st.set_item("continuations", stats.continuations)?;
        st.set_item("inner_decisions", stats.inner_decisions)?;
        st.set_item("inner_changed", stats.inner_changed)?;
        st.set_item("inner_unsafe", stats.inner_unsafe)?;
        st.set_item("inner_empty_safe", stats.inner_empty_safe)?;
        st.set_item("hard_violation_forks", stats.hard_violation_forks)?;
        st.set_item("reused", stats.reused)?;
        st.set_item("shadowed", stats.shadowed)?;
        st.set_item(
            "reseeds",
            stats.reseeds.into_iter().collect::<Vec<(u64, u64)>>(),
        )?;
        d.set_item("stats", st)?;
        Ok(d)
    }

    /// bool[E]: the slot has ended, failed, or was never reset.
    #[getter]
    fn done(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let v = self.held(|e| e.done())?;
        let n = v.len();
        array(py, v, vec![n])
    }

    /// i16 per row of the batch passed to the last `step`: the menu index actually applied
    /// after revalidation and fallback, or -1 when no menu entry was applied.
    #[getter]
    fn last_applied(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let v = self.held(|e| e.last_applied().to_vec())?;
        let n = v.len();
        array(py, v, vec![n])
    }

    #[getter]
    fn num_episodes(&self) -> usize {
        self.num_episodes
    }

    /// Worker threads in this environment's pool.
    #[getter]
    fn workers(&self) -> usize {
        self.workers
    }

    /// Wall seconds spent inside the Rust core with the GIL released, summed over calls.
    #[getter]
    fn rust_seconds(&self) -> f64 {
        self.rust_ns.lock().map_or(0.0, |t| *t as f64 / 1e9)
    }

    #[getter]
    fn scenario(&self) -> PyResult<String> {
        self.held(|e| e.loaded().scenario.name.clone())
    }

    /// Digest of the manifest's scenario, population, fidelity and policy blocks (slot 0's
    /// when each slot has its own manifest).
    #[getter]
    fn physics_digest(&self) -> PyResult<String> {
        self.held(|e| format!("{}", e.loaded().digests.physics))
    }

    /// The physics digest of each slot's manifest (one entry per slot).
    #[getter]
    fn physics_digests(&self) -> PyResult<Vec<String>> {
        self.held(|e| {
            (0..e.num_episodes())
                .map(|i| format!("{}", e.loaded_of(i).expect("slot").digests.physics))
                .collect()
        })
    }

    #[getter]
    fn schema_digest(&self) -> String {
        layout::schema_digest()
    }

    /// The layout document as JSON (`oal_contract::tensor::layout_json`).
    #[getter]
    fn layout_json(&self) -> String {
        layout::layout_json()
    }

    /// Column names per float block: `{"self_job": [...], "peers": [...], ...}`.
    #[getter]
    fn feature_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        feature_dict(py)
    }

    /// Shape of one row of each block, without the batch axis.
    #[getter]
    fn shapes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        shape_dict(py)
    }

    fn __repr__(&self) -> String {
        let scenario = self.scenario().unwrap_or_else(|_| "<busy>".into());
        format!(
            "BatchEnv(scenario={:?}, num_episodes={}, workers={})",
            scenario, self.num_episodes, self.workers
        )
    }
}

fn feature_dict(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (block, cols) in layout::feature_names() {
        d.set_item(block, PyList::new(py, cols)?)?;
    }
    Ok(d)
}

fn shape_dict(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (block, shape) in layout::shapes() {
        d.set_item(block, PyTuple::new(py, shape)?)?;
    }
    Ok(d)
}

/// Reads one integer column of an episode outcome.
type CountOf = fn(&EpisodeOutcome) -> i64;

fn outcome_dict<'py>(py: Python<'py>, out: &[EpisodeOutcome]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let n = out.len();
    let i64s = |f: fn(&EpisodeOutcome) -> i64| out.iter().map(f).collect::<Vec<i64>>();
    let f64s = |f: fn(&EpisodeOutcome) -> f64| out.iter().map(f).collect::<Vec<f64>>();
    d.set_item("episode", array(py, i64s(|o| o.episode as i64), vec![n])?)?;
    d.set_item(
        "seed",
        array(
            py,
            out.iter().map(|o| o.seed).collect::<Vec<u64>>(),
            vec![n],
        )?,
    )?;
    d.set_item("split_share", array(py, f64s(|o| o.split_share), vec![n])?)?;
    d.set_item(
        "on_time_share",
        array(py, f64s(|o| o.on_time_share), vec![n])?,
    )?;
    d.set_item(
        "offered_value",
        array(py, f64s(|o| o.offered_value), vec![n])?,
    )?;
    let counts: [(&str, CountOf); 11] = [
        ("decisions", |o| o.decisions as i64),
        ("fallbacks", |o| o.fallbacks as i64),
        ("hard_violations", |o| o.hard_violations as i64),
        ("abstentions", |o| o.abstentions as i64),
        ("stale_choices", |o| o.stale_choices as i64),
        ("timed_out", |o| o.timed_out as i64),
        ("end_time_us", |o| o.end_time_us),
        ("split_delivered", |o| o.split_delivered as i64),
        ("on_time_cohort", |o| o.on_time_cohort as i64),
        ("cohort_jobs", |o| o.cohort_jobs as i64),
        ("duplicate_receipts", |o| o.duplicate_receipts as i64),
    ];
    for (k, f) in counts {
        d.set_item(k, array(py, i64s(f), vec![n])?)?;
    }
    let np = py.import("numpy")?;
    let digests: Vec<&str> = out.iter().map(|o| o.digest.as_str()).collect();
    let kw = PyDict::new(py);
    kw.set_item("dtype", "U64")?;
    d.set_item("digest", np.call_method("array", (digests,), Some(&kw))?)?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", "O")?;
    let labels = np.call_method("empty", (n,), Some(&kw))?;
    for (i, o) in out.iter().enumerate() {
        let m = PyDict::new(py);
        for ((node, seq), (qualifying, crossed)) in o.decision_map() {
            m.set_item((node.0, seq), (qualifying, crossed))?;
        }
        labels.set_item(i, m)?;
    }
    d.set_item("decision_outcomes", labels)?;
    Ok(d)
}

/// One resolved split or judgment episode generated in process by `SplitFamilies.episode` or
/// `JudgmentFamily.episode_with_text`, through the generator's TOML text path (rendered and parsed
/// once inside the generator, never by `BatchEnv` again).
#[pyclass(module = "oal_engine", name = "SplitEpisode", frozen)]
struct PySplitEpisode {
    inner: GeneratedEpisode,
}

#[pymethods]
impl PySplitEpisode {
    #[getter]
    fn physics_digest(&self) -> String {
        format!("{}", self.inner.loaded.digests.physics)
    }

    #[getter]
    fn role_assets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (role, &asset) in &self.inner.roles {
            d.set_item(role, asset)?;
        }
        Ok(d)
    }

    #[getter]
    fn all_assets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (role, &asset) in &self.inner.all_assets {
            d.set_item(role, asset)?;
        }
        Ok(d)
    }

    #[getter]
    fn text(&self) -> Option<&str> {
        self.inner.text.as_deref()
    }

    fn focal_job(&self, job_id: u64) -> PyResult<(String, i64, u32)> {
        self.inner.focal_job(job_id).map_err(PyValueError::new_err)
    }
}

fn extract_episodes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Arc<oal_batch::Loaded>>> {
    let list = obj.cast::<PyList>()?;
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        let ep: PyRef<'_, PySplitEpisode> = item.extract()?;
        out.push(Arc::clone(&ep.inner.loaded));
    }
    Ok(out)
}

/// The split families of one directory, loaded once, generating parents in process.
///
/// `SplitFamilies(families_dir).manifest(family, regime, seed)` returns exactly the text
/// `oal episode --families DIR --family F --regime R --seed S` prints, with the GIL released.
#[pyclass(module = "oal_engine", name = "SplitFamilies", frozen)]
struct PySplitFamilies {
    inner: oal_batch::generate::SplitFamilies,
}

#[pymethods]
impl PySplitFamilies {
    #[new]
    fn new(py: Python<'_>, families_dir: &str) -> PyResult<Self> {
        let dir = std::path::PathBuf::from(families_dir);
        let inner = py
            .detach(|| oal_batch::generate::SplitFamilies::load(&dir))
            .map_err(PyValueError::new_err)?;
        Ok(PySplitFamilies { inner })
    }

    /// The generated manifest text of one parent.
    fn manifest(&self, py: Python<'_>, family: &str, regime: &str, seed: u64) -> PyResult<String> {
        py.detach(|| self.inner.manifest_text(family, regime, seed))
            .map_err(PyRuntimeError::new_err)
    }

    /// A pre-resolved `SplitEpisode` generated in process (the generator's TOML text path,
    /// parsed once; no subprocess and no second parse by `BatchEnv`).
    #[pyo3(signature = (family, regime, seed, overrides = None))]
    fn episode(
        &self,
        py: Python<'_>,
        family: &str,
        regime: &str,
        seed: u64,
        overrides: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PySplitEpisode> {
        let sets = overrides_of(overrides)?;
        let inner = py
            .detach(|| self.inner.episode_loaded(family, regime, seed, &sets))
            .map_err(PyRuntimeError::new_err)?;
        Ok(PySplitEpisode { inner })
    }

    /// A pre-resolved `SplitEpisode` with exact manifest text attached (for hashing/provenance).
    #[pyo3(signature = (family, regime, seed, overrides = None))]
    fn episode_with_text(
        &self,
        py: Python<'_>,
        family: &str,
        regime: &str,
        seed: u64,
        overrides: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PySplitEpisode> {
        let sets = overrides_of(overrides)?;
        let inner = py
            .detach(|| self.inner.episode_with_text(family, regime, seed, &sets))
            .map_err(PyRuntimeError::new_err)?;
        Ok(PySplitEpisode { inner })
    }
}

/// Experiment C's judgment family loaded once, generating cells in process identically to
/// `oal-judgment manifest`.
#[pyclass(module = "oal_engine", name = "JudgmentFamily", frozen)]
struct PyJudgmentFamily {
    inner: oal_batch::generate::JudgmentFamilies,
}

#[pymethods]
impl PyJudgmentFamily {
    #[new]
    fn new(py: Python<'_>, family_path: &str) -> PyResult<Self> {
        let p = std::path::PathBuf::from(family_path);
        let inner = py
            .detach(|| oal_batch::generate::JudgmentFamilies::load(&p))
            .map_err(PyValueError::new_err)?;
        Ok(PyJudgmentFamily { inner })
    }

    /// The generated manifest text of one cell (identical to `oal-judgment manifest`).
    fn manifest(&self, py: Python<'_>, cell: &str, parent: u64) -> PyResult<String> {
        py.detach(|| self.inner.manifest_text(cell, parent))
            .map_err(PyRuntimeError::new_err)
    }

    /// A pre-resolved `SplitEpisode` with exact manifest text attached.
    #[pyo3(signature = (cell, parent, overrides = None))]
    fn episode_with_text(
        &self,
        py: Python<'_>,
        cell: &str,
        parent: u64,
        overrides: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PySplitEpisode> {
        let sets = overrides_of(overrides)?;
        let inner = py
            .detach(|| self.inner.episode_with_text(cell, parent, &sets))
            .map_err(PyRuntimeError::new_err)?;
        Ok(PySplitEpisode { inner })
    }
}

/// Rule policy names a manifest may give.
#[pyfunction]
fn rule_policies() -> Vec<&'static str> {
    oal_batch::rule_policies().to_vec()
}

/// Column names per float block of the layout, in layout order.
#[pyfunction]
fn feature_names(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    feature_dict(py)
}

/// Shape of one row of each block of the layout, without the batch axis.
#[pyfunction]
fn shapes(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    shape_dict(py)
}

/// The tensor layout as built, as JSON: schema, digest, value range, and every block's dtype,
/// shape and ordered columns with meaning and scale.
#[pyfunction]
fn layout_json() -> String {
    layout::layout_json()
}

/// The digest of the tensor layout.
#[pyfunction]
fn schema_digest() -> String {
    layout::schema_digest()
}

fn record_of(record_json: &str) -> PyResult<oal_contract::LocalRecord> {
    oal_contract::from_json(record_json).map_err(PyValueError::new_err)
}

/// The record a learner under `treatment` sees, as record JSON: `full` (unchanged), `no_fresh`
/// or `no_msgs`. This is `oal_policy::ablation::project`, the one projection Experiment C's
/// treatments use (`oal-judgment rows` applies it to the focal records, and an ablated rule spec
/// such as `edf_pull_age[b=0.5]+no_fresh` decides on it), exposed so that Python consumers
/// project with that function and never with a copy of it.
#[pyfunction]
fn project_record(record_json: &str, treatment: &str) -> PyResult<String> {
    let r = record_of(record_json)?;
    let p = oal_policy::ablation::project(&r, treatment).map_err(PyValueError::new_err)?;
    Ok(oal_contract::to_json(&p))
}

/// The contract tensors of one record (`oal_contract::to_tensors`, the encoding of every batch
/// row) as a dict of numpy arrays without the batch axis: `self_job`, `peers`, `history`,
/// `candidates` (float32, padding included) and `valid` (bool mask).
#[pyfunction]
fn record_tensors<'py>(py: Python<'py>, record_json: &str) -> PyResult<Bound<'py, PyDict>> {
    let t = oal_contract::to_tensors(&record_of(record_json)?);
    let d = PyDict::new(py);
    d.set_item(
        "self_job",
        array(py, t.self_job.to_vec(), shape_of("self_job"))?,
    )?;
    let flat = |rows: &[&[f32]]| {
        rows.iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<f32>>()
    };
    let peers: Vec<&[f32]> = t.peers.iter().map(|r| &r[..]).collect();
    d.set_item("peers", array(py, flat(&peers), shape_of("peers"))?)?;
    let history: Vec<&[f32]> = t.history.iter().map(|r| &r[..]).collect();
    d.set_item("history", array(py, flat(&history), shape_of("history"))?)?;
    let cands: Vec<&[f32]> = t.candidates.iter().map(|r| &r[..]).collect();
    d.set_item(
        "candidates",
        array(py, flat(&cands), shape_of("candidates"))?,
    )?;
    d.set_item("valid", array(py, t.valid.to_vec(), shape_of("valid"))?)?;
    Ok(d)
}

/// The menu index rule `spec` chooses on a record (`oal_policy::by_name`; an ablated spec
/// decides on the projected record), -1 when it abstains.
#[pyfunction]
fn rule_choice(spec: &str, record_json: &str) -> PyResult<i64> {
    let r = record_of(record_json)?;
    let mut p = oal_policy::by_name(spec)
        .ok_or_else(|| PyValueError::new_err(format!("unknown rule spec `{spec}`")))?;
    Ok(p.decide(&r).candidate.map_or(-1, i64::from))
}

#[pymodule]
fn oal_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBatchEnv>()?;
    m.add_class::<PyBatch>()?;
    m.add_class::<PySplitFamilies>()?;
    m.add_class::<PySplitEpisode>()?;
    m.add_class::<PyJudgmentFamily>()?;
    m.add_function(wrap_pyfunction!(rule_policies, m)?)?;
    m.add_function(wrap_pyfunction!(feature_names, m)?)?;
    m.add_function(wrap_pyfunction!(shapes, m)?)?;
    m.add_function(wrap_pyfunction!(layout_json, m)?)?;
    m.add_function(wrap_pyfunction!(schema_digest, m)?)?;
    m.add_function(wrap_pyfunction!(project_record, m)?)?;
    m.add_function(wrap_pyfunction!(record_tensors, m)?)?;
    m.add_function(wrap_pyfunction!(rule_choice, m)?)?;
    m.add("OBS_SCHEMA", layout::OBS_SCHEMA)?;
    m.add("ABSTAIN", oal_batch::ABSTAIN)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
