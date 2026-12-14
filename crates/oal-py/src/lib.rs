//! Batched Python environment over the engine (build with maturin).
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;

/// Smoke test for the build path: a zeroed `[rows, 32]` float32 array.
#[pyfunction]
fn probe<'py>(py: Python<'py>, rows: usize) -> Bound<'py, PyArray2<f32>> {
    numpy::ndarray::Array2::<f32>::zeros((rows, 32)).into_pyarray(py)
}

#[pymodule]
fn oal_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probe, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
