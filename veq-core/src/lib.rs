use pyo3::prelude::*;

/// Native core of VeQ, imported in Python as `veq._core`.
#[pymodule]
mod _core {
    use pyo3::prelude::*;

    /// Smoke-test function; replaced by real ops later.
    #[pyfunction]
    fn hello_from_bin() -> String {
        "Hello from veq-core!".to_string()
    }
}
