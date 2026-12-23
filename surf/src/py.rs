use std::path::{Path, PathBuf};

use numpy::ndarray::{Array2, Array3};
use numpy::{Complex64 as NpComplex64, IntoPyArray, PyArray1, PyArray2, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::analysis::{
    HAAR_HALF_WIDTHS, StackedConfig, build_haar_dwt_kernel, compute_stacked_plots, haar_convolve,
    load_ss_4class, load_ss_binary_dwt, map_signal, ortho_haar_specs, quantify_region_energy,
};
use crate::haar::Complex64;

fn to_py_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

fn to_np_complex<'py>(py: Python<'py>, vals: &[Complex64]) -> Bound<'py, PyArray1<NpComplex64>> {
    let v: Vec<NpComplex64> = vals.iter().map(|z| NpComplex64::new(z.re, z.im)).collect();
    v.into_pyarray(py)
}

#[pyfunction]
#[pyo3(name = "map_signal", signature = (seq, mapping=0))]
fn py_map_signal<'py>(
    py: Python<'py>,
    seq: &str,
    mapping: usize,
) -> PyResult<(String, Bound<'py, PyArray1<NpComplex64>>)> {
    let (clean, sig) = map_signal(seq, mapping).map_err(to_py_err)?;
    Ok((clean, to_np_complex(py, &sig)))
}

#[pyfunction]
#[pyo3(name = "haar_kernel", signature = (half_width, component="detail"))]
fn py_haar_kernel<'py>(
    py: Python<'py>,
    half_width: usize,
    component: &str,
) -> PyResult<Bound<'py, PyArray1<NpComplex64>>> {
    let is_approx = match component {
        "approx" => true,
        "detail" => false,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown component: {component}"
            )));
        }
    };
    let k = build_haar_dwt_kernel(half_width, is_approx);
    Ok(to_np_complex(py, &k))
}

#[pyfunction]
#[pyo3(name = "haar_convolve", signature = (seq, half_width, component="detail", mapping=0))]
#[allow(clippy::type_complexity)]
fn py_haar_convolve<'py>(
    py: Python<'py>,
    seq: &str,
    half_width: usize,
    component: &str,
    mapping: usize,
) -> PyResult<(
    String,
    Bound<'py, PyArray1<NpComplex64>>,
    Bound<'py, PyArray1<NpComplex64>>,
    Bound<'py, PyArray1<NpComplex64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let is_approx = match component {
        "approx" => true,
        "detail" => false,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown component: {component}"
            )));
        }
    };
    let (clean, sig) = map_signal(seq, mapping).map_err(to_py_err)?;
    let kernel = build_haar_dwt_kernel(half_width, is_approx);
    let (conv, energy) = haar_convolve(&sig, half_width, is_approx);
    Ok((
        clean,
        to_np_complex(py, &sig),
        to_np_complex(py, &kernel),
        to_np_complex(py, &conv),
        energy.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(name = "ortho_haar_specs")]
fn py_ortho_haar_specs() -> (Vec<i64>, Vec<&'static str>, Vec<usize>) {
    let (scales, kernels) = ortho_haar_specs();
    (scales, kernels, HAAR_HALF_WIDTHS.to_vec())
}

#[pyfunction]
#[pyo3(name = "region_energy", signature = (fasta, specs, gff=None))]
fn py_region_energy<'py>(
    py: Python<'py>,
    fasta: &str,
    specs: Vec<(String, f64)>,
    gff: Option<&str>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let parsed: Vec<(bool, f64)> = specs
        .iter()
        .map(|(c, p)| match c.as_str() {
            "approx" => Ok((true, *p)),
            "detail" => Ok((false, *p)),
            _ => Err(PyValueError::new_err(format!("Unknown component: {c}"))),
        })
        .collect::<PyResult<_>>()?;
    let rows = py
        .detach(|| quantify_region_energy(Path::new(fasta), gff.map(Path::new), &parsed))
        .map_err(to_py_err)?;
    let mut out = Vec::with_capacity(rows.len());
    for r in rows {
        let d = PyDict::new(py);
        d.set_item("component", if r.is_approx { "approx" } else { "detail" })?;
        d.set_item("period", r.period)?;
        d.set_item("genome_mean_energy", r.genome_mean)?;
        d.set_item("exon_mean_energy", r.exon_mean)?;
        d.set_item("intron_mean_energy", r.intron_mean)?;
        d.set_item("ss5_mean_energy", r.ss5_mean)?;
        d.set_item("ss3_mean_energy", r.ss3_mean)?;
        d.set_item("genome_bp", r.genome_bp)?;
        d.set_item("exon_bp", r.exon_bp)?;
        d.set_item("intron_bp", r.intron_bp)?;
        d.set_item("ss5_bp", r.ss5_bp)?;
        d.set_item("ss3_bp", r.ss3_bp)?;
        out.push(d);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "load_ss_4class", signature = (fasta, gff, fit_samples=2000, eval_samples=0, seed=0, extra_half_width=0, shuffle_introns=false))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_load_ss_4class<'py>(
    py: Python<'py>,
    fasta: &str,
    gff: &str,
    fit_samples: usize,
    eval_samples: usize,
    seed: u64,
    extra_half_width: usize,
    shuffle_introns: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i8>>,
)> {
    let data = py
        .detach(|| {
            load_ss_4class(
                Path::new(fasta),
                Path::new(gff),
                fit_samples,
                eval_samples,
                seed,
                extra_half_width,
                shuffle_introns,
            )
        })
        .map_err(to_py_err)?;
    let n_fit = data.y_fit.len();
    let n_eval = data.y_eval.len();
    let x_fit = Array2::from_shape_vec((n_fit, data.dim), data.x_fit)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    let x_eval = Array2::from_shape_vec((n_eval, data.dim), data.x_eval)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py);
    Ok((
        x_fit,
        data.y_fit.into_pyarray(py),
        x_eval,
        data.y_eval.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(name = "load_ss_binary_dwt", signature = (fasta, gff, fit_samples=5000, eval_samples=5000, seed=0, paired_offsets=vec![0]))]
#[allow(clippy::type_complexity)]
fn py_load_ss_binary_dwt<'py>(
    py: Python<'py>,
    fasta: &str,
    gff: &str,
    fit_samples: usize,
    eval_samples: usize,
    seed: u64,
    paired_offsets: Vec<i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = py
        .detach(|| {
            load_ss_binary_dwt(
                Path::new(fasta),
                Path::new(gff),
                fit_samples,
                eval_samples,
                seed,
                &paired_offsets,
            )
        })
        .map_err(to_py_err)?;
    let to_arr2 = |v: Vec<f32>, rows: usize| -> PyResult<Bound<'py, PyArray2<f32>>> {
        Ok(Array2::from_shape_vec((rows, data.dim), v)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py))
    };
    let out = PyDict::new(py);
    let donor = (
        to_arr2(data.donor_x_fit, data.donor_y_fit.len())?,
        data.donor_y_fit.into_pyarray(py),
        to_arr2(data.donor_x_eval, data.donor_y_eval.len())?,
        data.donor_y_eval.into_pyarray(py),
    );
    let acceptor = (
        to_arr2(data.acceptor_x_fit, data.acceptor_y_fit.len())?,
        data.acceptor_y_fit.into_pyarray(py),
        to_arr2(data.acceptor_x_eval, data.acceptor_y_eval.len())?,
        data.acceptor_y_eval.into_pyarray(py),
    );
    out.set_item("GT", donor)?;
    out.set_item("AG", acceptor)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "stacked_plots", signature = (fasta, plots, components, periods, gff=None, representative_models=None, regions=vec![], mapping=0, rows=1500, radius=300, seed=42, flank=10, pixels=1600))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_stacked_plots<'py>(
    py: Python<'py>,
    fasta: &str,
    plots: Vec<String>,
    components: Vec<String>,
    periods: Vec<f64>,
    gff: Option<&str>,
    representative_models: Option<&str>,
    regions: Vec<String>,
    mapping: usize,
    rows: usize,
    radius: usize,
    seed: u64,
    flank: usize,
    pixels: usize,
) -> PyResult<(Vec<Bound<'py, PyDict>>, Vec<Bound<'py, PyDict>>)> {
    let cfg = StackedConfig {
        fasta: PathBuf::from(fasta),
        gff: gff.map(PathBuf::from),
        representative_models: representative_models.map(PathBuf::from),
        plots,
        regions,
        components,
        periods,
        mapping,
        rows,
        radius,
        seed,
        flank,
        pixels,
    };
    let (abs_list, roi_list) = py
        .detach(|| compute_stacked_plots(&cfg))
        .map_err(to_py_err)?;

    let mut py_abs = Vec::with_capacity(abs_list.len());
    for item in abs_list {
        let d = PyDict::new(py);
        d.set_item("rel_dir", item.rel_dir)?;
        d.set_item("boundary", item.boundary)?;
        d.set_item("component", item.component)?;
        d.set_item("interval_count", item.interval_count)?;
        let arr: Bound<'py, PyArray3<f32>> =
            Array3::from_shape_vec((item.rows, item.n_widths, item.win_len), item.data)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py);
        d.set_item("data", arr)?;
        py_abs.push(d);
    }

    let mut py_roi = Vec::with_capacity(roi_list.len());
    for item in roi_list {
        let d = PyDict::new(py);
        d.set_item("rel_dir", item.rel_dir)?;
        d.set_item("component", item.component)?;
        d.set_item("contig", item.contig)?;
        d.set_item("start", item.start)?;
        d.set_item("end", item.end)?;
        d.set_item("strand", item.strand.to_string())?;
        d.set_item("upstream_flank", item.upstream_flank)?;
        d.set_item("downstream_flank", item.downstream_flank)?;
        d.set_item("body_end", item.body_end)?;
        d.set_item("view_span", item.view_span)?;
        let panel: Bound<'py, PyArray2<f64>> =
            Array2::from_shape_vec((item.n_widths, item.n_bins), item.panel)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py);
        d.set_item("panel", panel)?;
        d.set_item("matching_exons", item.matching_exons)?;
        py_roi.push(d);
    }

    Ok((py_abs, py_roi))
}

#[pymodule]
fn surf(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_map_signal, m)?)?;
    m.add_function(wrap_pyfunction!(py_haar_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(py_haar_convolve, m)?)?;
    m.add_function(wrap_pyfunction!(py_ortho_haar_specs, m)?)?;
    m.add_function(wrap_pyfunction!(py_region_energy, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_ss_4class, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_ss_binary_dwt, m)?)?;
    m.add_function(wrap_pyfunction!(py_stacked_plots, m)?)?;
    Ok(())
}
