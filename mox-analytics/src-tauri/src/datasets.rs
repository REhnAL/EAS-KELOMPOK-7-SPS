use ndarray::{Array1, Array2};
use ndarray_npy::NpzReader;
use serde::Serialize;
use std::fs::File;

#[derive(Serialize)]
pub struct DatasetWindow {
    dataset: String,
    source: String,
    total_rows: usize,
    sampling_rate: Option<f64>,
    axis_label: String,
    value_label: String,
    x: Vec<f64>,
    row_indices: Vec<usize>,
    channels: Vec<String>,
    values: Vec<Vec<Option<f64>>>,
}

#[tauri::command]
pub fn get_dataset_window(
    dataset: String,
    experiment: String,
    signal: String,
    batch: usize,
    channels: Vec<usize>,
    start: usize,
    count: usize,
) -> Result<DatasetWindow, String> {
    let root = super::workspace_path().join("data/cache");

    let (filename, key, rate, transpose, axis, unit) =
        match dataset.as_str() {
            "322" => {
                let key = match signal.as_str() {
                    "log_conductance" => "log_conductance",
                    "derivative_fd" => "derivative_fd",
                    "derivative_sg11" => "derivative_sg11",
                    "derivative_sg21" => "derivative_sg21",
                    _ => return Err("Invalid signal type".into()),
                };

                (
                    "uci322_co_derivatives.npz".to_string(),
                    key,
                    Some(1.0),
                    false,
                    "Time (s)",
                    if key == "log_conductance" {
                        "Log conductance"
                    } else {
                        "Log conductance derivative (1/s)"
                    },
                )
            }

            "308" => {
                if !["100", "102", "103"]
                    .contains(&experiment.as_str())
                {
                    return Err("Invalid experiment".into());
                }

                let key = match signal.as_str() {
                    "signals" => "signals",
                    "signals_filtered" => "signals_filtered",
                    _ => return Err("Invalid signal type".into()),
                };

                (
                    format!("uci308_exp{}_5hz.npz", experiment),
                    key,
                    Some(5.0),
                    true,
                    "Time (s)",
                    "Sensor response (cached units)",
                )
            }

            "270" => {
                if !(1..=10).contains(&batch) {
                    return Err("Invalid batch".into());
                }

                let key = match signal.as_str() {
                    "X" => "X",
                    "X_normalized" => "X_normalized",
                    _ => return Err("Invalid feature type".into()),
                };

                (
                    if batch <= 2 {
                        "uci270_bonus_train.npz".to_string()
                    } else {
                        "uci270_bonus_unlabeled.npz".to_string()
                    },
                    key,
                    None,
                    false,
                    "Batch sample index",
                    if key == "X" {
                        "Feature value"
                    } else {
                        "Normalized feature"
                    },
                )
            }

            _ => return Err("Unknown dataset".into()),
        };

    let file = File::open(root.join(&filename))
        .map_err(|e| format!("{}: {}", filename, e))?;

    let mut npz = NpzReader::new(file)
        .map_err(|e| e.to_string())?;

    let matrix: Array2<f64> = npz
        .by_name(key)
        .map_err(|e| e.to_string())?;

    let rows = if transpose {
        matrix.ncols()
    } else {
        matrix.nrows()
    };

    let cols = if transpose {
        matrix.nrows()
    } else {
        matrix.ncols()
    };

    if channels.is_empty()
        || channels.len() > 16
        || channels.iter().any(|&c| c >= cols)
        || count == 0
    {
        return Err("Invalid channel selection or window".into());
    }

    let available: Vec<usize> = if dataset == "270" {
        let batches: Array1<i64> = npz
            .by_name("batch")
            .map_err(|e| e.to_string())?;

        if batches.len() != rows {
            return Err("Batch metadata length mismatch".into());
        }

        batches.iter()
            .enumerate()
            .filter_map(|(i, &b)| {
                if b == batch as i64 {
                    Some(i)
                } else {
                    None
                }
            })
            .collect()
    } else {
        (0..rows).collect()
    };

    if start >= available.len() {
        return Err(format!(
            "Start index exceeds available rows ({})",
            available.len()
        ));
    }

    let end = start
        .saturating_add(count.min(5000))
        .min(available.len());

    let selected = &available[start..end];

    let x: Vec<f64> = if dataset == "270" {
        (start..end).map(|i| i as f64).collect()
    } else {
        let time: Array1<f64> = npz
            .by_name("time")
            .map_err(|e| e.to_string())?;

        if time.len() != rows {
            return Err("Time dimension mismatch".into());
        }

        selected.iter().map(|&i| time[i]).collect()
    };

    if x.iter().any(|v| !v.is_finite()) {
        return Err("Invalid time axis".into());
    }

    let labels: Vec<String> = channels.iter().map(|&c| {
        match dataset.as_str() {
            "322" => format!("S{}", if c == 0 { 1 } else { c + 2 }),
            "308" => format!("S{}", c + 1),
            _ => format!("F{}", c + 1),
        }
    }).collect();

    let values = channels.iter().map(|&c| {
        selected.iter().map(|&r| {
            let v = if transpose {
                matrix[[c, r]]
            } else {
                matrix[[r, c]]
            };

            if v.is_finite() {
                Some(v)
            } else {
                None
            }
        }).collect()
    }).collect();

    Ok(DatasetWindow {
        dataset,
        source: filename,
        total_rows: available.len(),
        sampling_rate: rate,
        axis_label: axis.to_string(),
        value_label: unit.to_string(),
        x,
        row_indices: (start..end).collect(),
        channels: labels,
        values,
    })
}