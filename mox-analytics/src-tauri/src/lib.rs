mod datasets;
mod research;
use std::path::PathBuf;
use serde::Serialize;

#[derive(Serialize)]
struct BackendStatus {
    connected: bool,
    workspace: String,
    datasets: bool,
    results: bool,
    figures: bool,
}

fn workspace_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
}

#[tauri::command]
fn backend_status() -> BackendStatus {
    let root = workspace_path();
    let datasets = root.join("data").is_dir();
    let results = root.join("results").is_dir();
    let figures = root.join("figures").is_dir();

    BackendStatus {
        connected: datasets && results && figures,
        workspace: root.to_string_lossy().to_string(),
        datasets,
        results,
        figures,
    }
}

#[derive(Serialize)]
struct SensorResponse {
    time: Vec<f64>,
    values: Vec<f64>,
    sensor: String,
}

#[tauri::command]
fn get_sensor_response(
    sensor: usize,
    start: usize,
    count: usize,
) -> Result<SensorResponse, String> {
    use std::fs::File;
    use ndarray::{Array1, Array2};
    use ndarray_npy::NpzReader;

    let path = workspace_path()
        .join("data/cache/uci322_co_derivatives.npz");

    let file = File::open(path)
        .map_err(|e| e.to_string())?;

    let mut npz = NpzReader::new(file)
        .map_err(|e| e.to_string())?;

    let time: Array1<f64> = npz
        .by_name("time")
        .map_err(|e| e.to_string())?;

    let signals: Array2<f64> = npz
        .by_name("log_conductance")
        .map_err(|e| e.to_string())?;

    let channels = [
        "S1", "S3", "S4", "S5", "S6",
        "S7", "S8", "S9", "S10", "S11",
        "S12", "S13", "S14", "S15", "S16",
    ];

    if sensor >= channels.len()
        || sensor >= signals.ncols()
        || start >= time.len()
        || time.len() != signals.nrows()
        || count == 0
    {
        return Err("Invalid sensor or data range".into());
    }

    let end = start
        .saturating_add(count.min(5000))
        .min(time.len());

    Ok(SensorResponse {
        time: (start..end).map(|i| time[i]).collect(),
        values: (start..end)
            .map(|i| signals[[i, sensor]])
            .collect(),
        sensor: channels[sensor].to_string(),
    })
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
       .invoke_handler(tauri::generate_handler![
    backend_status,
    get_sensor_response,
    datasets::get_dataset_window,
    research::research_json,
    research::research_csv,
    research::research_figure,
    research::research_files,
    research::research_series
])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

