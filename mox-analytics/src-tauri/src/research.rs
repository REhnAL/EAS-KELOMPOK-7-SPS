use std::fs;
use std::path::PathBuf;
use serde::Serialize;
use serde_json::Value;
use ndarray::{Array1, Array2};
use ndarray_npy::NpzReader;
use std::fs::File;

fn research_path(folder: &str, name: &str) -> Result<PathBuf, String> {
    if !["results", "figures"].contains(&folder) {
        return Err("Invalid folder".into());
    }

    if name.is_empty()
        || !name.chars().all(|c|
            c.is_ascii_alphanumeric()
            || c == '_'
            || c == '-'
            || c == '.'
        )
        || name.contains("..")
    {
        return Err("Invalid filename".into());
    }

    let root = super::workspace_path()
        .join(folder)
        .canonicalize()
        .map_err(|e| e.to_string())?;

    let path = root.join(name)
        .canonicalize()
        .map_err(|e| e.to_string())?;

    if !path.starts_with(&root) || !path.is_file() {
        return Err("Invalid file path".into());
    }

    Ok(path)
}

#[tauri::command]
pub fn research_json(name: String) -> Result<Value, String> {
    if !name.ends_with(".json") {
        return Err("Expected JSON file".into());
    }

    let path = research_path("results", &name)?;
    let text = fs::read_to_string(path)
        .map_err(|e| e.to_string())?;

    serde_json::from_str(&text)
        .map_err(|e| e.to_string())
}

#[derive(Serialize)]
pub struct ResearchTable {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
    total_rows: usize,
}

#[tauri::command]
pub fn research_csv(
    name: String,
    start: usize,
    count: usize,
) -> Result<ResearchTable, String> {

    if !name.ends_with(".csv") {
        return Err("Expected CSV file".into());
    }

    let path = research_path("results", &name)?;

    let mut reader = csv::Reader::from_path(path)
        .map_err(|e| e.to_string())?;

    let headers = reader.headers()
        .map_err(|e| e.to_string())?
        .iter()
        .map(String::from)
        .collect();

    let mut rows = Vec::new();
    let mut total_rows = 0;

    for (i, record) in reader.records().enumerate() {
        let record = record.map_err(|e| e.to_string())?;

        if i >= start && rows.len() < count.min(5000) {
            rows.push(
                record.iter().map(String::from).collect()
            );
        }

        total_rows += 1;
    }

    Ok(ResearchTable {
        headers,
        rows,
        total_rows,
    })
}

#[tauri::command]
pub fn research_figure(name: String) -> Result<Vec<u8>, String> {
    if !name.ends_with(".png") {
        return Err("Expected PNG file".into());
    }

    let path = research_path("figures", &name)?;

    let size = fs::metadata(&path)
        .map_err(|e| e.to_string())?
        .len();

    if size > 20 * 1024 * 1024 {
        return Err("Figure exceeds size limit".into());
    }

    fs::read(path).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn research_files(
    folder: String,
    prefix: String,
) -> Result<Vec<String>, String> {

    if !["results", "figures"].contains(&folder.as_str()) {
        return Err("Invalid folder".into());
    }

    let path = super::workspace_path().join(&folder);
    let mut files = Vec::new();

    for entry in fs::read_dir(path)
        .map_err(|e| e.to_string())?
    {
        let entry = entry.map_err(|e| e.to_string())?;

        if !entry.path().is_file() {
            continue;
        }

        let name = entry.file_name()
            .to_string_lossy()
            .to_string();

        if name.starts_with(&prefix)
            && [".json", ".csv", ".npz", ".png"]
                .iter()
                .any(|ext| name.ends_with(ext))
        {
            files.push(name);
        }
    }

    files.sort();
    Ok(files)
}

#[derive(Serialize)]
pub struct ResearchSeries {
    time: Vec<f64>,
    names: Vec<String>,
    values: Vec<Vec<Option<f64>>>,
    total_rows: usize,
}

fn read_vector(
    path: &PathBuf,
    key: &str,
) -> Result<Vec<f64>, String> {

    let mut reader = NpzReader::new(
        File::open(path).map_err(|e| e.to_string())?
    ).map_err(|e| e.to_string())?;

    let a: Result<Array1<f64>, _> = reader.by_name(key);

    if let Ok(a) = a {
        return Ok(a.to_vec());
    }

    let a: Array1<f32> = reader.by_name(key)
        .map_err(|e| e.to_string())?;

    Ok(a.iter().map(|v| *v as f64).collect())
}

fn read_column(
    path: &PathBuf,
    key: &str,
    channel: usize,
) -> Result<Vec<f64>, String> {

    let mut reader = NpzReader::new(
        File::open(path).map_err(|e| e.to_string())?
    ).map_err(|e| e.to_string())?;

    let a: Result<Array2<f32>, _> = reader.by_name(key);

    if let Ok(a) = a {
        if channel >= a.ncols() {
            return Err("Invalid channel".into());
        }

        return Ok(a.column(channel)
            .iter()
            .map(|v| *v as f64)
            .collect());
    }

    let a: Result<Array2<f64>, _> = reader.by_name(key);

    if let Ok(a) = a {
        if channel >= a.ncols() {
            return Err("Invalid channel".into());
        }

        return Ok(a.column(channel).to_vec());
    }

    read_vector(path, key)
}

#[tauri::command]
pub fn research_series(
    name: String,
    time_key: String,
    keys: Vec<String>,
    channel: usize,
    start: usize,
    count: usize,
) -> Result<ResearchSeries, String> {

    if !name.ends_with(".npz")
        || keys.is_empty()
        || keys.len() > 8
        || count == 0
    {
        return Err("Invalid series request".into());
    }

    let path = research_path("results", &name)?;
    let time = read_vector(&path, &time_key)?;

    if start >= time.len() {
        return Err("Invalid start index".into());
    }

    let end = start.saturating_add(count.min(5000))
        .min(time.len());

    if time[start..end].iter().any(|v| !v.is_finite()) {
        return Err("Non-finite time values".into());
    }

    let valid_mask: Option<Array1<bool>> =
    if name == "part2_free_run_predictions.npz" {
        let mut reader = NpzReader::new(
            File::open(&path).map_err(|e| e.to_string())?
        ).map_err(|e| e.to_string())?;

        let mask_key = time_key.replace("_time", "_valid");

        let mask: Array1<bool> = reader
            .by_name(&mask_key)
            .map_err(|e| e.to_string())?;

        if mask.len() != time.len() {
            return Err("Invalid mask length".into());
        }

        Some(mask)
    } else {
        None
    };

let mut values = Vec::new();

for key in &keys {
        let column = read_column(&path, key, channel)?;

        if column.len() != time.len() {
            return Err(format!("Length mismatch: {}", key));
        }

        values.push(
            column[start..end]
                .iter()
.enumerate()
.map(|(i, v)| {
    let valid = valid_mask
        .as_ref()
        .map_or(true, |mask| mask[start + i]);

    if v.is_finite() && valid {
        Some(*v)
    } else {
        None
    }
})
                .collect()
        );
    }

    Ok(ResearchSeries {
        time: time[start..end].to_vec(),
        names: keys,
        values,
        total_rows: time.len(),
    })
}