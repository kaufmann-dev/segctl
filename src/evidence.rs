//! What a model thinks about a scan: log-odds per class on the model's own grid.

use std::{fs, path::PathBuf};

use glam::DVec3;
use maskctl::geometry::VolumeGeometry;
use serde::{Deserialize, Serialize};

use crate::{Error, Result, store::Store, store::read_json};

/// Log-odds are stored in 8 bits from minus to plus this. Must match `engine/runner.py`.
const LOG_ODDS_RANGE: f32 = 8.0;
const SCALE: f32 = 2.0 * LOG_ODDS_RANGE / 255.0;

/// One class, stored only inside the box where the model considers it possible.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClassEntry {
    pub id: u16,
    pub name: String,
    pub offset: usize,
    pub low: [usize; 3],
    pub size: [usize; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    pub file: String,
    pub task_id: serde_json::Value,
    pub weights_sha256: Vec<String>,
    pub classes: Vec<ClassEntry>,
}

/// Result of one task on one scan.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelMeta {
    pub task: String,
    pub scan: String,
    pub grid: VolumeGeometry,
    pub parts: Vec<Part>,
    pub engine: serde_json::Value,
    pub seconds: f64,
}

pub struct Class {
    pub id: u16,
    pub name: String,
    low: DVec3,
    size: [usize; 3],
    values: Vec<u8>,
}

pub struct Evidence {
    pub grid: VolumeGeometry,
    pub classes: Vec<Class>,
}

pub fn result_file(store: &Store, scan: &str, task: &str, extension: &str) -> Result<PathBuf> {
    let task = task.replace(':', "-");
    Ok(store
        .dir(&format!("models/{scan}"))?
        .join(format!("{task}.{extension}")))
}

pub fn meta(store: &Store, scan: &str, task: &str) -> Result<Option<ModelMeta>> {
    let path = result_file(store, scan, task, "json")?;
    path.is_file().then(|| read_json(&path)).transpose()
}

/// The task whose labels are used: the detailed head model if every scan has it, else the body
/// model.
pub fn base_task(store: &Store, scans: &[String]) -> Result<&'static str> {
    for task in ["craniofacial_structures", "total_v3"] {
        let mut everywhere = true;
        for scan in scans {
            everywhere &= meta(store, scan, task)?.is_some();
        }
        if everywhere {
            return Ok(task);
        }
    }
    Err(Error::not_found(
        "the scans have no model results yet (run `segctl model run`)",
    ))
}

pub fn load(store: &Store, scan: &str, task: &str) -> Result<Evidence> {
    let meta = meta(store, scan, task)?.ok_or_else(|| {
        Error::not_found(format!(
            "no result of {task} for scan {scan:?} (run `segctl model run --task {task}`)"
        ))
    })?;
    let folder = store.dir(&format!("models/{scan}"))?;
    let mut classes = Vec::new();
    for part in &meta.parts {
        let bytes = fs::read(folder.join(&part.file))?;
        for class in &part.classes {
            let count = class.size.iter().product::<usize>();
            let values = bytes
                .get(class.offset..class.offset + count)
                .ok_or_else(|| Error::Internal(format!("the result of {task} is incomplete")))?;
            classes.push(Class {
                id: class.id,
                name: class.name.clone(),
                low: DVec3::from_array(class.low.map(|v| v as f64)),
                size: class.size,
                values: values.to_vec(),
            });
        }
    }
    Ok(Evidence {
        grid: meta.grid,
        classes,
    })
}

fn decode(value: u8) -> f32 {
    f32::from(value) * SCALE - LOG_ODDS_RANGE
}

impl Class {
    /// Log-odds at a position on the model grid. Far below zero where the class is impossible.
    pub fn log_odds(&self, p: DVec3) -> f32 {
        let p = p - self.low;
        let last = self.size.map(|d| d as f64 - 1.0);
        if (0..3).any(|a| p[a] <= -1.0 || p[a] >= last[a] + 1.0) {
            return -LOG_ODDS_RANGE;
        }
        // Between the last stored voxel and the next one, the values fade out.
        let outside = (0..3)
            .map(|a| (-p[a]).max(p[a] - last[a]).max(0.0) as f32)
            .fold(0.0, f32::max);
        let inner = p.clamp(DVec3::ZERO, DVec3::from_array(last));
        let [nx, ny, _] = self.size;
        let low = inner.to_array().map(|v| v as usize);
        let part: [f32; 3] = std::array::from_fn(|a| (inner[a] - low[a] as f64) as f32);
        let next: [usize; 3] = std::array::from_fn(|a| usize::from(low[a] + 1 < self.size[a]));
        let start = low[0] + nx * (low[1] + ny * low[2]);
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let row = |i: usize| {
            let (a, b) = (self.values[i], self.values[i + next[0]]);
            mix(f32::from(a), f32::from(b), part[0])
        };
        let plane = |i: usize| mix(row(i), row(i + next[1] * nx), part[1]);
        let value = mix(plane(start), plane(start + next[2] * nx * ny), part[2]);
        mix(value * SCALE - LOG_ODDS_RANGE, -LOG_ODDS_RANGE, outside)
    }

    /// Log-odds at a voxel of the model grid.
    pub fn at(&self, voxel: [i64; 3]) -> f32 {
        let mut index = 0;
        for a in (0..3).rev() {
            let i = voxel[a] - self.low[a] as i64;
            if i < 0 || i >= self.size[a] as i64 {
                return -LOG_ODDS_RANGE;
            }
            index = index * self.size[a] + i as usize;
        }
        decode(self.values[index])
    }

    /// First and past-the-end voxel of the stored box.
    pub fn bounds(&self) -> ([usize; 3], [usize; 3]) {
        let low = self.low.to_array().map(|v| v as usize);
        (low, std::array::from_fn(|a| low[a] + self.size[a]))
    }

    /// Voxels of the model grid where this class is more likely than not.
    pub fn likely(&self) -> impl Iterator<Item = [usize; 3]> {
        let [nx, ny, _] = self.size;
        let low = self.low.to_array().map(|v| v as usize);
        self.values
            .iter()
            .enumerate()
            .filter(|(_, v)| **v >= 128)
            .map(move |(i, _)| {
                [
                    i % nx + low[0],
                    i / nx % ny + low[1],
                    i / (nx * ny) + low[2],
                ]
            })
    }
}
