//! Running segmentation tasks on scans: preparing the image, cropping, and storing probabilities.

use std::{collections::HashMap, fs, time::Instant};

use glam::{DMat3, DVec3};
use maskctl::{geometry::VolumeGeometry, store::workspace::write_json_atomic};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::{
    Error, Result,
    engine::{Engine, Task, provenance},
    evidence::{self, ModelMeta, Part, result_file},
    store::Store,
    volume::Volume,
};

/// HU of everything outside the scan.
const OUTSIDE: f32 = -1024.0;
/// Neighbouring blocks overlap by half.
const STEP: f64 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Preset {
    /// Skull, jaw, teeth and sinuses at 0.5 mm
    Head,
    /// 117 structures of the whole body at 1.5 mm
    Body,
}

impl Preset {
    pub fn tasks(self) -> &'static [&'static str] {
        match self {
            Self::Head => &["craniofacial_structures", "teeth"],
            Self::Body => &["total_v3"],
        }
    }
}

/// Runs `tasks` on every named scan. Results that exist are kept unless `again` is set.
pub fn run(
    store: &Store,
    engine: &Engine,
    scans: &[String],
    tasks: &[String],
    required: bool,
    again: bool,
) -> Result<Value> {
    let mut runner = Runner {
        store,
        engine,
        provenance: provenance(engine)?,
        tasks: HashMap::new(),
    };
    let mut results = Vec::new();
    for scan in scans {
        let volume = store.volume(scan)?;
        for task in tasks {
            let entry = match runner.task(scan, &volume, task, again) {
                Ok(meta) => json!({
                    "scan": scan,
                    "task": task,
                    "seconds": meta.seconds,
                    "found": found(&meta),
                }),
                // A head preset also has to work for scans without teeth.
                Err(Error::NotFound { message, .. }) if !required => {
                    json!({ "scan": scan, "task": task, "skipped": message })
                }
                Err(error) => return Err(error),
            };
            results.push(entry);
        }
    }
    Ok(json!({ "results": results }))
}

fn found(meta: &ModelMeta) -> Vec<&str> {
    meta.parts
        .iter()
        .flat_map(|part| part.classes.iter().map(|class| class.name.as_str()))
        .collect()
}

struct Runner<'a> {
    store: &'a Store,
    engine: &'a Engine,
    provenance: Value,
    tasks: HashMap<String, Task>,
}

impl Runner<'_> {
    fn describe(&mut self, name: &str) -> Result<Task> {
        if let Some(task) = self.tasks.get(name) {
            return Ok(task.clone());
        }
        let task = self.engine.describe(name)?;
        self.tasks.insert(name.into(), task.clone());
        Ok(task)
    }

    fn task(&mut self, scan: &str, volume: &Volume, name: &str, again: bool) -> Result<ModelMeta> {
        if !again && let Some(meta) = evidence::meta(self.store, scan, name)? {
            return Ok(meta);
        }
        let task = self.describe(name)?;
        if task.mr {
            return Err(Error::usage(format!("{name} is made for MRI, not for CT")));
        }
        if task.needs_license {
            return Err(Error::usage(format!(
                "{name} needs a TotalSegmentator licence, which segctl does not support"
            )));
        }
        if task.models.iter().any(|model| !model.installed) {
            return Err(Error::usage(format!(
                "the weights of {name} are missing (run `segctl engine install --task {name}`)"
            )));
        }
        let started = Instant::now();
        let axes = model_axes(&volume.geometry);
        let area = if task.crop.is_empty() {
            None
        } else {
            self.task(scan, volume, &task.crop_task, false)?;
            Some(self.crop_area(scan, &task, axes)?)
        };
        let grid = model_grid(&volume.geometry, axes, task.spacing, area)?;
        let input = prepare(volume, &grid);
        let folder = tempfile::tempdir_in(self.store.dir("models")?)?;
        let image = folder.path().join("image");
        fs::write(&image, bytemuck::cast_slice(&input))?;
        drop(input);

        let mut parts = Vec::new();
        for (index, model) in task.models.iter().enumerate() {
            let suffix = if task.models.len() > 1 {
                format!("{index}.bin")
            } else {
                "bin".into()
            };
            let output = result_file(self.store, scan, name, &suffix)?;
            let [x, y, z] = grid.dimensions;
            let answer = self.engine.predict(&json!({
                "input": image,
                "output": output,
                "shape": [z, y, x],
                "step": STEP,
                "half": true,
                "model": model,
                "classes": wanted(&task, index),
            }))?;
            parts.push(Part {
                file: output
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into(),
                task_id: model.task_id.clone(),
                weights_sha256: serde_json::from_value(answer["weights_sha256"].clone())?,
                classes: serde_json::from_value(answer["classes"].clone())?,
            });
        }
        let meta = ModelMeta {
            task: name.into(),
            scan: scan.into(),
            grid,
            parts,
            engine: self.provenance.clone(),
            seconds: started.elapsed().as_secs_f64().round(),
        };
        write_json_atomic(&result_file(self.store, scan, name, "json")?, &meta)?;
        Ok(meta)
    }

    /// Bounds along the model axes, in mm, of the structures that the task looks around.
    fn crop_area(&self, scan: &str, task: &Task, axes: DMat3) -> Result<(DVec3, DVec3)> {
        let evidence = evidence::load(self.store, scan, &task.crop_task)?;
        let (mut low, mut high) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for class in &evidence.classes {
            if task.crop.contains(&class.name) {
                for voxel in class.likely() {
                    let voxel = DVec3::from_array(voxel.map(|v| v as f64));
                    let p = axes.transpose() * evidence.grid.voxel_to_world_vec(voxel);
                    low = low.min(p);
                    high = high.max(p);
                }
            }
        }
        if low.x > high.x {
            return Err(Error::not_found(format!(
                "the scan does not show {}, which {} needs",
                task.crop.join(" or "),
                task.task
            )));
        }
        let margin = DVec3::from_array(task.crop_margin_mm);
        Ok((low - margin, high + margin))
    }
}

/// Every class except the head as a whole, which would hide the soft tissue around the bone.
fn wanted(task: &Task, model: usize) -> Vec<u16> {
    task.models[model]
        .classes
        .iter()
        .filter(|class| !(task.task == "craniofacial_structures" && class.name == "head"))
        .map(|class| class.id)
        .collect()
}

/// The scan's own axes, reordered so that they point to the patient's right, front and up, as the
/// models expect. Columns are unit vectors in patient space.
pub fn model_axes(scan: &VolumeGeometry) -> DMat3 {
    let row = scan.voxel_dir_to_world(DVec3::X).normalize();
    let col = scan.voxel_dir_to_world(DVec3::Y);
    // A tilted gantry shifts the slices sideways; the models need square voxels.
    let col = (col - row * col.dot(row)).normalize();
    let source = [row, col, row.cross(col)];
    let mut best = (f64::NEG_INFINITY, DMat3::IDENTITY);
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let axes: [DVec3; 3] = std::array::from_fn(|a| {
            let axis = source[order[a]];
            if axis[a] < 0.0 { -axis } else { axis }
        });
        let score = axes[0].x + axes[1].y + axes[2].z;
        if score > best.0 {
            best = (score, DMat3::from_cols(axes[0], axes[1], axes[2]));
        }
    }
    best.1
}

/// A grid along `axes` that covers the scan, or the part of it inside `area`.
pub fn model_grid(
    scan: &VolumeGeometry,
    axes: DMat3,
    spacing: [f64; 3],
    area: Option<(DVec3, DVec3)>,
) -> Result<VolumeGeometry> {
    let (mut low, mut high) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    let last = DVec3::from_array(scan.dimensions.map(|d| f64::from(d) - 1.0));
    for corner in 0..8 {
        let pick = DVec3::from_array([0, 1, 2].map(|a| f64::from(corner >> a & 1)));
        let p = axes.transpose() * scan.voxel_to_world_vec(pick * last);
        low = low.min(p);
        high = high.max(p);
    }
    if let Some((from, to)) = area {
        low = low.max(from);
        high = high.min(to);
    }
    let spacing = DVec3::from_array(spacing);
    let dims = ((high - low) / spacing).round().max(DVec3::ZERO) + 1.0;
    let origin = axes * low;
    let mut matrix = [[0.0; 4]; 4];
    for (row, line) in matrix.iter_mut().enumerate().take(3) {
        for column in 0..3 {
            line[column] = axes.col(column)[row] * spacing[column];
        }
        line[3] = origin[row];
    }
    matrix[3][3] = 1.0;
    VolumeGeometry::new(dims.to_array().map(|d| d as u32), matrix, "mm")
}

/// The scan on the model grid.
pub fn prepare(volume: &Volume, grid: &VolumeGeometry) -> Vec<f32> {
    let [nx, ny, nz] = grid.dimensions.map(|d| d as usize);
    let mut out = vec![0f32; nx * ny * nz];
    out.par_chunks_exact_mut(nx)
        .enumerate()
        .for_each(|(line, out)| {
            let start = DVec3::new(0.0, (line % ny) as f64, (line / ny) as f64);
            let position = |v: DVec3| {
                volume
                    .geometry
                    .world_to_voxel_vec(grid.voxel_to_world_vec(v))
            };
            let first = position(start);
            let step = position(start + DVec3::X) - first;
            for (i, out) in out.iter_mut().enumerate() {
                *out = volume.sample(first + step * i as f64).unwrap_or(OUTSIDE);
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_axes_point_right_front_up() {
        // A usual CT: x to the left, y to the back, slices upwards, turned by 3 degrees.
        let (s, c) = 3f64.to_radians().sin_cos();
        let matrix = [
            [-0.3 * c, 0.3 * s, 0.0, 90.0],
            [-0.3 * s, -0.3 * c, 0.0, 80.0],
            [0.0, 0.0, 0.8, -500.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let scan = VolumeGeometry::new([600, 560, 200], matrix, "mm").unwrap();
        let axes = model_axes(&scan);
        assert!(axes.x_axis.x > 0.99 && axes.y_axis.y > 0.99 && axes.z_axis.z > 0.99);
        assert!((axes.determinant() - 1.0).abs() < 1e-9);
        let grid = model_grid(&scan, axes, [0.5; 3], None).unwrap();
        assert_eq!(grid.dimensions, [360, 336, 319]);
        assert_eq!(grid.orientation_string(), "RAS");
        // Every corner of the scan lies on the grid.
        let corner = grid.world_to_voxel_vec(scan.voxel_to_world_vec(DVec3::ZERO));
        assert!(corner.min_element() > -0.6);
    }

    #[test]
    fn preparing_keeps_positions() {
        let geometry =
            VolumeGeometry::from_origin_spacing([20, 20, 20], [0.0; 3], [1.0; 3]).unwrap();
        let mut values = vec![-1000i16; 8000];
        values[10 + 20 * (4 + 20 * 15)] = 1000;
        let volume = Volume { geometry, values };
        let grid = model_grid(
            &volume.geometry,
            model_axes(&volume.geometry),
            [1.0; 3],
            Some((DVec3::new(5.0, 2.0, 10.0), DVec3::new(15.0, 12.0, 30.0))),
        )
        .unwrap();
        assert_eq!(grid.dimensions, [11, 11, 10]);
        let image = prepare(&volume, &grid);
        let brightest = (0..image.len())
            .max_by(|a, b| image[*a].total_cmp(&image[*b]))
            .unwrap();
        assert_eq!(brightest, 5 + 11 * (2 + 11 * 5));
    }
}
