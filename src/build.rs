//! Merges all scans into one labelmap and starts a `maskctl` workspace with it.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use glam::DVec3;
use maskctl::{
    codecs::{DecodedVolume, StorageDtype, VolumeFormat, VoxelBuffer, load_volume},
    images::add_image,
    store::workspace::Workspace,
};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::{
    Error, Result, align, evidence,
    fusion::{Fusion, Spot},
    store::Store,
};

/// Planes that are computed and written at once.
const SLAB: usize = 24;

/// Spacing that keeps the detail of the finest scan without voxels that add nothing.
pub fn auto_spacing(store: &Store) -> Result<f64> {
    let finest = store
        .scans()?
        .iter()
        .map(|scan| scan.geometry.voxel_volume_mm3().cbrt())
        .fold(f64::INFINITY, f64::min);
    Ok(((finest * 20.0).round() / 20.0).clamp(0.3, 1.0))
}

pub struct Options<'a> {
    pub spacing: Option<f64>,
    /// Use the grid of this labelmap or scan.
    pub like: Option<&'a Path>,
    /// Folder of the new `maskctl` workspace.
    pub output: &'a Path,
    pub force: bool,
}

pub fn run(store: &Store, options: &Options) -> Result<Value> {
    if options.output.exists() && !options.force {
        return Err(Error::usage(format!(
            "{} exists already (--force replaces it and its history)",
            options.output.display()
        )));
    }
    let alignment = align::load(store)?;
    let spacing = match options.spacing {
        Some(mm) if !(0.1..=5.0).contains(&mm) => {
            return Err(Error::usage("--spacing must be between 0.1 and 5 mm"));
        }
        Some(mm) => mm,
        None => auto_spacing(store)?,
    };
    let grid = options
        .like
        .map(|path| Ok::<_, Error>(load_volume(path)?.geometry));
    let fusion = Fusion::load(store, &alignment, grid.transpose()?, spacing)?;

    let names = fusion.scan_names();
    let folder = store.dir("images")?;
    let mut images = vec![("fused".to_string(), folder.join("fused.npy"))];
    if names.len() > 1 {
        // The names of images live in one list, so a scan called "fused" would replace the other.
        images.extend(
            names
                .iter()
                .map(|n| (format!("scan-{n}"), folder.join(format!("{n}.npy")))),
        );
    }
    let (labels, conflicts) = write_all(&fusion, &images)?;

    let mut counts = BTreeMap::new();
    for part in labels
        .par_chunks(1 << 20)
        .map(|part| {
            let mut counts = BTreeMap::<u16, u64>::new();
            for &label in part.iter().filter(|l| **l != 0) {
                *counts.entry(label).or_default() += 1;
            }
            counts
        })
        .collect::<Vec<_>>()
    {
        for (label, count) in part {
            *counts.entry(label).or_insert(0u64) += count;
        }
    }
    let label_names: BTreeMap<u16, String> = fusion
        .structures
        .iter()
        .filter(|s| counts.contains_key(&s.id))
        .map(|s| (s.id, s.name.clone()))
        .collect();
    let decoded = DecodedVolume {
        format: VolumeFormat::NiftiGz,
        geometry: fusion.grid.clone(),
        voxels: VoxelBuffer::U16(labels),
        label_names,
        source_dtype: StorageDtype::U16,
    };
    drop(fusion);
    let (workspace, meta, _) = Workspace::create(
        options.output,
        &decoded,
        &store.root,
        &BTreeMap::new(),
        options.force,
    )?;
    let volume = decoded.geometry.voxel_volume_mm3();
    let grid = decoded.geometry.clone();
    drop(decoded);
    for (name, path) in &images {
        add_image(&workspace, &grid, name, path, Some(f32::from(i16::MIN)))?;
        std::fs::remove_file(path)?;
    }

    let engines: Vec<Value> = std::iter::once(&alignment.primary)
        .chain(alignment.scans.iter().map(|s| &s.scan))
        .filter_map(|scan| evidence::meta(store, scan, &alignment.task).transpose())
        .map(|meta| {
            let meta = meta?;
            let weights: Vec<&String> = meta.parts.iter().flat_map(|p| &p.weights_sha256).collect();
            Ok(json!({ "scan": meta.scan, "task": meta.task, "engine": meta.engine, "weights_sha256": weights }))
        })
        .collect::<Result<_>>()?;
    let summary = json!({
        "workspace": options.output,
        "branch": meta.branch,
        "dimensions": grid.dimensions,
        "spacing_mm": grid.spacing,
        "labels": counts.iter().map(|(id, count)| json!({
            "id": id,
            "name": workspace.label_name(*id),
            "voxels": count,
            "volume_cm3": *count as f64 * volume / 1000.0,
        })).collect::<Vec<_>>(),
        "images": images.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        "scans_disagree_mm3": conflicts as f64 * volume,
        "models": engines,
    });
    maskctl::store::workspace::write_json_atomic(&store.root.join("build.json"), &summary)?;
    Ok(summary)
}

/// Computes labels and writes the images. Returns the labels and the number of places where the
/// scans contradict each other.
fn write_all(fusion: &Fusion, images: &[(String, PathBuf)]) -> Result<(Vec<u16>, u64)> {
    let [nx, ny, nz] = fusion.dims();
    let mut files = images
        .iter()
        .map(|(_, path)| npy(path, [nx, ny, nz]))
        .collect::<Result<Vec<_>>>()?;
    let mut labels = vec![0u16; nx * ny * nz];
    let mut conflicts = 0;
    let hu =
        |value: Option<f32>| value.map_or(i16::MIN, |v| v.round().clamp(-32000.0, 32000.0) as i16);
    for (slab, labels) in labels.chunks_mut(nx * ny * SLAB).enumerate() {
        let place = |row: usize, x: usize| {
            DVec3::new(x as f64, (row % ny) as f64, (slab * SLAB + row / ny) as f64)
        };
        let mut fused = vec![0i16; labels.len()];
        conflicts += labels
            .par_chunks_mut(nx)
            .zip(fused.par_chunks_mut(nx))
            .enumerate()
            .map(|(row, (labels, fused))| {
                let mut spot = Spot::default();
                let mut conflicts = 0u64;
                for (x, (label, value)) in labels.iter_mut().zip(fused).enumerate() {
                    fusion.spot(place(row, x), &mut spot);
                    *label = fusion.label(&spot.odds);
                    *value = hu(spot.hu);
                    conflicts += u64::from(spot.conflict);
                }
                conflicts
            })
            .sum::<u64>();
        files[0].write_all(bytemuck::cast_slice(&fused))?;
        for (scan, file) in files.iter_mut().skip(1).enumerate() {
            fused
                .par_chunks_mut(nx)
                .enumerate()
                .for_each(|(row, values)| {
                    for (x, value) in values.iter_mut().enumerate() {
                        *value = hu(fusion.scan_hu(scan, place(row, x)));
                    }
                });
            file.write_all(bytemuck::cast_slice(&fused))?;
        }
    }
    for mut file in files {
        file.flush()?;
    }
    Ok((labels, conflicts))
}

/// Starts an .npy file of 16-bit values, x fastest.
fn npy(path: &Path, dims: [usize; 3]) -> Result<BufWriter<File>> {
    let [x, y, z] = dims;
    let mut header =
        format!("{{'descr': '<i2', 'fortran_order': True, 'shape': ({x}, {y}, {z}), }}");
    while (header.len() + 11) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut file = BufWriter::with_capacity(1 << 20, File::create(path)?);
    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&(header.len() as u16).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    Ok(file)
}
