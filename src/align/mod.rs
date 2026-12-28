//! Aligning several scans of one person. Every rigid body gets its own transform.

pub mod body;
pub mod fit;

use std::{collections::BTreeMap, path::PathBuf};

use glam::DVec3;
use maskctl::{
    geometry::VolumeGeometry,
    math::{edt::edt_3d_sq, sdf::gaussian_blur_3d},
    store::workspace::write_json_atomic,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    Error, Result,
    evidence::{self, Evidence},
    model::{model_axes, model_grid, prepare},
    picture,
    store::{Store, read_json},
    volume::{Volume, interpolate},
};
use body::{Surface, surfaces};
use fit::{Lattice, Match, Rigid, Smooth, Target, best_shift, judge, match_images, match_surfaces};

/// Surfaces further apart than this have no counterpart in the other scan.
const REACH_MM: f64 = 4.0;
/// Limits below which two scans do not show the same person or place, taken from repeat scans and
/// deliberate mismatches.
const MIN_OVERLAP: f64 = 0.60;
const MIN_DICE: f64 = 0.55;
const MIN_SHARED_MM3: f64 = 20_000.0;
/// A body needs this many visible surface points and this correlation for its own transform.
const MIN_BODY_POINTS: usize = 3000;
const MIN_BODY_CORRELATION: f64 = 0.6;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodyFit {
    pub body: String,
    /// From the primary scan to this scan, in patient space (mm).
    pub transform: Rigid,
    /// The body whose transform was taken over, because this one could not be fitted itself.
    pub follows: Option<String>,
    pub quality: Option<Match>,
    pub correlation: Option<f64>,
    /// How far this body moved against the main body: median and largest distance in mm.
    pub movement_mm: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScanFit {
    pub scan: String,
    pub main_body: String,
    pub dice: f64,
    pub shared_cm3: f64,
    pub bodies: Vec<BodyFit>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Alignment {
    pub primary: String,
    pub task: String,
    pub scans: Vec<ScanFit>,
}

fn file(store: &Store) -> PathBuf {
    store.root.join("align.json")
}

/// The saved alignment. A single scan needs none.
pub fn load(store: &Store) -> Result<Alignment> {
    let scans = store.scans()?;
    if let [only] = scans.as_slice() {
        let names = [only.name.clone()];
        return Ok(Alignment {
            primary: only.name.clone(),
            task: evidence::base_task(store, &names)?.into(),
            scans: Vec::new(),
        });
    }
    let path = file(store);
    if !path.is_file() {
        return Err(Error::not_found(
            "the scans are not aligned yet (run `segctl align --primary NAME`)",
        ));
    }
    let alignment: Alignment = read_json(&path)?;
    let known = |name: &str| {
        name == alignment.primary || alignment.scans.iter().any(|scan| scan.scan == name)
    };
    if scans.iter().any(|scan| !known(&scan.name)) {
        return Err(Error::usage(
            "scans were added after the alignment (run `segctl align` again)",
        ));
    }
    Ok(alignment)
}

/// One scan with everything the fits need.
struct Side {
    geometry: VolumeGeometry,
    evidence: Evidence,
    surfaces: BTreeMap<String, Surface>,
    smooth: Smooth,
}

impl Side {
    fn new(store: &Store, scan: &str, task: &str) -> Result<Self> {
        let volume = store.volume(scan)?;
        let evidence = evidence::load(store, scan, task)?;
        Ok(Self {
            geometry: volume.geometry.clone(),
            surfaces: surfaces(&evidence),
            evidence,
            smooth: smooth(&volume)?,
        })
    }

    /// Whether a position lies inside the scan, a little away from its border.
    fn covers(&self, p: DVec3) -> bool {
        let v = self.geometry.world_to_voxel_vec(p);
        (0..3).all(|a| {
            let border = 1.0 / self.geometry.spacing[a];
            v[a] >= border && v[a] <= f64::from(self.geometry.dimensions[a]) - 1.0 - border
        })
    }

    fn is_bone(&self, p: DVec3) -> bool {
        let v = self.evidence.grid.world_to_voxel_vec(p);
        self.evidence
            .classes
            .iter()
            .any(|class| body::body_of(&class.name).is_some() && class.log_odds(v) > 0.0)
    }
}

/// A blurred copy at about 0.6 mm, coarser for very large scans.
fn smooth(volume: &Volume) -> Result<Smooth> {
    let size = volume.geometry.voxel_volume_mm3() * volume.geometry.voxel_count() as f64;
    let mm = (size / 60e6).cbrt().max(0.6);
    let grid = model_grid(
        &volume.geometry,
        model_axes(&volume.geometry),
        [mm; 3],
        None,
    )?;
    let dims = grid.dimensions.map(|d| d as usize);
    let values = gaussian_blur_3d(&prepare(volume, &grid), dims, [1.0; 3]);
    Ok(Smooth { grid, values })
}

/// Aligns every other scan to `primary` and saves the result.
pub fn run(store: &Store, primary: &str) -> Result<Value> {
    let names: Vec<String> = store.scans()?.into_iter().map(|scan| scan.name).collect();
    store.scan(primary)?;
    if names.len() < 2 {
        return Err(Error::usage("there is only one scan, so nothing to align"));
    }
    let task = evidence::base_task(store, &names)?;
    let fixed = Side::new(store, primary, task)?;
    let mut scans = Vec::new();
    let mut pictures = Vec::new();
    for name in names.iter().filter(|name| *name != primary) {
        let moving = Side::new(store, name, task)?;
        let fit = fit_scan(name, &fixed, &moving)?;
        let warp = Warp::new(&fit, &fixed.surfaces, &moving.surfaces, &fixed.geometry)?;
        let path = store.dir("pictures")?.join(format!("align-{name}.png"));
        picture::overlay(&path, &fixed.smooth, &moving.smooth, &warp)?;
        pictures.push(path);
        scans.push(fit);
    }
    let alignment = Alignment {
        primary: primary.into(),
        task: task.into(),
        scans,
    };
    write_json_atomic(&file(store), &alignment)?;
    let mut value = serde_json::to_value(&alignment)?;
    value["pictures"] = json!(pictures);
    value["picture_colors"] = json!("primary scan red, other scan cyan, matching areas grey");
    Ok(value)
}

fn fit_scan(name: &str, fixed: &Side, moving: &Side) -> Result<ScanFit> {
    let everything = |side: &Side| {
        let mut all = Surface::default();
        for surface in side.surfaces.values() {
            all.points.extend(&surface.points);
            all.normals.extend(&surface.normals);
        }
        all
    };
    let (all_fixed, all_moving) = (everything(fixed), everything(moving));
    if all_fixed.points.len() < MIN_BODY_POINTS || all_moving.points.len() < MIN_BODY_POINTS {
        return Err(Error::usage("the scans show too little bone to be aligned"));
    }
    // 1. Every shift at once, on a coarse lattice that fits into memory.
    let span = |s: &Surface| {
        let low = s.points.iter().fold(DVec3::INFINITY, |a, &b| a.min(b));
        s.points.iter().fold(DVec3::NEG_INFINITY, |a, &b| a.max(b)) - low
    };
    let room = span(&all_fixed) + span(&all_moving);
    let mm = (room.x * room.y * room.z / 30e6).cbrt().max(2.0);
    let shift = best_shift(
        &Lattice::new(&all_fixed.points, mm),
        &Lattice::new(&all_moving.points, mm),
    );
    let start = Rigid {
        translation: shift,
        ..Rigid::IDENTITY
    };
    // 2. All bones as one body, with a wide reach first.
    let covers = |p: DVec3| moving.covers(p);
    let whole = Target {
        surface: &all_moving,
        covers: &covers,
    };
    let source = all_fixed.thinned(40_000);
    let mut coarse = start;
    for (reach, keep) in [(12.0, 0.6), (6.0, 0.6), (REACH_MM, 0.7)] {
        coarse = match_surfaces(&source, &whole, coarse, reach, keep, 60);
    }

    // 3. Every body on its own, the largest shared one first.
    let mut fits: Vec<BodyFit> = Vec::new();
    let mut order: Vec<&String> = fixed
        .surfaces
        .keys()
        .filter(|body| moving.surfaces.contains_key(*body))
        .collect();
    let visible = |body: &String| {
        let seen = |p: &&DVec3| moving.covers(coarse.apply(**p));
        fixed.surfaces[body].points.par_iter().filter(seen).count()
    };
    order.sort_by_cached_key(|body| std::cmp::Reverse(visible(body)));
    let Some(main_body) = order.first().map(|body| body.to_string()) else {
        return Err(Error::usage("the scans show no bone in common"));
    };
    for body in order {
        let start = fits.first().map_or(coarse, |main: &BodyFit| main.transform);
        let fitted = fit_body(body, fixed, moving, start);
        let good = fitted.quality.is_some_and(|q| {
            q.overlap >= MIN_OVERLAP && q.points >= MIN_BODY_POINTS && q.median_mm < 1.0
        }) && fitted
            .correlation
            .is_some_and(|c| c >= MIN_BODY_CORRELATION);
        if good || fits.is_empty() {
            fits.push(fitted);
        }
    }
    let main = fits[0].clone();
    let (dice, shared) = shared_dice(fixed, moving, main.transform);
    let quality = main
        .quality
        .ok_or_else(|| Error::Internal("no fit".into()))?;
    if quality.overlap < MIN_OVERLAP || dice < MIN_DICE || shared < MIN_SHARED_MM3 {
        return Err(Error::rejected(
            "alignment_failed",
            format!(
                "scan {name:?} does not fit the primary scan: is it the same person and place?"
            ),
            json!({ "surface_overlap": quality.overlap, "dice": dice, "shared_mm3": shared }),
        ));
    }
    for fit in fits.iter_mut().skip(1) {
        fit.movement_mm = Some(movement(
            &fixed.surfaces[&fit.body],
            fit.transform,
            main.transform,
        ));
    }
    // 4. Bodies without a fit follow the nearest one that has a fit.
    let fitted = fits.clone();
    let center = |surface: &Surface| {
        surface.points.iter().sum::<DVec3>() / surface.points.len().max(1) as f64
    };
    let mut names: Vec<&String> = fixed
        .surfaces
        .keys()
        .chain(moving.surfaces.keys())
        .collect();
    names.sort();
    names.dedup();
    for body in names {
        if fitted.iter().any(|fit| fit.body == *body) {
            continue;
        }
        let place = match fixed.surfaces.get(body) {
            Some(surface) => center(surface),
            None => main
                .transform
                .inverse()
                .apply(center(&moving.surfaces[body])),
        };
        let nearest = fitted
            .iter()
            .min_by(|a, b| {
                let distance = |fit: &BodyFit| center(&fixed.surfaces[&fit.body]).distance(place);
                distance(a).total_cmp(&distance(b))
            })
            .unwrap_or(&main);
        fits.push(BodyFit {
            body: body.clone(),
            transform: nearest.transform,
            follows: Some(nearest.body.clone()),
            quality: None,
            correlation: None,
            movement_mm: None,
        });
    }
    Ok(ScanFit {
        scan: name.into(),
        main_body,
        dice,
        shared_cm3: shared / 1000.0,
        bodies: fits,
    })
}

fn fit_body(body: &str, fixed: &Side, moving: &Side, start: Rigid) -> BodyFit {
    let covers = |p: DVec3| moving.covers(p);
    let fixed_covers = |p: DVec3| fixed.covers(p);
    let source = fixed.surfaces[body].thinned(60_000);
    let target = Target {
        surface: &moving.surfaces[body],
        covers: &covers,
    };
    let mut transform = match_surfaces(&source, &target, start, 8.0, 0.6, 60);
    transform = match_surfaces(&source, &target, transform, REACH_MM, 0.6, 60);
    // Trimming keeps parts without counterpart out, but also drops the points that hold the
    // rotation best. So widen it to what really matches.
    let overlap = judge(&source, &fixed_covers, &target, transform, REACH_MM).overlap;
    let keep = (0.9 * overlap).clamp(0.6, 0.95);
    transform = match_surfaces(&source, &target, transform, REACH_MM, keep, 60);
    let points = fixed.surfaces[body].thinned(30_000);
    let (refined, correlation) = match_images(&fixed.smooth, &moving.smooth, &points, transform);
    BodyFit {
        body: body.into(),
        transform: refined,
        follows: None,
        quality: Some(judge(&source, &fixed_covers, &target, refined, REACH_MM)),
        correlation: Some(correlation),
        movement_mm: None,
    }
}

fn movement(surface: &Surface, a: Rigid, b: Rigid) -> [f64; 2] {
    let mut distances: Vec<f64> = surface
        .points
        .iter()
        .map(|&p| a.apply(p).distance(b.apply(p)))
        .collect();
    distances.sort_by(f64::total_cmp);
    [
        distances[distances.len() / 2],
        distances[distances.len() - 1],
    ]
}

/// Dice of the bone where both scans have data, and the size of that area.
fn shared_dice(fixed: &Side, moving: &Side, transform: Rigid) -> (f64, f64) {
    const MM: f64 = 2.0;
    let (low, high) = fixed.geometry.world_bounds();
    let (low, high) = (DVec3::from_array(low), DVec3::from_array(high));
    let count = ((high - low) / MM).to_array().map(|v| v as usize + 1);
    let [both, a, b, ab] = (0..count[2])
        .into_par_iter()
        .map(|z| {
            let mut sums = [0u64; 4];
            for y in 0..count[1] {
                for x in 0..count[0] {
                    let p = low + DVec3::new(x as f64, y as f64, z as f64) * MM;
                    let q = transform.apply(p);
                    if fixed.covers(p) && moving.covers(q) {
                        let (a, b) = (fixed.is_bone(p), moving.is_bone(q));
                        for (sum, hit) in sums.iter_mut().zip([true, a, b, a && b]) {
                            *sum += u64::from(hit);
                        }
                    }
                }
            }
            sums
        })
        .reduce(|| [0; 4], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    let dice = 2.0 * ab as f64 / ((a + b) as f64).max(1.0);
    (dice, both as f64 * MM.powi(3))
}

/// Where every point of the primary scan lies in another scan. Close to a body its own transform
/// counts; in between, the transforms change over smoothly.
pub enum Warp {
    Rigid(Rigid),
    Field {
        low: DVec3,
        mm: f64,
        dims: [usize; 3],
        /// Position minus what the main transform gives.
        offsets: Vec<[f32; 3]>,
        main: Rigid,
    },
}

impl Warp {
    pub fn new(
        fit: &ScanFit,
        fixed: &BTreeMap<String, Surface>,
        moving: &BTreeMap<String, Surface>,
        area: &VolumeGeometry,
    ) -> Result<Self> {
        let main = fit.bodies[0].transform;
        // Bodies with the same transform act as one.
        let mut groups: Vec<(Rigid, Vec<DVec3>)> = Vec::new();
        for body in &fit.bodies {
            let mut points = Vec::new();
            if let Some(surface) = fixed.get(&body.body) {
                points.extend(&surface.points);
            }
            if let Some(surface) = moving.get(&body.body) {
                let back = body.transform.inverse();
                points.extend(surface.points.iter().map(|&p| back.apply(p)));
            }
            let own = body.follows.as_ref().unwrap_or(&body.body);
            let index = fit
                .bodies
                .iter()
                .filter(|b| b.follows.is_none())
                .position(|b| b.body == *own)
                .unwrap_or(0);
            if groups.len() <= index {
                groups.resize_with(index + 1, || (main, Vec::new()));
            }
            if body.follows.is_none() {
                groups[index].0 = body.transform;
            }
            groups[index].1.extend(points);
        }
        if groups.len() == 1 {
            return Ok(Self::Rigid(main));
        }
        // The field only matters near the bones; further out the nearest border value is used.
        let all = || groups.iter().flat_map(|group| &group.1);
        let (scan_low, scan_high) = area.world_bounds();
        let low = all().fold(DVec3::from_array(scan_low), |a, &b| a.min(b));
        let high = all().fold(DVec3::from_array(scan_high), |a, &b| a.max(b));
        let size = high - low;
        let mm = (size.x * size.y * size.z / 20e6).cbrt().max(1.0);
        let dims = (size / mm).to_array().map(|v| v as usize + 2);
        let count = dims.iter().product::<usize>();
        let position = |i: usize| {
            let v = [i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1])];
            low + DVec3::from_array(v.map(|v| v as f64)) * mm
        };
        let mut sums = vec![[0f32; 4]; count];
        for (transform, points) in &groups {
            let mut mask = vec![false; count];
            for &p in points {
                let v = ((p - low) / mm).round().to_array().map(|v| v as usize);
                mask[v[0] + dims[0] * (v[1] + dims[1] * v[2])] = true;
            }
            let distances = edt_3d_sq(&mask, dims, [mm as f32; 3]);
            sums.par_iter_mut()
                .zip(&distances)
                .enumerate()
                .for_each(|(i, (sum, &squared))| {
                    let p = position(i);
                    let offset = transform.apply(p) - main.apply(p);
                    let weight = 1.0 / (squared * squared + 0.05);
                    for (sum, value) in sum.iter_mut().zip(offset.to_array()) {
                        *sum += weight * value as f32;
                    }
                    sum[3] += weight;
                });
        }
        let offsets = sums
            .into_par_iter()
            .map(|[x, y, z, w]| [x / w, y / w, z / w])
            .collect();
        Ok(Self::Field {
            low,
            mm,
            dims,
            offsets,
            main,
        })
    }

    /// The transform of the main body.
    pub fn main(&self) -> Rigid {
        match self {
            Self::Rigid(transform) => *transform,
            Self::Field { main, .. } => *main,
        }
    }

    pub fn apply(&self, p: DVec3) -> DVec3 {
        match self {
            Self::Rigid(transform) => transform.apply(p),
            Self::Field {
                low,
                mm,
                dims,
                offsets,
                main,
            } => {
                let last = DVec3::from_array(dims.map(|d| d as f64 - 1.0));
                let v = ((p - *low) / *mm).clamp(DVec3::ZERO, last);
                let linear = |t: f32| [0.0, 1.0 - t, t, 0.0];
                let offset =
                    [0, 1, 2].map(|a| f64::from(interpolate(v, *dims, linear, |i| offsets[i][a])));
                main.apply(p) + DVec3::from_array(offset)
            }
        }
    }
}

/// The warp of an aligned scan, for building and refining.
pub fn warp(
    fit: &ScanFit,
    primary: &Evidence,
    own: &Evidence,
    area: &VolumeGeometry,
) -> Result<Warp> {
    Warp::new(fit, &surfaces(primary), &surfaces(own), area)
}
