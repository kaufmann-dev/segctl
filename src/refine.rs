//! Recomputes the border between bone and everything else in one region.
//!
//! Every voxel gets a chance of being bone from the model, the grey values and the seeds. Then
//! neighbours agree with each other unless an edge in the scan lies between them (a random walker
//! with priors). Current labels at the border of the region stay, so that no ridge appears there.
//! Earlier decisions about single voxels stay as well.

use std::{path::Path, time::Instant};

use maskctl::{
    geometry::VoxelBox,
    math::topology::connected_components_3d,
    ops::harness::{EditOptions, finalize_edit, parse_sweep_spec, run_parameter_sweep},
    render::raycast::RenderMode,
    store::{
        manifest::{ChangeStats, RevisionManifest, RoiVolume},
        workspace::Workspace,
    },
};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    Error, Result, align,
    fusion::{Fusion, Region},
    store::Store,
    wall,
};

/// Name of these edits in the history of the workspace.
const COMMAND: &str = "refine";
const MAX_VOXELS: u64 = 8_000_000;
/// Over this distance from the border of the region, the evidence takes over from the labels.
const FADE_MM: f64 = 2.0;
/// Smaller loose pieces of bone are removed.
const MIN_PIECE_MM3: f64 = 2.0;
/// A seed also counts for similar voxels up to about this distance.
const SEED_MM: f64 = 1.5;
/// Log-odds of clear air at weight 1. This overrules even a model that is sure of bone.
const AIR: f64 = 9.0;
/// Log-odds of a clear wall at weight 1. A model that is sure of no bone still wins, because the
/// lining of air spaces looks like a wall too.
const WALL: f64 = 6.0;
/// Log-odds next to a seed.
const SEED: f64 = 9.0;
/// Below these log-odds the model does not know which bone a voxel could belong to.
const UNKNOWN: f32 = -5.0;
/// Free voxels that the solver needs around the region to judge walls and edges.
pub const PAD: u32 = 6;

/// How much each source counts.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Weights {
    pub model: f64,
    pub wall: f64,
    pub air: f64,
    pub bias: f64,
}

impl Weights {
    fn set(&mut self, name: &str, value: f64) -> Result<()> {
        *match name {
            "model" => &mut self.model,
            "wall" => &mut self.wall,
            "air" => &mut self.air,
            "bias" => &mut self.bias,
            _ => {
                return Err(Error::usage(
                    "--sweep takes model, wall, air or bias, such as wall=0,0.5,1",
                ));
            }
        } = value;
        Ok(())
    }
}

/// Points that belong to one line; a single point is allowed.
pub type Line = Vec<[u32; 3]>;

pub struct Options<'a> {
    pub workspace: &'a Path,
    pub branch: Option<&'a str>,
    pub bbox: VoxelBox,
    pub weights: Weights,
    pub sweep: Option<&'a str>,
    /// Lines that are bone for sure, and lines that are not.
    pub bone: &'a [Line],
    pub empty: &'a [Line],
    /// Slice axis (0 to 2) for the comparison picture instead of a 3D view.
    pub slice_axis: Option<usize>,
}

pub fn run(store: &Store, options: &Options) -> Result<Value> {
    let ws = Workspace::open(options.workspace)?;
    let branch = ws.resolve_branch(options.branch)?;
    let head = ws.resolve_rev(&branch, None)?;
    let parent = ws.manifest(head)?;
    let grid = parent.geometry.clone();
    let bbox = options
        .bbox
        .clamped(grid.dimensions)
        .ok_or_else(|| Error::usage("--box lies outside the volume"))?;
    if bbox.voxel_count() > MAX_VOXELS {
        return Err(Error::usage(format!(
            "the box has {} million voxels, the limit is {} million",
            bbox.voxel_count() / 1_000_000,
            MAX_VOXELS / 1_000_000
        )));
    }
    for point in options.bone.iter().chain(options.empty).flatten() {
        if !bbox.contains(*point) {
            return Err(Error::usage(format!("seed {point:?} lies outside --box")));
        }
    }
    let fusion = Fusion::load(store, &align::load(store)?, Some(grid.clone()), 1.0)?;
    let signals = Signals::new(&fusion, bbox.padded(PAD, grid.dimensions), grid.spacing);
    let old = parent.load_roi(&ws.objects_dir(), signals.region.bbox)?;
    let mut seeds = Seeds::from_history(&ws, head, &signals.region)?;
    seeds.draw(options.bone, BONE);
    seeds.draw(options.empty, EMPTY);
    seeds.spread(&signals, grid.spacing);

    let solve = |weights: Weights| -> Result<(RevisionManifest, ChangeStats)> {
        let new = signals.solve(&fusion, &old, bbox, &weights, &seeds, grid.spacing);
        parent.apply_roi(&ws.objects_dir(), &new)
    };
    let volume = grid.voxel_volume_mm3();
    let describe = |weights: Weights, stats: &ChangeStats| {
        (
            json!({ "weights": weights, "bone": options.bone, "empty": options.empty }),
            format!(
                "refine {bbox:?}: +{:.1} -{:.1} mm3",
                stats.added as f64 * volume,
                stats.removed as f64 * volume
            ),
        )
    };
    let only: Vec<u16> = fusion
        .structures
        .iter()
        .filter(|s| s.solid)
        .map(|s| s.id)
        .collect();
    if let Some(sweep) = options.sweep {
        let (name, values) = parse_sweep_spec(sweep)?;
        options.weights.clone().set(&name, 0.0)?;
        return run_parameter_sweep(
            &ws,
            &branch,
            head,
            &parent,
            COMMAND,
            &name,
            &values,
            Some(bbox),
            RenderMode::Smooth,
            options.slice_axis,
            Some(&only),
            |value| {
                let mut weights = options.weights;
                weights.set(&name, value)?;
                let (manifest, stats) = solve(weights)?;
                let (metrics, summary) = describe(weights, &stats);
                let title = format!("+{} -{}", stats.added, stats.removed);
                Ok((manifest, stats, metrics, title, summary))
            },
        );
    }
    let started = Instant::now();
    let (candidate, stats) = solve(options.weights)?;
    let (metrics, summary) = describe(options.weights, &stats);
    let edit = EditOptions {
        preview: true,
        preview_slice_axis: options.slice_axis,
        render_only_labels: Some(only),
        ..EditOptions::default()
    };
    finalize_edit(
        &ws,
        &branch,
        head,
        &parent,
        &candidate,
        &stats,
        Some(bbox),
        COMMAND,
        json!({ "box": bbox }),
        summary,
        metrics,
        &edit,
        started,
    )
}

/// What the scans and models say about a region, before any weighting.
pub struct Signals {
    pub region: Region,
    /// Log-odds of bone of any kind.
    pub solid: Vec<f32>,
    pub wall: Vec<f32>,
    /// 1 where there is clearly air.
    pub air: Vec<f32>,
    /// Typical HU difference between neighbours without an edge.
    noise: f32,
}

impl Signals {
    pub fn new(fusion: &Fusion, bbox: VoxelBox, spacing: [f64; 3]) -> Self {
        let region = fusion.region(bbox);
        let count = region.image.len();
        let solid: Vec<f32> = (0..count)
            .into_par_iter()
            .map(|i| fusion.bone(region.spot(i)))
            .collect();
        let quiet: Vec<bool> = solid.iter().map(|odds| *odds < -5.0).collect();
        let wall = wall::signal(&region.image, &quiet, region.dims, spacing);
        let air = region
            .image
            .par_iter()
            .map(|hu| ((-250.0 - hu) / 300.0).clamp(0.0, 1.0))
            .collect();
        let mut steps: Vec<f32> = region
            .image
            .windows(2)
            .zip(&quiet)
            .filter(|(pair, quiet)| **quiet && pair.iter().all(|hu| hu.abs() < 200.0))
            .map(|(pair, _)| (pair[0] - pair[1]).abs())
            .collect();
        steps.sort_by(f32::total_cmp);
        let noise = steps
            .get(steps.len() / 2)
            .map_or(40.0, |v| v * 1.5)
            .clamp(20.0, 150.0);
        Self {
            region,
            solid,
            wall,
            air,
            noise,
        }
    }

    fn solve(
        &self,
        fusion: &Fusion,
        old: &RoiVolume,
        bbox: VoxelBox,
        weights: &Weights,
        seeds: &Seeds,
        spacing: [f64; 3],
    ) -> RoiVolume {
        let dims = self.region.dims;
        let [nx, ny, _] = dims;
        let is_solid = |label: u16| fusion.structures.iter().any(|s| s.solid && s.id == label);
        let was: Vec<bool> = old.data.iter().map(|l| is_solid(*l)).collect();
        // Chance of bone per voxel, and how far a voxel is inside the region.
        let depth = |i: usize| {
            let p = [i % nx, i / nx % ny, i / (nx * ny)];
            (0..3)
                .map(|a| {
                    let v = p[a] as f64 + f64::from(self.region.bbox.min[a]);
                    let to_low = v - f64::from(bbox.min[a]);
                    let to_high = f64::from(bbox.max[a]) - v;
                    to_low.min(to_high) * spacing[a]
                })
                .fold(f64::INFINITY, f64::min)
        };
        let prior: Vec<(f32, bool)> = (0..was.len())
            .into_par_iter()
            .map(|i| {
                let current = if was[i] { 1.0 } else { 0.0 };
                match seeds.kind[i] {
                    BONE => return (1.0, true),
                    EMPTY => return (0.0, true),
                    KEEP => return (current, true),
                    _ => {}
                }
                let depth = depth(i);
                if depth <= 0.0 {
                    return (current, true);
                }
                let odds = weights.model * f64::from(self.solid[i])
                    + weights.wall * WALL * f64::from(self.wall[i])
                    - weights.air * AIR * f64::from(self.air[i])
                    + SEED * f64::from(seeds.pull[i])
                    + weights.bias;
                let chance = 1.0 / (1.0 + (-odds).exp());
                let t = (depth / FADE_MM).min(1.0);
                let mix = f64::from(current) * (1.0 - t) + chance * t;
                (mix as f32, false)
            })
            .collect();
        let bone = random_walk(&prior, &self.region.image, dims, self.noise);

        let mut new = old.clone();
        new.data.par_iter_mut().enumerate().for_each(|(i, label)| {
            let now = bone[i] > 0.5;
            if now == was[i] {
                return;
            }
            // Existing bone keeps its label. Only voxels that change get a new one.
            *label = match now {
                true if self.solid[i] < UNKNOWN => nearest_label(old, i, &is_solid)
                    .unwrap_or_else(|| fusion.best(self.region.spot(i), true)),
                _ => fusion.best(self.region.spot(i), now),
            };
        });
        let solid: Vec<bool> = new.data.iter().map(|label| is_solid(*label)).collect();
        self.drop_specks(&mut new, fusion, &solid, seeds, spacing);
        new
    }

    /// Removes loose pieces that are too small to be real: new specks, and crumbs of old bone
    /// that lost their connection.
    fn drop_specks(
        &self,
        new: &mut RoiVolume,
        fusion: &Fusion,
        bone: &[bool],
        seeds: &Seeds,
        spacing: [f64; 3],
    ) {
        let dims = self.region.dims;
        let (pieces, sizes) = connected_components_3d(bone, dims, true);
        let least = MIN_PIECE_MM3 / spacing.iter().product::<f64>();
        let mut keep: Vec<bool> = sizes.iter().map(|size| *size as f64 >= least).collect();
        for (i, piece) in pieces.iter().enumerate().filter(|(_, piece)| **piece > 0) {
            // A piece at the border may go on outside.
            let p = [i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1])];
            let border = (0..3).any(|a| p[a] == 0 || p[a] + 1 == dims[a]);
            if border || matches!(seeds.kind[i], BONE | KEEP) {
                keep[*piece as usize - 1] = true;
            }
        }
        for (i, piece) in pieces.iter().enumerate() {
            if *piece > 0 && !keep[*piece as usize - 1] {
                new.data[i] = fusion.best(self.region.spot(i), false);
            }
        }
    }
}

/// The label of the closest bone within a few voxels.
fn nearest_label(labels: &RoiVolume, voxel: usize, solid: &dyn Fn(u16) -> bool) -> Option<u16> {
    const REACH: i64 = 8;
    let [nx, ny, nz] = labels.size().map(|d| d as i64);
    let voxel = voxel as i64;
    let p = [voxel % nx, voxel / nx % ny, voxel / (nx * ny)];
    let mut best: Option<(i64, u16)> = None;
    for z in (p[2] - REACH).max(0)..=(p[2] + REACH).min(nz - 1) {
        for y in (p[1] - REACH).max(0)..=(p[1] + REACH).min(ny - 1) {
            for x in (p[0] - REACH).max(0)..=(p[0] + REACH).min(nx - 1) {
                let label = labels.data[(x + nx * (y + ny * z)) as usize];
                let far = (x - p[0]).pow(2) + (y - p[1]).pow(2) + (z - p[2]).pow(2);
                if best.is_none_or(|(least, _)| far < least) && solid(label) {
                    best = Some((far, label));
                }
            }
        }
    }
    best.map(|(_, label)| label)
}

const BONE: u8 = 1;
const EMPTY: u8 = 2;
const KEEP: u8 = 3;

/// What has been decided about single voxels, by drawing lines or by editing.
struct Seeds {
    bbox: VoxelBox,
    dims: [usize; 3],
    /// `BONE`, `EMPTY`, `KEEP` for voxels that stay as they are, or 0.
    kind: Vec<u8>,
    /// Influence of lines on similar voxels nearby, from -1 to 1.
    pull: Vec<f32>,
}

impl Seeds {
    fn new(bbox: VoxelBox) -> Self {
        let dims = bbox.size().map(|d| d as usize);
        let count = dims.iter().product();
        Self {
            bbox,
            dims,
            kind: vec![0; count],
            pull: vec![0.0; count],
        }
    }

    /// Repeats the decisions of all earlier revisions: lines of earlier calls still count, and
    /// voxels that other commands changed stay. The latest decision wins.
    fn from_history(ws: &Workspace, head: u64, region: &Region) -> Result<Self> {
        let mut seeds = Self::new(region.bbox);
        let mut revisions = ws.primary_ancestors(head)?;
        revisions.reverse();
        for pair in revisions.windows(2) {
            let meta = ws.meta(pair[1])?;
            let touched = meta.changed_bbox.and_then(|b| b.intersect(region.bbox));
            if meta.command == COMMAND {
                let lines = |name: &str| -> Vec<Line> {
                    serde_json::from_value(meta.result[name].clone()).unwrap_or_default()
                };
                seeds.draw(&lines("bone"), BONE);
                seeds.draw(&lines("empty"), EMPTY);
            } else if touched.is_some() {
                let load = |rev| ws.manifest(rev)?.load_roi(&ws.objects_dir(), region.bbox);
                let (before, after) = (load(pair[0])?, load(pair[1])?);
                for (kind, (a, b)) in seeds
                    .kind
                    .iter_mut()
                    .zip(before.data.iter().zip(&after.data))
                {
                    if a != b {
                        *kind = KEEP;
                    }
                }
            }
        }
        Ok(seeds)
    }

    fn draw(&mut self, lines: &[Line], value: u8) {
        for line in lines {
            let ends = line.windows(2).map(|pair| (pair[0], pair[1]));
            let single = line.first().map(|p| (*p, *p)).into_iter();
            for (from, to) in single.chain(ends) {
                let far = (0..3).map(|a| from[a].abs_diff(to[a])).max().unwrap_or(0);
                for step in 0..=far {
                    let t = f64::from(step) / f64::from(far.max(1));
                    let p: [u32; 3] = std::array::from_fn(|a| {
                        (f64::from(from[a]) + (f64::from(to[a]) - f64::from(from[a])) * t).round()
                            as u32
                    });
                    // Older lines may reach out of the region.
                    if self.bbox.contains(p) {
                        let l: [usize; 3] =
                            std::array::from_fn(|a| (p[a] - self.bbox.min[a]) as usize);
                        self.kind[l[0] + self.dims[0] * (l[1] + self.dims[1] * l[2])] = value;
                    }
                }
            }
        }
    }

    /// Lets the lines count for similar voxels nearby.
    fn spread(&mut self, signals: &Signals, spacing: [f64; 3]) {
        let [nx, ny, nz] = self.dims;
        let image = &signals.region.image;
        let reach = spacing.map(|s| (2.0 * SEED_MM / s).ceil() as i64);
        for center in 0..self.kind.len() {
            let sign = match self.kind[center] {
                BONE => 1.0,
                EMPTY => -1.0,
                _ => continue,
            };
            let p = [center % nx, center / nx % ny, center / (nx * ny)];
            for z in -reach[2]..=reach[2] {
                for y in -reach[1]..=reach[1] {
                    for x in -reach[0]..=reach[0] {
                        let q = [p[0] as i64 + x, p[1] as i64 + y, p[2] as i64 + z];
                        if (0..3).any(|a| q[a] < 0 || q[a] >= [nx, ny, nz][a] as i64) {
                            continue;
                        }
                        let i = q[0] as usize + nx * (q[1] as usize + ny * q[2] as usize);
                        let away = [x, y, z]
                            .iter()
                            .zip(spacing)
                            .map(|(v, s)| (*v as f64 * s / SEED_MM).powi(2))
                            .sum::<f64>();
                        let other = (image[i] - image[center]) / (4.0 * signals.noise);
                        let pull = (-away as f32 - other * other).exp();
                        if pull > self.pull[i].abs() {
                            self.pull[i] = sign * pull;
                        }
                    }
                }
            }
        }
    }
}

/// Smooths the chances except across edges of the image. Fixed voxels keep theirs. Solved with
/// conjugate gradients.
fn random_walk(prior: &[(f32, bool)], image: &[f32], dims: [usize; 3], noise: f32) -> Vec<f32> {
    /// Pull of a voxel towards its own evidence, compared with one neighbour.
    const PULL: f32 = 1.0;
    let count = prior.len();
    let stride = [1, dims[0], dims[0] * dims[1]];
    // Links to the next voxel along each axis.
    let links: Vec<[f32; 3]> = (0..count)
        .into_par_iter()
        .map(|i| {
            let p = [i % dims[0], i / dims[0] % dims[1], i / stride[2]];
            std::array::from_fn(|a| {
                if p[a] + 1 == dims[a] {
                    return 0.0;
                }
                // Above this, brighter bone is not another structure.
                let bone = |hu: f32| {
                    if hu.is_nan() {
                        -1000.0
                    } else {
                        hu.clamp(-1000.0, 700.0)
                    }
                };
                let step = (bone(image[i]) - bone(image[i + stride[a]])) / (3.0 * noise);
                (-step * step).exp().max(1e-3)
            })
        })
        .collect();
    let pull = |i: usize| {
        let (chance, _) = prior[i];
        PULL * (0.1 + 2.0 * (chance - 0.5).abs())
    };
    // Applies the system matrix to the free voxels. `value` holds the fixed ones as well when
    // `with_fixed`, which gives the right-hand side.
    let around = |value: &dyn Fn(usize) -> f32, i: usize| {
        let p = [i % dims[0], i / dims[0] % dims[1], i / stride[2]];
        let (mut sum, mut weight) = (0.0, 0.0);
        for a in 0..3 {
            if p[a] > 0 {
                let w = links[i - stride[a]][a];
                sum += w * value(i - stride[a]);
                weight += w;
            }
            let w = links[i][a];
            if w > 0.0 {
                sum += w * value(i + stride[a]);
                weight += w;
            }
        }
        (sum, weight)
    };
    let mut x: Vec<f32> = prior.iter().map(|p| p.0).collect();
    let apply = |v: &[f32], out: &mut [f32]| {
        out.par_iter_mut().enumerate().for_each(|(i, out)| {
            *out = if prior[i].1 {
                0.0
            } else {
                let (sum, weight) = around(&|j| if prior[j].1 { 0.0 } else { v[j] }, i);
                (weight + pull(i)) * v[i] - sum
            };
        });
    };
    let diagonal: Vec<f32> = (0..count)
        .into_par_iter()
        .map(|i| around(&|_| 0.0, i).1 + pull(i))
        .collect();
    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.par_chunks(4096)
            .zip(b.par_chunks(4096))
            .map(|(a, b)| a.iter().zip(b).map(|(a, b)| f64::from(a * b)).sum::<f64>())
            .sum()
    };
    // Residual of the start, including the pull and the fixed neighbours.
    let mut r = vec![0f32; count];
    r.par_iter_mut().enumerate().for_each(|(i, r)| {
        if !prior[i].1 {
            let (sum, weight) = around(&|j| x[j], i);
            *r = sum - weight * x[i];
        }
    });
    let mut z: Vec<f32> = r.par_iter().zip(&diagonal).map(|(r, d)| r / d).collect();
    let mut p = z.clone();
    let mut q = vec![0f32; count];
    let mut size = dot(&r, &z);
    let goal = size * 1e-6;
    for _ in 0..200 {
        if size <= goal.max(1e-12) {
            break;
        }
        apply(&p, &mut q);
        let step = (size / dot(&p, &q)) as f32;
        x.par_iter_mut().zip(&p).for_each(|(x, p)| *x += step * p);
        r.par_iter_mut().zip(&q).for_each(|(r, q)| *r -= step * q);
        z.par_iter_mut()
            .zip(&r)
            .zip(&diagonal)
            .for_each(|((z, r), d)| *z = r / d);
        let next = dot(&r, &z);
        let keep = (next / size) as f32;
        p.par_iter_mut()
            .zip(&z)
            .for_each(|(p, z)| *p = z + keep * *p);
        size = next;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_voxels_keep_their_value() {
        let prior: Vec<(f32, bool)> = (0..1000).map(|i| (0.9, i == 555)).collect();
        let mut fixed = prior.clone();
        fixed[555].0 = 0.0;
        let bone = random_walk(&fixed, &[50.0; 1000], [10; 3], 40.0);
        assert_eq!(bone[555], 0.0);
        assert!(bone[554] < bone[0]);
    }

    #[test]
    fn unknown_bone_takes_the_label_next_to_it() {
        let bbox = VoxelBox::full([20, 20, 20]);
        let mut labels = RoiVolume::empty(bbox);
        for (x, label) in [(3, 7), (12, 3), (9, 5)] {
            labels.set_local(x, 10, 10, label);
        }
        let voxel = labels.idx(8, 10, 10);
        // Label 5 is closest, but it is an air space.
        assert_eq!(
            nearest_label(&labels, voxel, &|label| label == 3 || label == 7),
            Some(3)
        );
        assert_eq!(nearest_label(&labels, voxel, &|label| label == 9), None);
    }
}
