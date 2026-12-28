//! Recomputes the border between bone and everything else in one region.
//!
//! Every voxel gets a chance of being bone from the evidence, and neighbours want to agree unless
//! an edge in the scan lies between them (a random walker with priors). Current labels at the
//! border of the region stay, so that no ridge appears there.

use std::{path::Path, time::Instant};

use maskctl::{
    geometry::VoxelBox,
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

const MAX_VOXELS: u64 = 8_000_000;
/// Over this distance from the border of the region, the evidence takes over from the labels.
const FADE_MM: f64 = 2.0;
/// New bone without contact to old bone must be at least this large.
const MIN_PIECE_MM3: f64 = 2.0;
/// Free voxels that the solver needs around the region to judge walls and edges.
const PAD: u32 = 6;

/// How much each source counts.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Weights {
    pub model: f64,
    pub edge: f64,
    pub wall: f64,
    pub air: f64,
    pub bias: f64,
}

impl Weights {
    fn set(&mut self, name: &str, value: f64) -> Result<()> {
        *match name {
            "model" => &mut self.model,
            "edge" => &mut self.edge,
            "wall" => &mut self.wall,
            "air" => &mut self.air,
            "bias" => &mut self.bias,
            _ => {
                return Err(Error::usage(
                    "--sweep takes model, edge, wall, air or bias, such as wall=0,0.5,1",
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
    let evidence = Evidence::new(&fusion, bbox.padded(PAD, grid.dimensions), grid.spacing);
    let old = parent.load_roi(&ws.objects_dir(), evidence.region.bbox)?;
    let seeds = Seeds::new(options.bone, options.empty, &evidence.region);

    let solve = |weights: Weights| -> Result<(RevisionManifest, ChangeStats)> {
        let new = evidence.solve(&fusion, &old, bbox, &weights, &seeds, grid.spacing);
        parent.apply_roi(&ws.objects_dir(), &new)
    };
    let volume = grid.voxel_volume_mm3();
    let describe = |weights: Weights, stats: &ChangeStats| {
        (
            json!({ "weights": weights, "seeds": options.bone.len() + options.empty.len() }),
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
            "refine",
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
        "refine",
        json!({ "box": bbox, "bone": options.bone, "empty": options.empty }),
        summary,
        metrics,
        &edit,
        started,
    )
}

/// What the scans and models say about a region, before any weighting.
struct Evidence {
    region: Region,
    /// Log-odds of bone of any kind.
    solid: Vec<f32>,
    wall: Vec<f32>,
    /// 1 where there is clearly air.
    air: Vec<f32>,
    /// Typical HU difference between neighbours without an edge.
    noise: f32,
}

impl Evidence {
    fn new(fusion: &Fusion, bbox: VoxelBox, spacing: [f64; 3]) -> Self {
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
                    1 => return (1.0, true),
                    2 => return (0.0, true),
                    _ => {}
                }
                let depth = depth(i);
                if depth <= 0.0 {
                    return (current, true);
                }
                let odds = weights.model * f64::from(self.solid[i])
                    + weights.wall * 6.0 * f64::from(self.wall[i])
                    - weights.air * 6.0 * f64::from(self.air[i])
                    + weights.bias;
                let chance = 1.0 / (1.0 + (-odds).exp());
                let t = (depth / FADE_MM).min(1.0);
                let mix = f64::from(current) * (1.0 - t) + chance * t;
                (mix as f32, false)
            })
            .collect();
        let bone = random_walk(
            &prior,
            &self.region.image,
            dims,
            weights.edge as f32,
            self.noise,
        );

        let mut new = old.clone();
        let mut added = vec![false; was.len()];
        new.data
            .par_iter_mut()
            .zip(&mut added)
            .enumerate()
            .for_each(|(i, (label, added))| {
                let now = bone[i] > 0.5;
                if prior[i].1 && seeds.kind[i] == 0 || now == was[i] {
                    return;
                }
                // Existing bone keeps its label. Only voxels that change get a new one.
                *label = fusion.best(self.region.spot(i), now);
                *added = now;
            });
        self.drop_specks(&mut new, old, &added, &was, seeds, spacing);
        new
    }

    /// Takes back new bone that touches no old bone and is too small to be real.
    fn drop_specks(
        &self,
        new: &mut RoiVolume,
        old: &RoiVolume,
        added: &[bool],
        was: &[bool],
        seeds: &Seeds,
        spacing: [f64; 3],
    ) {
        let bone: Vec<bool> = was
            .iter()
            .zip(added)
            .zip(new.data.iter().zip(&old.data))
            .map(|((was, added), (new, old))| *added || *was && new == old)
            .collect();
        let (pieces, sizes) =
            maskctl::math::topology::connected_components_3d(&bone, self.region.dims, true);
        let mut keep: Vec<bool> = sizes
            .iter()
            .map(|size| *size as f64 * spacing.iter().product::<f64>() >= MIN_PIECE_MM3)
            .collect();
        for (i, piece) in pieces.iter().enumerate() {
            if *piece > 0 && (was[i] || seeds.kind[i] == 1) {
                keep[*piece as usize - 1] = true;
            }
        }
        for (i, piece) in pieces.iter().enumerate() {
            if added[i] && !keep[*piece as usize - 1] {
                new.data[i] = old.data[i];
            }
        }
    }
}

/// Voxels that the agent has decided: 1 bone, 2 not bone.
struct Seeds {
    kind: Vec<u8>,
}

impl Seeds {
    fn new(bone: &[Line], empty: &[Line], region: &Region) -> Self {
        let mut kind = vec![0; region.image.len()];
        for (lines, value) in [(bone, 1), (empty, 2)] {
            for line in lines {
                let ends = line.windows(2).map(|pair| (pair[0], pair[1]));
                let single = line.first().map(|p| (*p, *p)).into_iter();
                for (from, to) in single.chain(ends) {
                    let far = (0..3).map(|a| from[a].abs_diff(to[a])).max().unwrap_or(0);
                    for step in 0..=far {
                        let t = f64::from(step) / f64::from(far.max(1));
                        let p: [usize; 3] = std::array::from_fn(|a| {
                            let v =
                                f64::from(from[a]) + (f64::from(to[a]) - f64::from(from[a])) * t;
                            v.round() as usize - region.bbox.min[a] as usize
                        });
                        kind[p[0] + region.dims[0] * (p[1] + region.dims[1] * p[2])] = value;
                    }
                }
            }
        }
        Self { kind }
    }
}

/// Smooths the chances except across edges of the image, further with a larger `edge`. Fixed voxels
/// keep theirs. Solved with conjugate gradients.
fn random_walk(
    prior: &[(f32, bool)],
    image: &[f32],
    dims: [usize; 3],
    edge: f32,
    noise: f32,
) -> Vec<f32> {
    /// Pull of a voxel towards its own evidence, compared with one neighbour at `edge` 1.
    const PULL: f32 = 0.2;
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
                edge * (-step * step).exp().max(1e-3)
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
    use crate::wall::tests::noise;

    #[test]
    fn the_border_moves_to_the_edge_of_the_image() {
        // The model puts the border 2 voxels too far; the image shows it at x = 15.
        let dims = [30, 20, 20];
        let mut noise = noise(3);
        let image: Vec<f32> = (0..12000)
            .map(|i| if i % 30 < 15 { 900.0 } else { 20.0 } + 40.0 * noise())
            .collect();
        let prior: Vec<(f32, bool)> = (0..12000)
            .map(|i| {
                let x = i % 30;
                let odds = (17.0 - x as f32) * 0.4;
                (1.0 / (1.0 + (-odds).exp()), x == 0 || x == 29)
            })
            .collect();
        let bone = random_walk(&prior, &image, dims, 1.0, 60.0);
        let border = |i: usize| (0..30).filter(|x| bone[i * 30 + x] > 0.5).count();
        let right = (0..400).filter(|i| border(*i) == 15).count();
        assert!(right > 380, "{right} of 400 rows");
    }

    #[test]
    fn fixed_voxels_keep_their_value() {
        let prior: Vec<(f32, bool)> = (0..1000).map(|i| (0.9, i == 555)).collect();
        let mut fixed = prior.clone();
        fixed[555].0 = 0.0;
        let bone = random_walk(&fixed, &[50.0; 1000], [10; 3], 1.0, 40.0);
        assert_eq!(bone[555], 0.0);
        assert!(bone[554] < bone[0]);
    }
}
