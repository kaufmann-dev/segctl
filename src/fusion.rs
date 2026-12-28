//! All scans and model results of one person, combined at any place of the target grid.

use glam::DVec3;
use maskctl::geometry::{VolumeGeometry, VoxelBox};
use rayon::prelude::*;

use crate::{
    Error, Result,
    align::{self, Alignment, Warp, body::body_of, fit::Rigid},
    evidence::{self, Evidence},
    store::Store,
    volume::Volume,
};

/// Scans blend into each other over this distance from the border of a scan, so that no step
/// appears.
const BLEND_MM: f64 = 8.0;
/// Head start of all structures against the background, in log-odds. The model loses more thin
/// bone than it invents.
const BIAS: f32 = 0.5;
/// Two scans contradict each other when one is this sure of bone and the other of no bone.
const SURE: f32 = 2.0;
/// Free space around the structures in a new grid.
const MARGIN_MM: f64 = 10.0;

/// A structure that at least one model result contains.
#[derive(Clone, Debug)]
pub struct Structure {
    pub id: u16,
    pub name: String,
    /// Bone or tooth, as opposed to soft tissue or an air space.
    pub solid: bool,
}

struct Source {
    name: String,
    volume: Volume,
    evidence: Evidence,
    /// Position of every structure in `evidence.classes`.
    classes: Vec<Option<usize>>,
    warp: Warp,
    scale: Scale,
}

impl Source {
    /// HU on the scale of the primary scan and the distance from the border of this scan.
    fn hu(&self, p: DVec3) -> Option<(f32, f64)> {
        let v = self.volume.geometry.world_to_voxel_vec(p);
        let hu = self.volume.sample(v)?;
        Some((self.scale.apply(hu), self.volume.border_distance(v)))
    }
}

/// Turns the HU of a scan into those of the primary scan. Other tube voltages show bone brighter
/// or darker.
#[derive(Clone, Copy, Debug)]
struct Scale {
    from: f32,
    to: f32,
    bone_gain: f32,
}

impl Scale {
    const SAME: Self = Self {
        from: 0.0,
        to: 0.0,
        bone_gain: 1.0,
    };

    fn apply(&self, hu: f32) -> f32 {
        if hu > self.from {
            self.to + (hu - self.from) * self.bone_gain
        } else {
            // Air is -1000 in every scan.
            -1000.0 + (hu + 1000.0) * (self.to + 1000.0) / (self.from + 1000.0)
        }
    }

    /// Fits soft tissue and bone from pairs (primary, other) of values at the same places.
    fn fit(pairs: &[(f32, f32)]) -> Self {
        let median = |mut values: Vec<f32>| {
            values.sort_by(f32::total_cmp);
            values.get(values.len() / 2).copied()
        };
        let soft = |v: f32| v.abs() < 150.0;
        let (to, from): (Vec<f32>, Vec<f32>) = pairs
            .iter()
            .filter(|(a, b)| soft(*a) && soft(*b))
            .copied()
            .unzip();
        let (Some(to), Some(from)) = (median(to), median(from)) else {
            return Self::SAME;
        };
        let gains = pairs
            .iter()
            .filter(|(a, b)| *a > 400.0 && *b > 400.0)
            .map(|(a, b)| (a - to) / (b - from))
            .collect();
        Self {
            from,
            to,
            bone_gain: median(gains).unwrap_or(1.0).clamp(0.5, 2.0),
        }
    }
}

/// What is known about one place.
#[derive(Clone, Debug, Default)]
pub struct Spot {
    /// HU on the scale of the primary scan. `None` where no scan has data.
    pub hu: Option<f32>,
    /// Log-odds per structure.
    pub odds: Vec<f32>,
    /// Two scans clearly show something different.
    pub conflict: bool,
    /// Log-odds of a single scan, kept to avoid allocating per voxel.
    own: Vec<f32>,
}

/// Everything known about a box of the target grid. Values are ordered x fastest.
pub struct Region {
    pub bbox: VoxelBox,
    pub dims: [usize; 3],
    /// `NaN` where no scan has data.
    pub image: Vec<f32>,
    pub conflict: Vec<bool>,
    /// Log-odds, all structures of a voxel next to each other.
    odds: Vec<f32>,
}

impl Region {
    /// Log-odds of all structures at a voxel.
    pub fn spot(&self, voxel: usize) -> &[f32] {
        let count = self.odds.len() / self.image.len();
        &self.odds[voxel * count..(voxel + 1) * count]
    }
}

pub struct Fusion {
    pub grid: VolumeGeometry,
    pub structures: Vec<Structure>,
    sources: Vec<Source>,
}

fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Fusion {
    /// Loads the scans in order of priority, the primary one first. Without a grid, one is made
    /// around all structures with the given spacing.
    pub fn load(
        store: &Store,
        alignment: &Alignment,
        grid: Option<VolumeGeometry>,
        spacing: f64,
    ) -> Result<Self> {
        let mut sources: Vec<Source> = Vec::new();
        let scans = std::iter::once((&alignment.primary, None))
            .chain(alignment.scans.iter().map(|fit| (&fit.scan, Some(fit))));
        for (name, fit) in scans {
            let evidence = evidence::load(store, name, &alignment.task)?;
            let volume = store.volume(name)?;
            let (mut warp, mut scale) = (Warp::Rigid(Rigid::IDENTITY), Scale::SAME);
            if let (Some(fit), Some(primary)) = (fit, sources.first()) {
                warp = align::warp(fit, &primary.evidence, &evidence, &primary.volume.geometry)?;
                scale = Scale::fit(&value_pairs(&primary.volume, &volume, &warp));
            }
            sources.push(Source {
                name: name.clone(),
                volume,
                evidence,
                classes: Vec::new(),
                warp,
                scale,
            });
        }
        let mut structures: Vec<Structure> = sources
            .iter()
            .flat_map(|source| &source.evidence.classes)
            .map(|class| Structure {
                id: class.id,
                name: class.name.clone(),
                solid: body_of(&class.name).is_some(),
            })
            .collect();
        structures.sort_by_key(|s| s.id);
        structures.dedup_by_key(|s| s.id);
        for source in &mut sources {
            source.classes = structures
                .iter()
                .map(|s| source.evidence.classes.iter().position(|c| c.id == s.id))
                .collect();
        }
        let grid = match grid {
            Some(grid) => grid,
            None => grid_around(&sources, spacing)?,
        };
        Ok(Self {
            grid,
            structures,
            sources,
        })
    }

    pub fn scan_names(&self) -> Vec<&str> {
        self.sources.iter().map(|s| s.name.as_str()).collect()
    }

    pub fn dims(&self) -> [usize; 3] {
        self.grid.dimensions.map(|d| d as usize)
    }

    /// HU of one scan on the scale of the primary scan, at a voxel of the target grid.
    pub fn scan_hu(&self, scan: usize, voxel: DVec3) -> Option<f32> {
        let p = self.grid.voxel_to_world_vec(voxel);
        let source = &self.sources[scan];
        Some(source.hu(source.warp.apply(p))?.0)
    }

    /// Combines all scans at a voxel position of the target grid. `spot` is reused, because this
    /// runs for every voxel.
    pub fn spot(&self, voxel: DVec3, spot: &mut Spot) {
        let p = self.grid.voxel_to_world_vec(voxel);
        let count = self.structures.len();
        spot.hu = None;
        spot.conflict = false;
        spot.odds.clear();
        spot.odds.resize(count, -8.0);
        let (mut hu_sum, mut hu_total, mut total) = (0.0f32, 0.0f32, 0.0f32);
        // Solid log-odds and edge weight of the first scan that shows this place.
        let mut first: Option<(f32, f32)> = None;
        for source in &self.sources {
            let q = source.warp.apply(p);
            let Some((hu, border)) = source.hu(q) else {
                continue;
            };
            let edge = (smoothstep(border / BLEND_MM) as f32).max(1e-3);
            let v = source.evidence.grid.world_to_voxel_vec(q);
            spot.own.clear();
            spot.own
                .extend(source.classes.iter().map(|class| match class {
                    Some(class) => source.evidence.classes[*class].log_odds(v),
                    None => -8.0,
                }));
            let solid = self
                .structures
                .iter()
                .zip(&spot.own)
                .filter(|(structure, _)| structure.solid)
                .fold(-8.0f32, |most, (_, odds)| most.max(*odds));
            let mut hu_weight = edge;
            let mut weight = edge;
            match first {
                None => first = Some((solid, edge)),
                Some((primary, primary_edge)) => {
                    if solid.min(primary) < -SURE && solid.max(primary) > SURE {
                        spot.conflict = true;
                    }
                    // Where the scans clearly disagree, the first one wins.
                    let gap = f64::from((solid - primary).abs());
                    hu_weight *= 1.0 - 0.999 * smoothstep((gap - 4.0) / 4.0) as f32;
                    weight = hu_weight;
                    if solid < primary {
                        // The models lose thin bone more often than they invent any. So another
                        // scan may add bone, but only takes some away where the first one ends.
                        weight *= 1.0 - 0.999 * primary_edge;
                    }
                }
            }
            hu_sum += hu_weight * hu;
            hu_total += hu_weight;
            for (sum, own) in spot.odds.iter_mut().zip(&spot.own) {
                *sum = if total == 0.0 { 0.0 } else { *sum } + weight * own;
            }
            total += weight;
        }
        if total > 0.0 {
            spot.hu = Some(hu_sum / hu_total);
            for value in &mut spot.odds {
                *value /= total;
            }
        }
    }

    /// The label of a place, or 0 for background.
    pub fn label(&self, odds: &[f32]) -> u16 {
        let chance = |odds: f32| 1.0 / (1.0 + (-odds).exp());
        let (mut best, mut most, mut sum) = (0, 0.0f32, 0.0f32);
        for (structure, &value) in self.structures.iter().zip(odds) {
            let chance = chance(value);
            sum += chance;
            if chance > most {
                (best, most) = (structure.id, chance);
            }
        }
        let nothing = (1.0 - sum).max(1e-6);
        if most * BIAS.exp() > nothing { best } else { 0 }
    }

    /// The most likely bone, or the most likely thing that is not bone (0 for nothing).
    pub fn best(&self, odds: &[f32], solid: bool) -> u16 {
        let best = self
            .structures
            .iter()
            .zip(odds)
            .filter(|(structure, _)| structure.solid == solid)
            .max_by(|a, b| a.1.total_cmp(b.1));
        match best {
            Some((structure, odds)) if solid || *odds > 0.0 => structure.id,
            _ => 0,
        }
    }

    /// Log-odds that a place is bone of any kind. Positive exactly where `label` gives bone, as
    /// long as no air space competes.
    pub fn bone(&self, odds: &[f32]) -> f32 {
        let chance: f32 = self
            .structures
            .iter()
            .zip(odds)
            .filter(|(structure, _)| structure.solid)
            .map(|(_, odds)| 1.0 / (1.0 + (-odds).exp()))
            .sum();
        let chance = chance.clamp(3e-4, 1.0 - 3e-4);
        (chance / (1.0 - chance)).ln() + BIAS
    }

    /// Everything known about one box.
    pub fn region(&self, bbox: VoxelBox) -> Region {
        let dims = bbox.size().map(|d| d as usize);
        let [nx, ny, nz] = dims;
        let count = self.structures.len();
        let mut image = vec![f32::NAN; nx * ny * nz];
        let mut conflict = vec![false; image.len()];
        let mut odds = vec![0f32; image.len() * count];
        image
            .par_chunks_mut(nx)
            .zip(conflict.par_chunks_mut(nx))
            .zip(odds.par_chunks_mut(nx * count))
            .enumerate()
            .for_each(|(row, ((image, conflict), odds))| {
                let mut spot = Spot::default();
                let low = bbox.min.map(f64::from);
                let y = low[1] + (row % ny) as f64;
                let z = low[2] + (row / ny) as f64;
                for x in 0..nx {
                    self.spot(DVec3::new(low[0] + x as f64, y, z), &mut spot);
                    image[x] = spot.hu.unwrap_or(f32::NAN);
                    conflict[x] = spot.conflict;
                    odds[x * count..(x + 1) * count].copy_from_slice(&spot.odds);
                }
            });
        Region {
            bbox,
            dims,
            image,
            conflict,
            odds,
        }
    }
}

/// Values (primary, other) of two aligned scans on a coarse lattice.
fn value_pairs(primary: &Volume, other: &Volume, warp: &Warp) -> Vec<(f32, f32)> {
    const MM: f64 = 2.0;
    let step = primary.geometry.spacing.map(|s| (MM / s).max(1.0));
    let count: [usize; 3] =
        std::array::from_fn(|a| (f64::from(primary.geometry.dimensions[a]) / step[a]) as usize);
    (0..count.iter().product::<usize>())
        .into_par_iter()
        .filter_map(|i| {
            let v = [
                i % count[0],
                i / count[0] % count[1],
                i / (count[0] * count[1]),
            ];
            let v = DVec3::from_array(std::array::from_fn(|a| v[a] as f64 * step[a]));
            let q = warp.apply(primary.geometry.voxel_to_world_vec(v));
            let b = other.sample(other.geometry.world_to_voxel_vec(q))?;
            Some((primary.sample(v)?, b))
        })
        .collect()
}

/// A grid along the patient axes around all structures of all scans.
fn grid_around(sources: &[Source], spacing: f64) -> Result<VolumeGeometry> {
    let (mut low, mut high) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for source in sources {
        // Positions of a field are only defined on the primary side, so go back rigidly. The
        // margin covers the difference.
        let back = source.warp.main().inverse();
        for class in &source.evidence.classes {
            for voxel in class.likely() {
                let v = DVec3::from_array(voxel.map(|v| v as f64));
                let p = back.apply(source.evidence.grid.voxel_to_world_vec(v));
                (low, high) = (low.min(p), high.max(p));
            }
        }
    }
    if low.x > high.x {
        return Err(Error::usage("the models found no structure in the scans"));
    }
    let start = ((low - MARGIN_MM) / spacing).floor() * spacing;
    let count = ((high + MARGIN_MM - start) / spacing).ceil().to_array();
    // Index x runs to the patient's left and y to the back, as in most scans.
    let end = start.x + count[0] * spacing;
    let back = start.y + count[1] * spacing;
    VolumeGeometry::new(
        count.map(|c| c as u32 + 1),
        [
            [-spacing, 0.0, 0.0, end],
            [0.0, -spacing, 0.0, back],
            [0.0, 0.0, spacing, start.z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "mm",
    )
}
