//! Lists places where the labelmap is doubtful, worst first. This is the work list of the agent.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::Path,
};

use maskctl::{
    analyze::save_scan_selection,
    geometry::VoxelBox,
    images::sample_image,
    math::sdf::gaussian_blur_3d,
    store::{manifest::RevisionManifest, workspace::Workspace},
};
use serde_json::{Value, json};

use crate::{
    Error, Result,
    align::{self, body::body_of},
    evidence::{self, Evidence},
    fusion::Fusion,
    picture::{Canvas, grey},
    refine::{PAD, Signals},
    store::Store,
};

/// Voxels per side of the blocks that are examined at once.
const BLOCK: u32 = 96;
/// Voxels per side of the cells that join neighbouring finds.
const CELL: u32 = 4;
/// Finds further apart than this are separate entries.
const SPAN_MM: f64 = 20.0;
const MIN_MM3: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Reason {
    BoneInAir,
    WallNotLabelled,
    ModelUnsure,
    ModelsDisagree,
    ScansDisagree,
}

impl Reason {
    const ALL: [Self; 5] = [
        Self::BoneInAir,
        Self::WallNotLabelled,
        Self::ModelUnsure,
        Self::ModelsDisagree,
        Self::ScansDisagree,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::BoneInAir => "bone_in_air",
            Self::WallNotLabelled => "wall_not_labelled",
            Self::ModelUnsure => "model_unsure",
            Self::ModelsDisagree => "models_disagree",
            Self::ScansDisagree => "scans_disagree",
        }
    }

    /// How likely a find of this kind is a real error.
    fn weight(self) -> f64 {
        match self {
            Self::BoneInAir | Self::ScansDisagree => 1.0,
            Self::WallNotLabelled => 1.5,
            Self::ModelUnsure | Self::ModelsDisagree => 0.5,
        }
    }

    /// The sweep that is worth trying first.
    fn sweep(self) -> &'static str {
        match self {
            Self::BoneInAir => "air=0.5,1,1.5",
            Self::WallNotLabelled => "wall=0.5,0.75,1,1.25",
            _ => "bias=-1,0,1",
        }
    }
}

pub struct Options<'a> {
    pub workspace: &'a Path,
    pub branch: Option<&'a str>,
    pub bbox: Option<VoxelBox>,
    pub limit: usize,
}

/// Cells of one reason with their voxels.
type Cells = HashMap<[u32; 3], Vec<[u32; 3]>>;

struct Entry {
    reason: Reason,
    voxels: Vec<[u32; 3]>,
    score: f64,
}

pub fn run(store: &Store, options: &Options) -> Result<Value> {
    let ws = Workspace::open(options.workspace)?;
    let branch = ws.resolve_branch(options.branch)?;
    let head = ws.resolve_rev(&branch, None)?;
    let manifest = ws.manifest(head)?;
    let grid = manifest.geometry.clone();
    let area = match options.bbox {
        Some(bbox) => bbox
            .clamped(grid.dimensions)
            .ok_or_else(|| Error::usage("--box lies outside the volume"))?,
        None => VoxelBox::full(grid.dimensions),
    };
    let alignment = align::load(store)?;
    let fusion = Fusion::load(store, &alignment, Some(grid.clone()), 1.0)?;
    let others = other_models(store, &alignment.primary, &alignment.task)?;

    let mut found: HashMap<Reason, Cells> = HashMap::new();
    for block in blocks(area) {
        examine(&ws, &manifest, &fusion, &others, block, &mut found)?;
    }
    let voxel_mm3 = grid.voxel_volume_mm3();
    let mut entries: Vec<Entry> = Reason::ALL
        .into_iter()
        .filter_map(|reason| found.remove(&reason).map(|cells| (reason, cells)))
        .flat_map(|(reason, cells)| {
            group(cells, SPAN_MM / grid.spacing[0])
                .into_iter()
                .map(move |voxels| Entry {
                    reason,
                    score: voxels.len() as f64 * voxel_mm3 * reason.weight(),
                    voxels,
                })
        })
        .filter(|entry| entry.voxels.len() as f64 * voxel_mm3 >= MIN_MM3)
        .collect();
    entries.sort_by(|a, b| b.score.total_cmp(&a.score));

    let mut totals = serde_json::Map::new();
    for reason in Reason::ALL {
        let count = entries.iter().filter(|e| e.reason == reason).count();
        totals.insert(reason.name().into(), json!(count));
    }
    let folder = store.dir("pictures")?;
    let solid: Vec<u16> = fusion
        .structures
        .iter()
        .filter(|s| s.solid)
        .map(|s| s.id)
        .collect();
    let total = entries.len();
    let mut items = Vec::new();
    for (n, entry) in entries.iter().take(options.limit).enumerate() {
        let name = format!("survey.{}", n + 1);
        save_scan_selection(&ws, &branch, head, &name, &entry.voxels)?;
        let bbox = bounds(&entry.voxels);
        let center = middle(&entry.voxels);
        let path = folder.join(format!("survey-{}.png", n + 1));
        draw(&ws, &manifest, &solid, entry, center, &path)?;
        let work = bbox.padded(12, grid.dimensions);
        let numbers = [work.min, work.max]
            .concat()
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>();
        items.push(json!({
            "n": n + 1,
            "reason": entry.reason.name(),
            "selection": name,
            "volume_mm3": entry.voxels.len() as f64 * voxel_mm3,
            "center": center,
            "box": bbox,
            "picture": path,
            "next": format!("segctl refine --box {} --sweep {}", numbers.join(" "), entry.reason.sweep()),
        }));
    }
    Ok(json!({
        "branch": branch,
        "revision": head,
        "found": total,
        "by_reason": totals,
        "picture_colors": "bone outline yellow, find red",
        "items": items,
    }))
}

/// Results of other models for the same scan that know bones or teeth.
fn other_models(store: &Store, scan: &str, used: &str) -> Result<Vec<Evidence>> {
    let mut others = Vec::new();
    for entry in std::fs::read_dir(store.dir(&format!("models/{scan}"))?)? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let meta: evidence::ModelMeta = crate::store::read_json(&path)?;
        // Fast variants only serve to find the region.
        if meta.task == used || meta.task.contains(':') {
            continue;
        }
        let mut evidence = evidence::load(store, scan, &meta.task)?;
        evidence
            .classes
            .retain(|class| body_of(&class.name).is_some());
        if !evidence.classes.is_empty() {
            others.push(evidence);
        }
    }
    Ok(others)
}

fn blocks(area: VoxelBox) -> Vec<VoxelBox> {
    let steps = |a: usize| (area.min[a]..=area.max[a]).step_by(BLOCK as usize);
    let mut out = Vec::new();
    for z in steps(2) {
        for y in steps(1) {
            for x in steps(0) {
                let min = [x, y, z];
                let max = std::array::from_fn(|a| (min[a] + BLOCK - 1).min(area.max[a]));
                out.push(VoxelBox { min, max });
            }
        }
    }
    out
}

fn examine(
    ws: &Workspace,
    manifest: &RevisionManifest,
    fusion: &Fusion,
    others: &[Evidence],
    block: VoxelBox,
    found: &mut HashMap<Reason, Cells>,
) -> Result<()> {
    let grid = &manifest.geometry;
    let wide = block.padded(PAD, grid.dimensions);
    let labels = manifest.load_roi(&ws.objects_dir(), wide)?;
    if labels.data.iter().all(|label| *label == 0) {
        return Ok(());
    }
    let signals = Signals::new(fusion, wide, grid.spacing);
    let dims = signals.region.dims;
    let unsure: Vec<f32> = signals
        .solid
        .iter()
        .map(|odds| if odds.abs() < 1.0 { 1.0 } else { 0.0 })
        .collect();
    let unsure = gaussian_blur_3d(&unsure, dims, grid.spacing.map(|s| (1.0 / s) as f32));
    for z in block.min[2]..=block.max[2] {
        for y in block.min[1]..=block.max[1] {
            for x in block.min[0]..=block.max[0] {
                let p = [x, y, z];
                let l: [usize; 3] = std::array::from_fn(|a| (p[a] - wide.min[a]) as usize);
                let i = l[0] + dims[0] * (l[1] + dims[1] * l[2]);
                let label = labels.data[i];
                let bone = fusion.structures.iter().any(|s| s.solid && s.id == label);
                let odds = signals.solid[i];
                let mut note = |reason: Reason| {
                    let cell = p.map(|v| v / CELL);
                    found
                        .entry(reason)
                        .or_default()
                        .entry(cell)
                        .or_default()
                        .push(p);
                };
                if bone && signals.air[i] > 0.5 {
                    note(Reason::BoneInAir);
                }
                // Far from anything the model takes for bone, a ridge is skin or a vessel.
                if !bone && signals.wall[i] > 0.6 && odds > -5.0 {
                    note(Reason::WallNotLabelled);
                }
                if unsure[i] > 0.6 {
                    note(Reason::ModelUnsure);
                }
                if signals.region.conflict[i] {
                    note(Reason::ScansDisagree);
                }
                if !bone && odds < -1.0 && !others.is_empty() {
                    let world = grid.voxel_to_world_vec(p.map(f64::from).into());
                    let other = others.iter().any(|model| {
                        let v = model.grid.world_to_voxel_vec(world);
                        model.classes.iter().any(|class| class.log_odds(v) > 1.0)
                    });
                    if other {
                        note(Reason::ModelsDisagree);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Joins neighbouring cells, starting with the fullest, up to a distance from the start.
fn group(mut cells: Cells, span: f64) -> Vec<Vec<[u32; 3]>> {
    let mut order: Vec<([u32; 3], usize)> = cells.iter().map(|(c, v)| (*c, v.len())).collect();
    order.sort_by_key(|(cell, count)| (std::cmp::Reverse(*count), *cell));
    let mut groups = Vec::new();
    for (start, _) in order {
        if !cells.contains_key(&start) {
            continue;
        }
        let mut voxels = Vec::new();
        let mut queue = VecDeque::from([start]);
        let mut seen = HashSet::from([start]);
        while let Some(cell) = queue.pop_front() {
            let Some(own) = cells.remove(&cell) else {
                continue;
            };
            voxels.extend(own);
            for i in 0..27u32 {
                let step = [i % 3, i / 3 % 3, i / 9];
                // Wraps below zero, where no cell exists.
                let next: [u32; 3] = std::array::from_fn(|a| (cell[a] + step[a]).wrapping_sub(1));
                let near = (0..3).all(|a| {
                    (f64::from(next[a]) - f64::from(start[a])).abs() * f64::from(CELL) <= span
                });
                if near && cells.contains_key(&next) && seen.insert(next) {
                    queue.push_back(next);
                }
            }
        }
        groups.push(voxels);
    }
    groups
}

fn bounds(voxels: &[[u32; 3]]) -> VoxelBox {
    let mut bbox = VoxelBox {
        min: voxels[0],
        max: voxels[0],
    };
    for p in voxels {
        for a in 0..3 {
            bbox.min[a] = bbox.min[a].min(p[a]);
            bbox.max[a] = bbox.max[a].max(p[a]);
        }
    }
    bbox
}

/// The found voxel closest to the average position.
fn middle(voxels: &[[u32; 3]]) -> [u32; 3] {
    let mean: [f64; 3] = std::array::from_fn(|a| {
        voxels.iter().map(|p| f64::from(p[a])).sum::<f64>() / voxels.len() as f64
    });
    let distance = |p: &[u32; 3]| {
        (0..3)
            .map(|a| (f64::from(p[a]) - mean[a]).powi(2))
            .sum::<f64>()
    };
    voxels
        .iter()
        .copied()
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        .unwrap_or_default()
}

/// Three slices through a find: from below, from the front and from the side.
fn draw(
    ws: &Workspace,
    manifest: &RevisionManifest,
    solid: &[u16],
    entry: &Entry,
    center: [u32; 3],
    path: &Path,
) -> Result<()> {
    const HALF: u32 = 48;
    const ZOOM: usize = 4;
    const GAP: usize = 8;
    let grid = &manifest.geometry;
    let place = VoxelBox {
        min: center,
        max: center,
    };
    let bbox = place.padded(HALF, grid.dimensions);
    let image = sample_image(ws, "fused", grid, bbox)?;
    let labels = manifest.load_roi(&ws.objects_dir(), bbox)?;
    let dims = labels.size();
    let marked: HashSet<[u32; 3]> = entry.voxels.iter().copied().collect();
    let side = (2 * HALF + 1) as usize * ZOOM;
    let mut canvas = Canvas::new(3 * side + 2 * GAP, side);
    for (panel, [across, down, fixed]) in [[0, 1, 2], [0, 2, 1], [1, 2, 0]].into_iter().enumerate()
    {
        // Up in the picture is up in the patient, or front in slices seen from below.
        let direction = grid.index_to_world[if down == 1 { 1 } else { 2 }][down];
        let flip = direction > 0.0;
        for v in 0..side {
            for u in 0..side {
                let mut p = [0i64; 3];
                p[across] = i64::from(center[across]) - i64::from(HALF) + (u / ZOOM) as i64;
                let row = (v / ZOOM) as i64 - i64::from(HALF);
                p[down] = i64::from(center[down]) + if flip { -row } else { row };
                p[fixed] = i64::from(center[fixed]);
                let at = |p: [i64; 3]| -> Option<usize> {
                    let l: [i64; 3] = std::array::from_fn(|a| p[a] - i64::from(bbox.min[a]));
                    (0..3).all(|a| l[a] >= 0 && l[a] < dims[a] as i64).then(|| {
                        l[0] as usize + dims[0] * (l[1] as usize + dims[1] * l[2] as usize)
                    })
                };
                let Some(i) = at(p) else { continue };
                let value = grey(f64::from(image[i]));
                let bone = |p: [i64; 3]| at(p).is_some_and(|i| solid.contains(&labels.data[i]));
                // The outline runs along the edge of a bone voxel towards one that is not bone.
                let (iu, iv) = (u % ZOOM, v % ZOOM);
                let mut outline = false;
                if bone(p) {
                    for (axis, at_low, at_high) in [
                        (across, iu == 0, iu == ZOOM - 1),
                        (
                            down,
                            if flip { iv == ZOOM - 1 } else { iv == 0 },
                            if flip { iv == 0 } else { iv == ZOOM - 1 },
                        ),
                    ] {
                        for (hit, step) in [(at_low, -1), (at_high, 1)] {
                            let mut next = p;
                            next[axis] += step;
                            outline |= hit && !bone(next);
                        }
                    }
                }
                let color = if outline {
                    [250, 210, 60]
                } else if marked.contains(&p.map(|v| v as u32)) {
                    [value / 2 + 127, value / 2, value / 2]
                } else {
                    [value; 3]
                };
                canvas.set(panel * (side + GAP) + u, v, color);
            }
        }
    }
    canvas.save(path)
}
