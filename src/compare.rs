//! Measures a labelmap against a reference labelmap.

use std::path::Path;

use maskctl::{
    codecs::load_volume, geometry::VoxelBox, math::edt::edt_3d_sq, store::workspace::Workspace,
};
use serde_json::{Value, json};

use crate::{Error, Result, align::body::body_of};

/// Bone that a ball of this radius does not fit into counts as thin.
const THIN_RADIUS_MM: f32 = 0.8;
/// Planes handled at once.
const SLAB: u32 = 48;

#[derive(Default)]
struct Counts {
    ours: u64,
    reference: u64,
    both: u64,
}

impl Counts {
    fn add(&mut self, ours: bool, reference: bool) {
        self.ours += u64::from(ours);
        self.reference += u64::from(reference);
        self.both += u64::from(ours && reference);
    }

    fn report(&self) -> Value {
        let share = |part: u64| 100.0 * part as f64 / self.reference.max(1) as f64;
        json!({
            "dice": 2.0 * self.both as f64 / (self.ours + self.reference).max(1) as f64,
            "missing_percent": share(self.reference - self.both),
            "extra_percent": share(self.ours - self.both),
            "reference_voxels": self.reference,
        })
    }
}

/// Compares the head of a workspace with a labelmap on the same grid. Bone and teeth count
/// together, and every label also on its own.
pub fn run(
    workspace: &Path,
    branch: Option<&str>,
    reference: &Path,
    bbox: Option<VoxelBox>,
) -> Result<Value> {
    let ws = Workspace::open(workspace)?;
    let branch = ws.resolve_branch(branch)?;
    let rev = ws.resolve_rev(&branch, None)?;
    let manifest = ws.manifest(rev)?;
    let other = load_volume(reference)?;
    let grid = &manifest.geometry;
    let same = grid.dimensions == other.geometry.dimensions
        && grid
            .index_to_world
            .iter()
            .flatten()
            .zip(other.geometry.index_to_world.iter().flatten())
            .all(|(a, b)| (a - b).abs() < 1e-3);
    if !same {
        return Err(Error::usage(
            "the reference has another grid (build with `--like REFERENCE` to compare)",
        ));
    }
    let names = ws.label_names_map()?;
    let solid: Vec<u16> = names
        .iter()
        .filter(|(_, name)| body_of(name).is_some())
        .map(|(id, _)| *id)
        .collect();
    let whole = VoxelBox::full(grid.dimensions);
    let bbox = match bbox {
        Some(bbox) => bbox
            .clamped(grid.dimensions)
            .ok_or_else(|| Error::usage("--box lies outside the volume"))?,
        None => whole,
    };

    let spacing = grid.spacing.map(|s| s as f32);
    // Voxels around a slab that can change whether bone in the slab is thin.
    let reach = spacing.map(|s| (2.0 * THIN_RADIUS_MM / s).ceil() as u32 + 1);
    let mut all = Counts::default();
    let mut thin = Counts::default();
    let mut labels: Vec<(u16, Counts)> = names.keys().map(|&id| (id, Counts::default())).collect();
    let dims = grid.dimensions.map(|d| d as usize);
    let mut z = bbox.min[2];
    while z <= bbox.max[2] {
        let mut slab = bbox;
        slab.min[2] = z;
        slab.max[2] = (z + SLAB - 1).min(bbox.max[2]);
        z = slab.max[2] + 1;
        let mut wide = slab;
        for (a, reach) in reach.into_iter().enumerate() {
            wide.min[a] = slab.min[a].saturating_sub(reach);
            wide.max[a] = (slab.max[a] + reach).min(grid.dimensions[a] - 1);
        }
        let ours = manifest.load_roi(&ws.objects_dir(), wide)?.data;
        let [nx, ny, nz] = wide.size().map(|d| d as usize);
        let place = |i: usize| {
            [i % nx, i / nx % ny, i / (nx * ny)]
                .iter()
                .zip(wide.min)
                .map(|(v, low)| *v as u32 + low)
                .collect::<Vec<u32>>()
        };
        let theirs: Vec<u16> = (0..nx * ny * nz)
            .map(|i| {
                let p = place(i);
                let [x, y, z] = [p[0] as usize, p[1] as usize, p[2] as usize];
                other.voxels.get_linear(x + dims[0] * (y + dims[1] * z))
            })
            .collect();
        let bone: Vec<bool> = theirs.iter().map(|l| solid.contains(l)).collect();
        let thick = opened(&bone, [nx, ny, nz], spacing);
        for i in 0..bone.len() {
            let p = place(i);
            if !slab.contains([p[0], p[1], p[2]]) || (ours[i] == 0 && theirs[i] == 0) {
                continue;
            }
            let mine = solid.contains(&ours[i]);
            all.add(mine, bone[i]);
            thin.add(mine, bone[i] && !thick[i]);
            for (id, counts) in &mut labels {
                counts.add(ours[i] == *id, theirs[i] == *id);
            }
        }
    }
    let mut summary = all.report();
    summary["thin_found_percent"] = json!(100.0 * thin.both as f64 / thin.reference.max(1) as f64);
    Ok(json!({
        "branch": branch,
        "revision": rev,
        "box": bbox,
        "bone_and_teeth": summary,
        "labels": labels
            .iter()
            .filter(|(_, c)| c.ours + c.reference > 0)
            .map(|(id, counts)| {
                let mut value = counts.report();
                value["id"] = json!(id);
                value["name"] = json!(names[id]);
                value
            })
            .collect::<Vec<_>>(),
    }))
}

/// What is left of a shape after a ball has been rolled along its inside.
fn opened(mask: &[bool], dims: [usize; 3], spacing: [f32; 3]) -> Vec<bool> {
    let outside: Vec<bool> = mask.iter().map(|m| !m).collect();
    if !outside.contains(&true) {
        return mask.to_vec();
    }
    let radius = THIN_RADIUS_MM * THIN_RADIUS_MM + 1e-3;
    let core: Vec<bool> = edt_3d_sq(&outside, dims, spacing)
        .iter()
        .map(|d| *d > radius)
        .collect();
    if !core.contains(&true) {
        return vec![false; mask.len()];
    }
    edt_3d_sq(&core, dims, spacing)
        .iter()
        .map(|d| *d <= radius)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_removes_walls_and_keeps_blocks() {
        let dims = [30, 30, 30];
        let mask: Vec<bool> = (0..27000)
            .map(|i| {
                let (x, z) = (i % 30, i / 900);
                x == 5 || (12..24).contains(&x) && (8..20).contains(&z)
            })
            .collect();
        let opened = opened(&mask, dims, [0.4; 3]);
        assert!(!opened[5 + 30 * (15 + 30 * 15)]);
        assert!(opened[18 + 30 * (15 + 30 * 14)]);
        assert!(opened[12 + 30 * (15 + 30 * 14)]);
    }
}
