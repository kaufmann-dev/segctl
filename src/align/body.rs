//! Rigid bodies: which labels move together, and their surfaces.

use std::collections::BTreeMap;

use glam::DVec3;
use rayon::prelude::*;

use crate::evidence::Evidence;

/// The rigid body that a structure belongs to. `None` for soft tissue and air, which follow the
/// bones around them.
pub fn body_of(label: &str) -> Option<&str> {
    match label {
        "mandible" | "teeth_lower" | "lower_jawbone" => Some("jaw"),
        "skull" | "teeth_upper" | "upper_jawbone" => Some("skull"),
        // Single teeth, such as `lower_left_canine_fdi33`. The pulp inside them is no hard tissue.
        _ if label.contains("_fdi") && !label.contains("_pulp_") => {
            Some(if label.starts_with("lower_") {
                "jaw"
            } else {
                "skull"
            })
        }
        "sacrum" | "hip_left" | "hip_right" => Some("pelvis"),
        "sternum" => Some("chest"),
        _ if label.starts_with("rib_") => Some("chest"),
        _ if label.starts_with("vertebrae_") => Some(label),
        _ if ["femur_", "humerus_", "scapula_", "clavicula_"]
            .iter()
            .any(|bone| label.starts_with(bone)) =>
        {
            Some(label)
        }
        _ => None,
    }
}

/// Points on the surface of a body with outward normals, in patient space (mm).
#[derive(Clone, Default)]
pub struct Surface {
    pub points: Vec<DVec3>,
    pub normals: Vec<DVec3>,
}

impl Surface {
    /// At most `count` points, evenly picked.
    pub fn thinned(&self, count: usize) -> Self {
        let every = self.points.len().div_ceil(count.max(1)).max(1);
        Self {
            points: self.points.iter().copied().step_by(every).collect(),
            normals: self.normals.iter().copied().step_by(every).collect(),
        }
    }

    fn extend(&mut self, other: Self) {
        self.points.extend(other.points);
        self.normals.extend(other.normals);
    }
}

/// Surfaces of all bodies in a model result, placed between voxels where the probability is one
/// half.
pub fn surfaces(evidence: &Evidence) -> BTreeMap<String, Surface> {
    let mut members: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, class) in evidence.classes.iter().enumerate() {
        if let Some(body) = body_of(&class.name) {
            members.entry(body).or_default().push(index);
        }
    }
    members
        .into_iter()
        .map(|(body, classes)| (body.to_string(), surface(evidence, &classes)))
        .collect()
}

/// Zero crossings of the strongest log-odds of several classes along the grid lines.
fn surface(evidence: &Evidence, classes: &[usize]) -> Surface {
    let boxes: Vec<_> = classes
        .iter()
        .map(|&c| evidence.classes[c].bounds())
        .collect();
    let low: [usize; 3] = std::array::from_fn(|a| boxes.iter().map(|b| b.0[a]).min().unwrap_or(0));
    let high: [usize; 3] = std::array::from_fn(|a| boxes.iter().map(|b| b.1[a]).max().unwrap_or(0));
    let field = |v: [i64; 3]| {
        classes
            .iter()
            .map(|&c| evidence.classes[c].at(v))
            .fold(f32::NEG_INFINITY, f32::max)
    };
    let grid = &evidence.grid;
    (low[2]..high[2])
        .into_par_iter()
        .map(|z| {
            let mut out = Surface::default();
            for y in low[1]..high[1] {
                for x in low[0]..high[0] {
                    let here = [x as i64, y as i64, z as i64];
                    let value = field(here);
                    for axis in 0..3 {
                        let mut next = here;
                        next[axis] += 1;
                        // Where the scan cuts through a bone there is no real surface.
                        if next[axis] >= i64::from(grid.dimensions[axis]) {
                            continue;
                        }
                        let other = field(next);
                        if (value > 0.0) == (other > 0.0) {
                            continue;
                        }
                        let part = f64::from(value / (value - other));
                        let mut position = DVec3::from_array(here.map(|v| v as f64));
                        position[axis] += part;
                        let from = if part < 0.5 { here } else { next };
                        let slope = DVec3::from_array(std::array::from_fn(|a| {
                            let (mut up, mut down) = (from, from);
                            up[a] += 1;
                            down[a] -= 1;
                            f64::from(field(up) - field(down)) / grid.spacing[a]
                        }));
                        // Probability falls towards the outside.
                        let direction = -slope / DVec3::from_array(grid.spacing);
                        let normal = grid.voxel_dir_to_world(direction);
                        if let Some(normal) = normal.try_normalize() {
                            out.points.push(grid.voxel_to_world_vec(position));
                            out.normals.push(normal);
                        }
                    }
                }
            }
            out
        })
        .reduce(Surface::default, |mut a, b| {
            a.extend(b);
            a
        })
}

/// Finds the nearest surface point within a fixed distance.
pub struct Finder {
    cell: f64,
    low: DVec3,
    dims: [usize; 3],
    /// Start of every cell in `order`.
    starts: Vec<u32>,
    order: Vec<u32>,
    points: Vec<DVec3>,
}

impl Finder {
    pub fn new(points: &[DVec3], reach: f64) -> Self {
        let low = points.iter().fold(DVec3::INFINITY, |a, &b| a.min(b));
        let high = points.iter().fold(DVec3::NEG_INFINITY, |a, &b| a.max(b));
        let dims = ((high - low) / reach)
            .floor()
            .to_array()
            .map(|v| v.max(0.0) as usize + 1);
        let cell_of = |p: DVec3| {
            let c = ((p - low) / reach).to_array().map(|v| v as usize);
            c[0] + dims[0] * (c[1] + dims[1] * c[2])
        };
        let mut starts = vec![0u32; dims.iter().product::<usize>() + 1];
        for &p in points {
            starts[cell_of(p) + 1] += 1;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut next = starts.clone();
        let mut order = vec![0u32; points.len()];
        for (i, &p) in points.iter().enumerate() {
            let slot = &mut next[cell_of(p)];
            order[*slot as usize] = i as u32;
            *slot += 1;
        }
        Self {
            cell: reach,
            low,
            dims,
            starts,
            order,
            points: points.to_vec(),
        }
    }

    /// Index and distance of the nearest point, if it is within reach.
    pub fn nearest(&self, p: DVec3) -> Option<(usize, f64)> {
        let c = ((p - self.low) / self.cell).floor();
        let mut best = (usize::MAX, self.cell * self.cell);
        let range = |a: usize| {
            let from = (c[a] - 1.0).max(0.0) as usize;
            let to = (c[a] + 2.0).clamp(0.0, self.dims[a] as f64) as usize;
            from..to
        };
        for z in range(2) {
            for y in range(1) {
                for x in range(0) {
                    let cell = x + self.dims[0] * (y + self.dims[1] * z);
                    for &i in
                        &self.order[self.starts[cell] as usize..self.starts[cell + 1] as usize]
                    {
                        let d = self.points[i as usize].distance_squared(p);
                        if d < best.1 {
                            best = (i as usize, d);
                        }
                    }
                }
            }
        }
        (best.0 != usize::MAX).then(|| (best.0, best.1.sqrt()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_belong_to_bodies() {
        assert_eq!(body_of("teeth_lower"), Some("jaw"));
        assert_eq!(body_of("vertebrae_C3"), Some("vertebrae_C3"));
        assert_eq!(body_of("rib_left_4"), Some("chest"));
        assert_eq!(body_of("sinus_frontal"), None);
        assert_eq!(body_of("lower_left_canine_fdi33"), Some("jaw"));
        assert_eq!(body_of("lower_left_canine_pulp_fdi133"), None);
    }

    #[test]
    fn finder_agrees_with_a_full_search() {
        let point = |i: usize| {
            let i = i as f64;
            DVec3::new((i * 7.13) % 31.0, (i * 3.77) % 23.0, (i * 1.91) % 17.0)
        };
        let points: Vec<DVec3> = (0..2000).map(point).collect();
        let finder = Finder::new(&points, 3.0);
        for i in 0..300 {
            let p = point(i * 13 + 5000) + DVec3::splat(0.4);
            let nearest = points
                .iter()
                .map(|q| q.distance(p))
                .fold(f64::MAX, f64::min);
            match finder.nearest(p) {
                Some((_, d)) => assert!((d - nearest).abs() < 1e-9),
                None => assert!(nearest >= 3.0),
            }
        }
    }
}
