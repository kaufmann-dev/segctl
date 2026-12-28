//! Rigid fits: exhaustive translation search, surface matching and matching of the grey values.

use glam::{DMat3, DVec3};
use rayon::prelude::*;
use rustfft::{FftDirection, FftPlanner, num_complex::Complex32};
use serde::{Deserialize, Serialize};

use super::body::{Finder, Surface};
use crate::volume::{cubic, interpolate, nearest};

/// Moves points of the primary scan to where the same anatomy lies in another scan.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Rigid {
    pub rotation: DMat3,
    pub translation: DVec3,
}

impl Rigid {
    pub const IDENTITY: Self = Self {
        rotation: DMat3::IDENTITY,
        translation: DVec3::ZERO,
    };

    pub fn apply(&self, p: DVec3) -> DVec3 {
        self.rotation * p + self.translation
    }

    pub fn inverse(&self) -> Self {
        let rotation = self.rotation.transpose();
        Self {
            rotation,
            translation: -(rotation * self.translation),
        }
    }

    pub fn angle_deg(&self) -> f64 {
        let trace = self.rotation.x_axis.x + self.rotation.y_axis.y + self.rotation.z_axis.z;
        ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// Turns by `w` around `center` and shifts by `d` after this transform.
    fn then(&self, w: DVec3, d: DVec3, center: DVec3) -> Self {
        let turn = match w.length() {
            angle if angle > 1e-12 => DMat3::from_axis_angle(w / angle, angle),
            _ => DMat3::IDENTITY,
        };
        Self {
            rotation: turn * self.rotation,
            translation: turn * (self.translation - center) + center + d,
        }
    }
}

/// Solves a symmetric 6x6 system. `None` when the points do not hold all directions.
fn solve(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    let scale = (0..6).map(|i| a[i][i]).fold(0.0, f64::max);
    for i in 0..6 {
        let pivot = (i..6).max_by(|&p, &q| a[p][i].abs().total_cmp(&a[q][i].abs()))?;
        a.swap(i, pivot);
        b.swap(i, pivot);
        if a[i][i].abs() <= scale * 1e-12 {
            return None;
        }
        for row in i + 1..6 {
            let factor = a[row][i] / a[i][i];
            for column in i..6 {
                a[row][column] -= factor * a[i][column];
            }
            b[row] -= factor * b[i];
        }
    }
    for i in (0..6).rev() {
        for column in i + 1..6 {
            b[i] -= a[i][column] * b[column];
        }
        b[i] /= a[i][i];
    }
    Some(b)
}

/// Sums up least-squares rows `jacobian . step = residual`.
#[derive(Clone, Copy)]
struct Normal {
    a: [[f64; 6]; 6],
    b: [f64; 6],
}

impl Normal {
    const ZERO: Self = Self {
        a: [[0.0; 6]; 6],
        b: [0.0; 6],
    };

    fn add(&mut self, jacobian: [f64; 6], residual: f64, weight: f64) {
        for i in 0..6 {
            for j in 0..6 {
                self.a[i][j] += weight * jacobian[i] * jacobian[j];
            }
            self.b[i] += weight * jacobian[i] * residual;
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for i in 0..6 {
            for j in 0..6 {
                self.a[i][j] += other.a[i][j];
            }
            self.b[i] += other.b[i];
        }
        self
    }

    fn step(self) -> Option<(DVec3, DVec3)> {
        let s = solve(self.a, self.b)?;
        Some((DVec3::from_slice(&s[..3]), DVec3::from_slice(&s[3..])))
    }
}

/// How well two surfaces match.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Match {
    pub rms_mm: f64,
    pub median_mm: f64,
    /// The smaller of the two shares of surface, inside the other scan, that has a counterpart.
    pub overlap: f64,
    /// Surface points that both scans can show.
    pub points: usize,
}

/// Surface of one body in the other scan, ready for matching.
pub struct Target<'a> {
    pub surface: &'a Surface,
    /// Whether a position lies inside the other scan.
    pub covers: &'a (dyn Fn(DVec3) -> bool + Sync),
}

/// Point-to-plane matching. Only the best `keep` share of the visible points takes part, because
/// the scans may show different parts.
pub fn match_surfaces(
    source: &Surface,
    target: &Target,
    start: Rigid,
    reach: f64,
    keep: f64,
    rounds: usize,
) -> Rigid {
    let finder = Finder::new(&target.surface.points, reach);
    let mut transform = start;
    for _ in 0..rounds {
        let mut pairs: Vec<(f64, DVec3, usize)> = source
            .points
            .par_iter()
            .filter_map(|&p| {
                let q = transform.apply(p);
                if !(target.covers)(q) {
                    return None;
                }
                Some(match finder.nearest(q) {
                    Some((index, distance)) => (distance, q, index),
                    None => (f64::INFINITY, q, 0),
                })
            })
            .collect();
        let count = (pairs.len() as f64 * keep) as usize;
        if count < 200 {
            break;
        }
        pairs.select_nth_unstable_by(count, |a, b| a.0.total_cmp(&b.0));
        pairs.truncate(count);
        pairs.retain(|pair| pair.0.is_finite());
        if pairs.len() < 200 {
            break;
        }
        let center = pairs.iter().map(|pair| pair.1).sum::<DVec3>() / pairs.len() as f64;
        let mut normal = Normal::ZERO;
        for &(_, q, index) in &pairs {
            let n = target.surface.normals[index];
            let turn = (q - center).cross(n);
            let row = [turn.x, turn.y, turn.z, n.x, n.y, n.z];
            normal.add(row, (target.surface.points[index] - q).dot(n), 1.0);
        }
        let Some((w, d)) = normal.step() else { break };
        transform = transform.then(w, d, center);
        if w.length() < 1e-7 && d.length() < 1e-5 {
            break;
        }
    }
    transform
}

/// Judges a transform between the surfaces of one body in two scans.
pub fn judge(
    source: &Surface,
    source_covers: &(dyn Fn(DVec3) -> bool + Sync),
    target: &Target,
    transform: Rigid,
    reach: f64,
) -> Match {
    let share = |from: &Surface,
                 to: &Surface,
                 covers: &(dyn Fn(DVec3) -> bool + Sync),
                 transform: Rigid| {
        let finder = Finder::new(&to.points, reach);
        let found: Vec<Option<f64>> = from
            .points
            .par_iter()
            .filter_map(|&p| {
                let q = transform.apply(p);
                covers(q).then(|| {
                    finder
                        .nearest(q)
                        .map(|(index, _)| (to.points[index] - q).dot(to.normals[index]).abs())
                })
            })
            .collect();
        let visible = found.len();
        let mut distances: Vec<f64> = found.into_iter().flatten().collect();
        distances.sort_by(f64::total_cmp);
        (distances, visible)
    };
    let (distances, visible) = share(source, target.surface, target.covers, transform);
    let (back, back_visible) = share(target.surface, source, source_covers, transform.inverse());
    let part = |found: usize, visible: usize| found as f64 / visible.max(1) as f64;
    // The worst tenth is mostly anatomy that only one model result has.
    let good = &distances[..distances.len() * 9 / 10];
    Match {
        rms_mm: (good.iter().map(|d| d * d).sum::<f64>() / good.len().max(1) as f64).sqrt(),
        median_mm: distances
            .get(distances.len() / 2)
            .copied()
            .unwrap_or(f64::MAX),
        overlap: part(distances.len(), visible).min(part(back.len(), back_visible)),
        points: visible.min(back_visible),
    }
}

/// Grey values prepared for matching: slightly blurred, so that noise and sharp kernels do not
/// matter.
pub struct Smooth {
    pub grid: maskctl::geometry::VolumeGeometry,
    pub values: Vec<f32>,
}

impl Smooth {
    pub fn at(&self, p: DVec3) -> Option<f64> {
        let dims = self.grid.dimensions.map(|d| d as usize);
        let v = self.grid.world_to_voxel_vec(p);
        nearest(v, dims)?;
        Some(f64::from(interpolate(v, dims, cubic, |i| self.values[i])))
    }
}

/// Matches grey values around a surface. Returns the transform and the correlation there.
pub fn match_images(
    source: &Smooth,
    target: &Smooth,
    surface: &Surface,
    start: Rigid,
) -> (Rigid, f64) {
    let samples: Vec<(DVec3, f64)> = surface
        .points
        .par_iter()
        .zip(&surface.normals)
        .flat_map_iter(|(&p, &n)| [-1.8, -0.9, 0.0, 0.9, 1.8].map(|d| p + n * d))
        .filter_map(|p| Some((p, source.at(p)?)))
        .collect();
    let mut transform = start;
    let mut best = (start, 0.0);
    for _ in 0..25 {
        let found: Vec<(DVec3, f64, f64)> = samples
            .par_iter()
            .filter_map(|&(p, value)| {
                let q = transform.apply(p);
                Some((q, value, target.at(q)?))
            })
            .collect();
        let count = found.len() as f64;
        if count < 1000.0 {
            return (start, 0.0);
        }
        let mean = |f: &dyn Fn(&(DVec3, f64, f64)) -> f64| found.iter().map(f).sum::<f64>() / count;
        let (ma, mb) = (mean(&|s| s.1), mean(&|s| s.2));
        let cov = mean(&|s| (s.1 - ma) * (s.2 - mb));
        let (va, vb) = (mean(&|s| (s.1 - ma).powi(2)), mean(&|s| (s.2 - mb).powi(2)));
        let now = cov / (va * vb).sqrt().max(1e-9);
        if now < best.1 + 1e-7 {
            break;
        }
        best = (transform, now);
        // The scans may use different tube voltages, so the values only match up to a line.
        let gain = cov / vb.max(1e-9);
        let spread = (va * (1.0 - now * now)).max(1.0).sqrt();
        let center = found.iter().map(|s| s.0).sum::<DVec3>() / count;
        let normal = found
            .par_iter()
            .fold(
                || Normal::ZERO,
                |mut normal, &(q, a, b)| {
                    const H: f64 = 0.3;
                    let slope = [DVec3::X, DVec3::Y, DVec3::Z].map(|axis| {
                        let up = target.at(q + axis * H).unwrap_or(b);
                        let down = target.at(q - axis * H).unwrap_or(b);
                        gain * (up - down) / (2.0 * H)
                    });
                    let slope = DVec3::from_array(slope);
                    let residual = (a - ma) - gain * (b - mb);
                    let r = residual / (2.5 * spread);
                    let weight = 1.0 / (1.0 + r * r).powi(2);
                    let turn = (q - center).cross(slope);
                    let row = [turn.x, turn.y, turn.z, slope.x, slope.y, slope.z];
                    normal.add(row, residual, weight);
                    normal
                },
            )
            .reduce(|| Normal::ZERO, Normal::merge);
        let Some((w, d)) = normal.step() else { break };
        transform = transform.then(w, d, center);
    }
    best
}

/// Occupied cells of a coarse lattice along the patient axes.
pub struct Lattice {
    pub mm: f64,
    low: DVec3,
    dims: [usize; 3],
    cells: Vec<f32>,
}

impl Lattice {
    pub fn new(points: &[DVec3], mm: f64) -> Self {
        let low = points.iter().fold(DVec3::INFINITY, |a, &b| a.min(b));
        let high = points.iter().fold(DVec3::NEG_INFINITY, |a, &b| a.max(b));
        let dims = ((high - low) / mm).to_array().map(|v| v as usize + 1);
        let mut cells = vec![0.0; dims.iter().product()];
        for &p in points {
            let c = ((p - low) / mm).to_array().map(|v| v as usize);
            cells[c[0] + dims[0] * (c[1] + dims[1] * c[2])] = 1.0;
        }
        Self {
            mm,
            low,
            dims,
            cells,
        }
    }
}

/// The shift that lays one lattice onto another best, over all shifts.
pub fn best_shift(from: &Lattice, to: &Lattice) -> DVec3 {
    let dims: [usize; 3] = std::array::from_fn(|a| fast_size(from.dims[a] + to.dims[a]));
    let mut a = spectrum(from, dims);
    let b = spectrum(to, dims);
    a.par_iter_mut().zip(b).for_each(|(a, b)| *a = a.conj() * b);
    transform(&mut a, dims, FftDirection::Inverse);
    let best = (0..a.len())
        .into_par_iter()
        .max_by(|&i, &j| a[i].re.total_cmp(&a[j].re))
        .unwrap_or(0);
    let index = [
        best % dims[0],
        best / dims[0] % dims[1],
        best / (dims[0] * dims[1]),
    ];
    let shift = std::array::from_fn(|axis| {
        // Large positions are negative shifts, because the transform wraps around.
        let i = index[axis];
        if i >= to.dims[axis] {
            i as f64 - dims[axis] as f64
        } else {
            i as f64
        }
    });
    to.low - from.low + DVec3::from_array(shift) * from.mm
}

/// The next size that the transform handles quickly.
fn fast_size(least: usize) -> usize {
    (least..)
        .find(|&n| {
            let mut rest = n;
            for factor in [2, 3, 5] {
                while rest % factor == 0 {
                    rest /= factor;
                }
            }
            rest == 1
        })
        .unwrap_or(least)
}

fn spectrum(lattice: &Lattice, dims: [usize; 3]) -> Vec<Complex32> {
    let mut data = vec![Complex32::default(); dims.iter().product()];
    let [nx, ny, _] = lattice.dims;
    for (row, cells) in lattice.cells.chunks_exact(nx).enumerate() {
        let start = dims[0] * (row % ny + dims[1] * (row / ny));
        for (out, &cell) in data[start..].iter_mut().zip(cells) {
            out.re = cell;
        }
    }
    transform(&mut data, dims, FftDirection::Forward);
    data
}

/// Fourier transform along all three axes. After each axis the data is turned, so that the next
/// axis lies in one piece; after three turns the order is back to the start.
fn transform(data: &mut Vec<Complex32>, dims: [usize; 3], direction: FftDirection) {
    let mut dims = dims;
    for _ in 0..3 {
        let [n, m, _] = dims;
        let plan = FftPlanner::new().plan_fft(n, direction);
        data.par_chunks_exact_mut(n)
            .for_each(|row| plan.process(row));
        let depth = dims[2];
        let mut turned = vec![Complex32::default(); data.len()];
        turned
            .par_chunks_exact_mut(m * depth)
            .enumerate()
            .for_each(|(x, plane)| {
                for (i, out) in plane.iter_mut().enumerate() {
                    *out = data[x + n * i];
                }
            });
        *data = turned;
        dims = [m, depth, n];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ellipsoid(center: DVec3, turn: DMat3) -> Surface {
        let radii = DVec3::new(30.0, 40.0, 22.0);
        let mut surface = Surface::default();
        for i in 0..4000 {
            let z = 1.0 - 2.0 * (f64::from(i) + 0.5) / 4000.0;
            let angle = f64::from(i) * 2.399_963;
            let r = (1.0 - z * z).sqrt();
            let unit = DVec3::new(r * angle.cos(), r * angle.sin(), z);
            surface.points.push(turn * (unit * radii) + center);
            surface.normals.push((turn * (unit / radii)).normalize());
        }
        surface
    }

    #[test]
    fn shift_search_finds_large_offsets() {
        let points = ellipsoid(DVec3::ZERO, DMat3::IDENTITY).points;
        let shift = DVec3::new(-84.0, 33.0, 610.0);
        let moved: Vec<DVec3> = points.iter().map(|&p| p + shift).collect();
        let found = best_shift(&Lattice::new(&points, 3.0), &Lattice::new(&moved, 3.0));
        assert!((found - shift).length() < 4.0, "{found}");
    }

    #[test]
    fn surfaces_are_matched_exactly() {
        let source = ellipsoid(DVec3::ZERO, DMat3::IDENTITY);
        let truth = Rigid {
            rotation: DMat3::from_axis_angle(DVec3::new(1.0, 2.0, -1.0).normalize(), 0.14),
            translation: DVec3::new(3.0, -2.0, 1.5),
        };
        let target = Surface {
            points: source.points.iter().map(|&p| truth.apply(p)).collect(),
            normals: source.normals.iter().map(|&n| truth.rotation * n).collect(),
        };
        let everywhere = |_: DVec3| true;
        let target = Target {
            surface: &target,
            covers: &everywhere,
        };
        let start = Rigid::IDENTITY;
        let rough = match_surfaces(&source, &target, start, 12.0, 0.6, 60);
        let found = match_surfaces(&source, &target, rough, 4.0, 0.95, 60);
        let quality = judge(&source, &everywhere, &target, found, 4.0);
        assert!(
            quality.overlap > 0.99 && quality.rms_mm < 0.05,
            "{quality:?}"
        );
        assert!((found.translation - truth.translation).length() < 0.1);
        let back = found
            .inverse()
            .apply(found.apply(DVec3::new(5.0, 6.0, 7.0)));
        assert!((back - DVec3::new(5.0, 6.0, 7.0)).length() < 1e-9);
    }
}
