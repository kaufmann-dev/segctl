//! Finds thin bright walls that a scan shows only faintly.
//!
//! A wall of 0.4 mm looks like a weak, noisy ridge. Averaging along the wall keeps the ridge and
//! removes the noise. The rest is compared with what soft tissue in the same region gives.

use rayon::prelude::*;

/// All directions between neighbouring voxels, as normals of a possible wall.
const NORMALS: [[i32; 3]; 13] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 0],
    [1, -1, 0],
    [1, 0, 1],
    [1, 0, -1],
    [0, 1, 1],
    [0, 1, -1],
    [1, 1, 1],
    [1, 1, -1],
    [1, -1, 1],
    [-1, 1, 1],
];
/// Radius of the disc along the wall.
const DISC_MM: f64 = 0.9;
/// The wall must be darker on both sides within this distance.
const SIDE_MM: f64 = 1.7;
/// Used when a region has too little soft tissue to measure the noise.
const DEFAULT_NOISE: [f32; 2] = [60.0, 60.0];

/// Signal per voxel from 0 (nothing) to 1 (clear wall). `quiet` marks voxels far from any bone,
/// where every ridge is noise.
pub fn signal(image: &[f32], quiet: &[bool], dims: [usize; 3], spacing: [f64; 3]) -> Vec<f32> {
    let contrast = contrast(image, dims, spacing);
    let mut noise: Vec<f32> = contrast
        .iter()
        .zip(quiet)
        .zip(image)
        .filter(|((c, quiet), hu)| **quiet && c.is_finite() && (-150.0..200.0).contains(*hu))
        .map(|((c, _), _)| *c)
        .collect();
    let [limit, step] = if noise.len() < 2000 {
        DEFAULT_NOISE
    } else {
        noise.sort_by(f32::total_cmp);
        let at = |share: f64| noise[(noise.len() as f64 * share) as usize];
        let (middle, high) = (at(0.5), at(0.95));
        [high.max(20.0), (high - middle).max(20.0)]
    };
    contrast
        .into_par_iter()
        .map(|c| ((c - limit) / (2.0 * step)).clamp(0.0, 1.0))
        .collect()
}

/// How much brighter the best plane through each voxel is than both of its sides, in HU.
fn contrast(image: &[f32], dims: [usize; 3], spacing: [f64; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let mut best = vec![0f32; image.len()];
    let at = |x: i32, y: i32, z: i32| {
        let clamp = |v: i32, n: usize| v.clamp(0, n as i32 - 1) as usize;
        image[clamp(x, nx) + nx * (clamp(y, ny) + ny * clamp(z, nz))]
    };
    for normal in NORMALS {
        let step: [f64; 3] = std::array::from_fn(|a| f64::from(normal[a]) * spacing[a]);
        let length = step.iter().map(|v| v * v).sum::<f64>().sqrt();
        // Voxels of a disc that contains the wall.
        let reach = spacing.map(|s| (DISC_MM / s).ceil() as i32);
        let mut disc = Vec::new();
        for z in -reach[2]..=reach[2] {
            for y in -reach[1]..=reach[1] {
                for x in -reach[0]..=reach[0] {
                    let p = [x, y, z];
                    let mm: [f64; 3] = std::array::from_fn(|a| f64::from(p[a]) * spacing[a]);
                    let across = (0..3).map(|a| mm[a] * step[a]).sum::<f64>() / length;
                    let size = mm.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if size <= DISC_MM && across.abs() < 0.3 * spacing[0].min(0.5) {
                        disc.push(p);
                    }
                }
            }
        }
        let share = 1.0 / disc.len() as f32;
        let mut mean = vec![0f32; image.len()];
        mean.par_chunks_mut(nx * ny)
            .enumerate()
            .for_each(|(z, plane)| {
                for (i, value) in plane.iter_mut().enumerate() {
                    let (x, y) = ((i % nx) as i32, (i / nx) as i32);
                    let sum: f32 = disc
                        .iter()
                        .map(|d| at(x + d[0], y + d[1], z as i32 + d[2]))
                        .sum();
                    *value = sum * share;
                }
            });
        let sides = 1..=((SIDE_MM / length).round() as i32).max(1);
        let mean = &mean;
        best.par_chunks_mut(nx * ny)
            .enumerate()
            .for_each(|(z, plane)| {
                for (i, best) in plane.iter_mut().enumerate() {
                    let (x, y, z) = ((i % nx) as i32, (i / nx) as i32, z as i32);
                    let look = |k: i32| {
                        let p = [x + k * normal[0], y + k * normal[1], z + k * normal[2]];
                        let inside = (0..3).all(|a| p[a] >= 0 && p[a] < dims[a] as i32);
                        let index = || p[0] as usize + nx * (p[1] as usize + ny * p[2] as usize);
                        if inside { mean[index()] } else { f32::NAN }
                    };
                    let low = |sign: i32| {
                        sides
                            .clone()
                            .map(|k| look(k * sign))
                            .fold(f32::INFINITY, f32::min)
                    };
                    let ridge = look(0) - low(1).max(low(-1));
                    if ridge > *best {
                        *best = ridge;
                    }
                }
            });
    }
    best
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Repeatable noise with a bell-shaped distribution and a spread of about 1.
    pub fn noise(seed: u32) -> impl FnMut() -> f32 {
        let mut state = u64::from(seed) | 1 << 40;
        move || {
            let mut sum = 0.0;
            for _ in 0..12 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                sum += (state >> 40) as f32 / (1u32 << 24) as f32;
            }
            sum - 6.0
        }
    }

    #[test]
    fn a_faint_wall_between_air_and_tissue_is_found() {
        let dims = [40, 40, 40];
        let mut noise = noise(7);
        let mut quiet = vec![false; 64000];
        let image: Vec<f32> = (0..64000)
            .map(|i| {
                let z = i / 1600;
                quiet[i] = z > 27;
                // Air below, soft tissue above, and a wall blurred by the scanner.
                let ground = if z < 20 { -1000.0 } else { 40.0 };
                let wall = 450.0 * (-(z as f32 - 20.0).powi(2) / 2.0).exp();
                ground + wall + 60.0 * noise()
            })
            .collect();
        let signal = signal(&image, &quiet, dims, [0.4; 3]);
        let share = |z: usize| {
            let plane = &signal[1600 * z..1600 * (z + 1)];
            plane.iter().filter(|s| **s > 0.5).count() as f64 / 1600.0
        };
        assert!(share(20) > 0.9, "wall {}", share(20));
        assert!(share(33) < 0.05, "noise {}", share(33));
        // The edge itself, without a wall, is no ridge.
        assert!(share(16) < 0.05, "edge {}", share(16));
    }
}
