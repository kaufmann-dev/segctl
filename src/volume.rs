//! Scans as 16-bit HU on their own grid, and sampling at any position.

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use flate2::{Compression, write::GzEncoder};
use glam::DVec3;
use maskctl::{codecs::load_intensities, geometry::VolumeGeometry};
use rayon::prelude::*;

use crate::{Error, Result};

/// Stands for "not measured", such as the corners around a round field of view.
pub const MISSING: i16 = i16::MIN;
/// What a missing neighbour counts as while interpolating.
const AIR: f32 = -1000.0;

pub struct Volume {
    pub geometry: VolumeGeometry,
    /// HU, x fastest.
    pub values: Vec<i16>,
}

impl Volume {
    /// Reads NIfTI, NRRD or MetaImage files that already hold HU.
    pub fn read(path: &Path) -> Result<Self> {
        let (geometry, values) = load_intensities(path)?;
        let values = values
            .into_par_iter()
            .map(|v| {
                if v.is_finite() {
                    v.round().clamp(-32000.0, 32000.0) as i16
                } else {
                    MISSING
                }
            })
            .collect();
        Ok(Self { geometry, values })
    }

    pub fn dims(&self) -> [usize; 3] {
        self.geometry.dimensions.map(|d| d as usize)
    }

    /// HU at a voxel position by cubic interpolation. `None` where nothing was measured.
    pub fn sample(&self, p: DVec3) -> Option<f32> {
        let dims = self.dims();
        let nearest = nearest(p, dims)?;
        if self.values[nearest[0] + dims[0] * (nearest[1] + dims[1] * nearest[2])] == MISSING {
            return None;
        }
        Some(interpolate(p, dims, cubic, |i| match self.values[i] {
            MISSING => AIR,
            v => f32::from(v),
        }))
    }

    /// Distance in mm from a voxel position to the nearest face of the scanned block. Negative
    /// outside.
    pub fn border_distance(&self, p: DVec3) -> f64 {
        let dims = self.dims();
        (0..3)
            .map(|a| (p[a] + 0.5).min(dims[a] as f64 - 0.5 - p[a]) * self.geometry.spacing[a])
            .fold(f64::INFINITY, f64::min)
    }
}

/// The voxel that contains a voxel position.
pub fn nearest(p: DVec3, dims: [usize; 3]) -> Option<[usize; 3]> {
    let mut out = [0; 3];
    for a in 0..3 {
        let r = (p[a] + 1e-6).round();
        if r < 0.0 || r >= dims[a] as f64 {
            return None;
        }
        out[a] = r as usize;
    }
    Some(out)
}

/// Weights of the four neighbours at -1, 0, 1 and 2 for a position between 0 and 1.
pub fn cubic(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Weighted sum of the 4x4x4 neighbours. Positions beyond the border repeat the outer voxels.
#[inline]
pub fn interpolate(
    p: DVec3,
    dims: [usize; 3],
    kernel: impl Fn(f32) -> [f32; 4],
    value: impl Fn(usize) -> f32,
) -> f32 {
    let mut weights = [[0.0f32; 4]; 3];
    let mut index = [[0usize; 4]; 3];
    let mut stride = 1;
    for a in 0..3 {
        let base = p[a].floor();
        weights[a] = kernel((p[a] - base) as f32);
        for (n, slot) in index[a].iter_mut().enumerate() {
            let i = (base as i64 + n as i64 - 1).clamp(0, dims[a] as i64 - 1);
            *slot = i as usize * stride;
        }
        stride *= dims[a];
    }
    let mut sum = 0.0;
    for (wz, z) in weights[2].iter().zip(index[2]) {
        for (wy, y) in weights[1].iter().zip(index[1]) {
            let mut row = 0.0;
            for (wx, x) in weights[0].iter().zip(index[0]) {
                row += wx * value(x + y + z);
            }
            sum += wz * wy * row;
        }
    }
    sum
}

/// Writes whole numbers as a NIfTI file, compressed when the name ends in `.gz`.
pub fn write_nifti(path: &Path, geometry: &VolumeGeometry, values: &[i16]) -> Result<()> {
    let name = path.to_string_lossy().to_ascii_lowercase();
    if !name.ends_with(".nii") && !name.ends_with(".nii.gz") {
        return Err(Error::usage("the output must end in .nii or .nii.gz"));
    }
    let mut header = [0u8; 352];
    let mut put = |at: usize, bytes: &[u8]| header[at..at + bytes.len()].copy_from_slice(bytes);
    put(0, &348i32.to_le_bytes());
    let [x, y, z] = geometry.dimensions.map(|d| d as i16);
    for (i, d) in [3, x, y, z, 1, 1, 1, 1].iter().enumerate() {
        put(40 + 2 * i, &d.to_le_bytes());
    }
    put(70, &4i16.to_le_bytes()); // signed 16 bit
    put(72, &16i16.to_le_bytes());
    put(76, &1f32.to_le_bytes());
    for (a, s) in geometry.spacing.iter().enumerate() {
        put(80 + 4 * a, &(*s as f32).to_le_bytes());
    }
    put(108, &352f32.to_le_bytes());
    put(112, &1f32.to_le_bytes());
    put(123, &[2]); // mm
    put(254, &1i16.to_le_bytes()); // the affine below is the position in the scanner
    for (r, row) in geometry.index_to_world.iter().take(3).enumerate() {
        for (c, v) in row.iter().enumerate() {
            put(280 + 16 * r + 4 * c, &(*v as f32).to_le_bytes());
        }
    }
    put(344, b"n+1\0");
    let file = BufWriter::new(File::create(path)?);
    if name.ends_with(".gz") {
        let mut out = GzEncoder::new(file, Compression::fast());
        write_values(&mut out, &header, values)?;
        out.finish()?.flush()?;
    } else {
        let mut out = file;
        write_values(&mut out, &header, values)?;
        out.flush()?;
    }
    Ok(())
}

fn write_values(out: &mut impl Write, header: &[u8], values: &[i16]) -> Result<()> {
    out.write_all(header)?;
    for part in values.chunks(1 << 16) {
        let bytes: Vec<u8> = part.iter().flat_map(|v| v.to_le_bytes()).collect();
        out.write_all(&bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp() -> Volume {
        let dims = [6u32, 5, 7];
        let values = (0..dims.iter().product::<u32>())
            .map(|i| (i % 6 * 10 + i / 6 % 5 * 100 + i / 30 * 7) as i16)
            .collect();
        Volume {
            geometry: VolumeGeometry::from_origin_spacing(dims, [0.0; 3], [0.5, 1.0, 2.0]).unwrap(),
            values,
        }
    }

    #[test]
    fn interpolation_reproduces_a_linear_ramp() {
        let volume = ramp();
        let value = volume.sample(DVec3::new(2.25, 1.5, 3.75)).unwrap();
        assert!((value - (22.5 + 150.0 + 26.25)).abs() < 1e-3);
        assert_eq!(volume.sample(DVec3::new(3.0, 2.0, 1.0)), Some(237.0));
        assert_eq!(volume.sample(DVec3::new(-0.6, 2.0, 1.0)), None);
    }

    #[test]
    fn missing_voxels_have_no_value() {
        let mut volume = ramp();
        volume.values[0] = MISSING;
        assert_eq!(volume.sample(DVec3::new(0.2, 0.0, 0.0)), None);
        assert!(volume.sample(DVec3::new(3.0, 0.0, 0.0)).is_some());
    }

    #[test]
    fn border_distance_is_in_mm() {
        let volume = ramp();
        assert!((volume.border_distance(DVec3::new(2.5, 2.0, 3.0)) - 1.5).abs() < 1e-9);
        assert!(volume.border_distance(DVec3::new(-1.0, 2.0, 3.0)) < 0.0);
    }

    #[test]
    fn nifti_round_trip_keeps_values_and_grid() {
        let volume = ramp();
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.nii", "a.nii.gz"] {
            let path = dir.path().join(name);
            write_nifti(&path, &volume.geometry, &volume.values).unwrap();
            let back = Volume::read(&path).unwrap();
            assert_eq!(back.values, volume.values);
            assert_eq!(back.geometry.index_to_world, volume.geometry.index_to_world);
        }
    }
}
