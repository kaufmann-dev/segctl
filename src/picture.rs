//! PNG pictures for checking results by eye.

use std::{fs::File, io::BufWriter, path::Path};

use glam::DVec3;

use crate::{
    Error, Result,
    align::{Warp, fit::Smooth},
};

/// Grey values that are shown as black and white.
const WINDOW: [f64; 2] = [-300.0, 1300.0];

pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[u8; 3]>,
}

impl Canvas {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![[0; 3]; width * height],
        }
    }

    pub fn set(&mut self, x: usize, y: usize, color: [u8; 3]) {
        if x < self.width && y < self.height {
            self.pixels[y * self.width + x] = color;
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let file = BufWriter::new(File::create(path)?);
        let mut encoder = png::Encoder::new(file, self.width as u32, self.height as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let failed = |e: png::EncodingError| Error::Internal(format!("cannot write picture: {e}"));
        let mut writer = encoder.write_header().map_err(failed)?;
        writer
            .write_image_data(self.pixels.as_flattened())
            .map_err(failed)
    }
}

pub fn grey(value: f64) -> u8 {
    ((value - WINDOW[0]) / (WINDOW[1] - WINDOW[0]) * 255.0).clamp(0.0, 255.0) as u8
}

/// Three middle slices with one scan in red and the other in cyan, so that only differences have
/// a colour. Seen from below, from the front and from the left, as usual for scans.
pub fn overlay(path: &Path, fixed: &Smooth, moving: &Smooth, warp: &Warp) -> Result<()> {
    const MM: f64 = 0.5;
    let (low, high) = fixed.grid.world_bounds();
    let (low, high) = (DVec3::from_array(low), DVec3::from_array(high));
    let size = ((high - low) / MM).to_array().map(|v| v as usize);
    let [x, y, z] = size;
    let mut canvas = Canvas::new(x + x + y, y.max(z));
    let middle = (low + high) / 2.0;
    let mut panel =
        |left: usize, width: usize, height: usize, place: &dyn Fn(f64, f64) -> DVec3| {
            for v in 0..height {
                for u in 0..width {
                    let p = place(u as f64 * MM, v as f64 * MM);
                    let a = fixed.at(p).map_or(0, grey);
                    let b = moving.at(warp.apply(p)).map_or(0, grey);
                    canvas.set(left + u, v, [a, b, b]);
                }
            }
        };
    panel(0, x, y, &|u, v| {
        DVec3::new(high.x - u, high.y - v, middle.z)
    });
    panel(x, x, z, &|u, v| {
        DVec3::new(high.x - u, middle.y, high.z - v)
    });
    panel(x + x, y, z, &|u, v| {
        DVec3::new(middle.x, high.y - u, high.z - v)
    });
    canvas.save(path)
}
