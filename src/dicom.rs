//! Reading CT series from DICOM files, folders and ZIP archives.
//!
//! Only what is needed to place and scale the voxels is read. Patient fields are never touched.

use std::{
    borrow::Cow,
    fs::File,
    io::{BufReader, Cursor, Read},
    path::{Path, PathBuf},
    sync::Arc,
};

use dicom_core::{PrimitiveValue, Tag, value::Value};
use dicom_dictionary_std::tags;
use dicom_encoding::adapters::PixelDataObject;
use dicom_object::{DefaultDicomObject, InMemDicomObject, OpenFileOptions};
use dicom_pixeldata::PixelDecoder;
use glam::DVec3;
use jpeg2000_decoder::{DecodeOptions, TypedSamples, decode_codestream};
use maskctl::geometry::VolumeGeometry;
use rayon::prelude::*;
use serde::Serialize;
use zip::ZipArchive;

use crate::{
    Error, Result,
    volume::{MISSING, Volume},
};

/// Fewest slices that make a volume.
const MIN_SLICES: usize = 8;
/// Relative gap deviation that still counts as even spacing.
const EVEN_TOLERANCE: f64 = 0.01;
/// Largest gap, as a multiple of the median, that is bridged by interpolation.
const MAX_GAP: f64 = 3.0;

/// Where a DICOM object lives.
#[derive(Clone, Debug)]
enum Source {
    File(Arc<Path>),
    Entry(usize),
}

type Archive = ZipArchive<BufReader<File>>;

fn open_archive(path: &Path) -> Result<Archive> {
    ZipArchive::new(BufReader::new(File::open(path)?))
        .map_err(|e| Error::invalid_format(format!("cannot read the ZIP archive: {e}")))
}

/// Opens DICOM objects of one input. Every thread has its own, because an archive has one cursor.
struct Reader {
    archive: Option<Archive>,
}

impl Reader {
    fn new(archive: Option<&Path>) -> Self {
        Self {
            archive: archive.and_then(|path| open_archive(path).ok()),
        }
    }

    /// `None` when this is not a DICOM file. Without `pixels`, reading stops before the image.
    fn read(&mut self, source: &Source, pixels: bool) -> Option<DefaultDicomObject> {
        let mut input: Box<dyn Read + '_> = match source {
            Source::File(path) => Box::new(BufReader::new(File::open(path).ok()?)),
            Source::Entry(index) => Box::new(self.archive.as_mut()?.by_index(*index).ok()?),
        };
        let mut start = [0; 132];
        input.read_exact(&mut start).ok()?;
        if &start[128..] != b"DICM" {
            return None;
        }
        let input = Cursor::new(start).chain(input);
        // Damaged files must not end the program, so a panic in a decoder counts as unreadable.
        guarded(|| {
            let mut options = OpenFileOptions::new();
            if !pixels {
                options = options.read_until(tags::PIXEL_DATA);
            }
            options.from_reader(input).ok()
        })
    }
}

fn guarded<T>(work: impl FnOnce() -> Option<T>) -> Option<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or(None)
}

/// Pixel layout of a file.
#[derive(Clone, Debug, PartialEq)]
struct Format {
    columns: usize,
    rows: usize,
    bits_allocated: u32,
    bits_stored: u32,
    high_bit: u32,
    signed: bool,
}

impl Format {
    fn read(object: &InMemDicomObject) -> Option<Self> {
        let number = |tag| int(object, tag).and_then(|value| u32::try_from(value).ok());
        let bits_allocated = number(tags::BITS_ALLOCATED)?;
        let bits_stored = number(tags::BITS_STORED)
            .filter(|&bits| bits > 0 && bits <= bits_allocated)
            .unwrap_or(bits_allocated);
        let format = Self {
            columns: number(tags::COLUMNS)? as usize,
            rows: number(tags::ROWS)? as usize,
            bits_allocated,
            bits_stored,
            high_bit: number(tags::HIGH_BIT)
                .filter(|&bit| bit + 1 >= bits_stored && bit < bits_allocated)
                .unwrap_or(bits_stored - 1),
            signed: number(tags::PIXEL_REPRESENTATION) == Some(1),
        };
        let gray = number(tags::SAMPLES_PER_PIXEL).unwrap_or(1) == 1;
        let usable = format.columns > 1
            && format.rows > 1
            && gray
            && matches!(format.bits_allocated, 8 | 16 | 32);
        usable.then_some(format)
    }

    fn pixels(&self) -> usize {
        self.columns * self.rows
    }

    /// Keeps the stored bits of a raw value and applies its sign.
    fn interpret(&self, raw: i64) -> i64 {
        let value = (raw >> (self.high_bit + 1 - self.bits_stored)) & ((1 << self.bits_stored) - 1);
        if self.signed && value >> (self.bits_stored - 1) & 1 == 1 {
            value - (1 << self.bits_stored)
        } else {
            value
        }
    }
}

/// Position and orientation of one image, in DICOM patient coordinates (+x left, +y back, +z up).
#[derive(Clone, Copy, Debug)]
struct Pose {
    position: DVec3,
    row: DVec3,
    col: DVec3,
}

impl Pose {
    fn new(position: &[f64], orientation: &[f64]) -> Option<Self> {
        if position.len() != 3 || orientation.len() != 6 {
            return None;
        }
        let row = DVec3::from_slice(&orientation[..3]).try_normalize()?;
        let col = DVec3::from_slice(&orientation[3..]).try_normalize()?;
        let position = DVec3::from_slice(position);
        (row.dot(col).abs() < 0.01 && position.is_finite()).then_some(Self { position, row, col })
    }

    /// Distance along the slice normal, the only reliable slice order.
    fn depth(&self) -> f64 {
        self.position.dot(self.row.cross(self.col))
    }

    fn same_orientation(&self, other: &Self) -> bool {
        (self.row - other.row).length() < 2e-3 && (self.col - other.col).length() < 2e-3
    }
}

#[derive(Clone, Debug)]
struct Frame {
    source: Source,
    index: u32,
    pose: Pose,
    /// Distance between rows and between columns.
    spacing: [f64; 2],
    rescale: [f64; 2],
}

/// How a series was recorded. Deliberately has no names, dates or numbers of the patient.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Recording {
    pub modality: String,
    pub kernel: String,
    pub kvp: Option<f64>,
    pub thickness_mm: Option<f64>,
}

struct Header {
    series: String,
    format: Format,
    padding: Option<i64>,
    recording: Recording,
    frames: Vec<Frame>,
}

/// One block of slices that forms a volume.
pub struct Series {
    archive: Option<PathBuf>,
    format: Format,
    padding: Option<i64>,
    pub recording: Recording,
    frames: Vec<Frame>,
}

impl Series {
    pub fn summary(&self) -> serde_json::Value {
        let depth = |i: usize| self.frames[i].pose.depth();
        let last = self.frames.len() - 1;
        serde_json::json!({
            "modality": self.recording.modality,
            "kernel": self.recording.kernel,
            "kvp": self.recording.kvp,
            "slice_thickness_mm": self.recording.thickness_mm,
            "slice_distance_mm": round3((depth(last) - depth(0)) / last as f64),
            "pixel_mm": round3(self.frames[0].spacing[0]),
            "columns": self.format.columns,
            "rows": self.format.rows,
            "slices": self.frames.len(),
        })
    }
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// Whether `path` should be read as DICOM: a folder, a ZIP archive or a DICOM file.
pub fn is_dicom_input(path: &Path) -> bool {
    if path.is_dir() || is_zip(path) {
        return true;
    }
    let mut start = [0; 132];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut start))
        .is_ok()
        && &start[128..] == b"DICM"
}

fn is_zip(path: &Path) -> bool {
    let mut start = [0; 4];
    path.is_file()
        && File::open(path)
            .and_then(|mut file| file.read_exact(&mut start))
            .is_ok()
        && start == *b"PK\x03\x04"
}

/// Finds every series that forms a volume, the one with the most slices first.
pub fn find_series(path: &Path) -> Result<Vec<Series>> {
    let archive = is_zip(path).then(|| path.to_path_buf());
    let sources: Vec<Source> = if let Some(archive) = &archive {
        (0..open_archive(archive)?.len())
            .map(Source::Entry)
            .collect()
    } else {
        let mut files = Vec::new();
        collect_files(path, &mut files);
        files.sort();
        files.into_iter().map(|p| Source::File(p.into())).collect()
    };
    let headers: Vec<Header> = sources
        .par_iter()
        .map_init(
            || Reader::new(archive.as_deref()),
            |reader, source| {
                let object = reader.read(source, false)?;
                guarded(|| read_header(source, &object))
            },
        )
        .flatten()
        .collect();
    if headers.is_empty() {
        return Err(Error::invalid_format("no DICOM images found"));
    }
    let mut series = group(headers, archive.as_deref());
    series.sort_by_key(|s| std::cmp::Reverse(s.frames.len()));
    if series.is_empty() {
        return Err(Error::invalid_format(
            "no DICOM series with enough parallel slices to form a volume",
        ));
    }
    Ok(series)
}

fn collect_files(path: &Path, files: &mut Vec<PathBuf>) {
    if !path.is_dir() {
        files.push(path.to_path_buf());
        return;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        // Linked folders are skipped, because they can form endless loops.
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => collect_files(&entry.path(), files),
            Ok(_) if entry.path().is_file() => files.push(entry.path()),
            _ => {}
        }
    }
}

fn read_header(source: &Source, object: &InMemDicomObject) -> Option<Header> {
    let format = Format::read(object)?;
    let count = int(object, tags::NUMBER_OF_FRAMES).unwrap_or(1).max(1) as u32;
    let shared = item(object, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE, 0);
    let frames: Vec<Frame> = (0..count)
        .filter_map(|index| {
            let own = item(
                object,
                tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE,
                index as usize,
            );
            // Enhanced files keep these values in nested groups, other files at the top level.
            let find = |group: Tag, tag: Tag| {
                [own, shared]
                    .into_iter()
                    .flatten()
                    .filter_map(|source| item(source, group, 0))
                    .find_map(|source| floats(source, tag))
                    .or_else(|| floats(object, tag))
            };
            let position = find(tags::PLANE_POSITION_SEQUENCE, tags::IMAGE_POSITION_PATIENT)?;
            let orientation = find(
                tags::PLANE_ORIENTATION_SEQUENCE,
                tags::IMAGE_ORIENTATION_PATIENT,
            )?;
            let spacing = find(tags::PIXEL_MEASURES_SEQUENCE, tags::PIXEL_SPACING)
                .and_then(|values| <[f64; 2]>::try_from(values).ok())
                .filter(|values| values.iter().all(|&value| value > 0.0))?;
            let rescale =
                |tag| find(tags::PIXEL_VALUE_TRANSFORMATION_SEQUENCE, tag).map(|values| values[0]);
            Some(Frame {
                source: source.clone(),
                index,
                pose: Pose::new(&position, &orientation)?,
                spacing,
                rescale: [
                    rescale(tags::RESCALE_SLOPE)
                        .filter(|&slope| slope != 0.0)
                        .unwrap_or(1.0),
                    rescale(tags::RESCALE_INTERCEPT).unwrap_or(0.0),
                ],
            })
        })
        .collect();
    let first = |tag| floats(object, tag).map(|values| values[0]);
    (!frames.is_empty()).then(|| Header {
        series: text(object, tags::SERIES_INSTANCE_UID),
        padding: int(object, tags::PIXEL_PADDING_VALUE).map(|value| format.interpret(value)),
        format,
        recording: Recording {
            modality: text(object, tags::MODALITY),
            kernel: text(object, tags::CONVOLUTION_KERNEL),
            kvp: first(tags::KVP),
            thickness_mm: first(tags::SLICE_THICKNESS),
        },
        frames,
    })
}

fn item(object: &InMemDicomObject, tag: Tag, index: usize) -> Option<&InMemDicomObject> {
    object.get(tag)?.items()?.get(index)
}

fn floats(object: &InMemDicomObject, tag: Tag) -> Option<Vec<f64>> {
    let values = object.get(tag)?.to_multi_float64().ok()?;
    (!values.is_empty() && values.iter().all(|value| value.is_finite())).then_some(values)
}

fn int(object: &InMemDicomObject, tag: Tag) -> Option<i64> {
    object.get(tag)?.to_int().ok()
}

fn text(object: &InMemDicomObject, tag: Tag) -> String {
    object
        .get(tag)
        .and_then(|element| element.to_str().ok())
        .map(|value| {
            value
                .split('\\')
                .next()
                .unwrap_or_default()
                .trim_matches([' ', '\0'])
                .to_owned()
        })
        .unwrap_or_default()
}

fn group(headers: Vec<Header>, archive: Option<&Path>) -> Vec<Series> {
    let mut blocks: Vec<(String, Series)> = Vec::new();
    for header in headers {
        for frame in header.frames {
            let fits = |(uid, block): &&mut (String, Series)| {
                let other = &block.frames[0];
                *uid == header.series
                    && block.format == header.format
                    && other
                        .spacing
                        .iter()
                        .zip(frame.spacing)
                        .all(|(a, b)| (a - b).abs() <= a * 1e-4)
                    && other.pose.same_orientation(&frame.pose)
            };
            match blocks.iter_mut().rev().find(fits) {
                Some((_, block)) => block.frames.push(frame),
                None => blocks.push((
                    header.series.clone(),
                    Series {
                        archive: archive.map(Path::to_path_buf),
                        format: header.format.clone(),
                        padding: header.padding,
                        recording: header.recording.clone(),
                        frames: vec![frame],
                    },
                )),
            }
        }
    }
    blocks
        .into_iter()
        .map(|(_, mut block)| {
            block
                .frames
                .sort_by(|a, b| a.pose.depth().total_cmp(&b.pose.depth()));
            // Repeated positions are further phases or echoes; the first one is used.
            block
                .frames
                .dedup_by(|b, a| b.pose.depth() - a.pose.depth() < 1e-3);
            block
        })
        .filter(|block| block.frames.len() >= MIN_SLICES)
        .collect()
}

/// Number of evenly spaced slices that the frames fill.
fn even_slices(frames: &[Frame]) -> Result<usize> {
    let (first, last) = (frames[0].pose, frames[frames.len() - 1].pose);
    let span = last.depth() - first.depth();
    let gaps: Vec<f64> = frames
        .windows(2)
        .map(|f| f[1].pose.depth() - f[0].pose.depth())
        .collect();
    let mut sorted = gaps.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    // A tilted gantry shifts every slice along one straight line. Anything else is not a block.
    let shift = last.position - first.position;
    let limit = frames[0].spacing[0].max(0.1);
    let aligned = frames.iter().all(|frame| {
        let expected = first.position + shift * ((frame.pose.depth() - first.depth()) / span);
        (frame.pose.position - expected).length() <= limit
    });
    if !aligned {
        return Err(Error::invalid_format("the slices do not form one block"));
    }
    if gaps
        .iter()
        .all(|gap| (gap - median).abs() <= (median * EVEN_TOLERANCE).max(0.01))
    {
        return Ok(frames.len());
    }
    if sorted[sorted.len() - 1] > median * MAX_GAP {
        return Err(Error::invalid_format(
            "slices are missing: the series has large gaps",
        ));
    }
    Ok(((span / median).round() as usize + 1).max(frames.len()))
}

/// Decodes a series to HU on its own grid.
pub fn load(series: &Series) -> Result<Volume> {
    let format = &series.format;
    let frames = &series.frames;
    let slices = even_slices(frames)?;
    let size = format.pixels();
    let mut values = vec![MISSING; size * frames.len()];
    // Neighbouring frames of one file are decoded together, so that it is opened only once.
    let mut order: Vec<(&Frame, &mut [i16])> =
        frames.iter().zip(values.chunks_exact_mut(size)).collect();
    order
        .par_iter_mut()
        .map_init(
            || Reader::new(series.archive.as_deref()),
            |reader, (frame, slice)| {
                let object = reader
                    .read(&frame.source, true)
                    .ok_or_else(|| Error::invalid_format("a DICOM image could not be read"))?;
                guarded(|| Some(decode(&object, format, frame.index)))
                    .unwrap_or_else(|| Err("damaged image data".into()))
                    .map_err(Error::invalid_format)?
                    .into_iter()
                    .zip(slice.iter_mut())
                    .for_each(|(raw, out)| {
                        let raw = format.interpret(raw);
                        if Some(raw) != series.padding {
                            let hu = raw as f64 * frame.rescale[0] + frame.rescale[1];
                            *out = hu.round().clamp(-32000.0, 32000.0) as i16;
                        }
                    });
                Ok(())
            },
        )
        .collect::<Result<()>>()?;
    drop(order);
    if slices != frames.len() {
        values = spread_evenly(&values, frames, size, slices);
    }
    let (first, last) = (&frames[0].pose, &frames[frames.len() - 1].pose);
    let step = (last.position - first.position) / (slices - 1) as f64;
    let [rows, columns] = frames[0].spacing;
    let geometry = lps_grid(
        [format.columns, format.rows, slices],
        [first.row * columns, first.col * rows, step],
        first.position,
    )?;
    Ok(Volume { geometry, values })
}

/// Grid from step vectors and origin in DICOM coordinates. The rest of the program uses RAS.
fn lps_grid(dims: [usize; 3], steps: [DVec3; 3], origin: DVec3) -> Result<VolumeGeometry> {
    let sign = [-1.0, -1.0, 1.0];
    let mut matrix = [[0.0; 4]; 4];
    for axis in 0..3 {
        for (column, step) in steps.iter().enumerate() {
            matrix[axis][column] = step[axis] * sign[axis];
        }
        matrix[axis][3] = origin[axis] * sign[axis];
    }
    matrix[3][3] = 1.0;
    VolumeGeometry::new(dims.map(|d| d as u32), matrix, "mm")
}

/// Interpolates unevenly spaced slices onto even ones.
fn spread_evenly(values: &[i16], frames: &[Frame], size: usize, slices: usize) -> Vec<i16> {
    let depths: Vec<f64> = frames.iter().map(|f| f.pose.depth()).collect();
    let (first, last) = (depths[0], depths[depths.len() - 1]);
    let mut out = vec![MISSING; size * slices];
    out.par_chunks_exact_mut(size)
        .enumerate()
        .for_each(|(k, slice)| {
            let depth = first + (last - first) * k as f64 / (slices - 1) as f64;
            let above = depths
                .partition_point(|&d| d < depth)
                .clamp(1, depths.len() - 1);
            let part = (depth - depths[above - 1]) / (depths[above] - depths[above - 1]);
            let part = part.clamp(0.0, 1.0);
            for (i, out) in slice.iter_mut().enumerate() {
                let (a, b) = (values[(above - 1) * size + i], values[above * size + i]);
                if a != MISSING && b != MISSING {
                    *out = (f64::from(a) * (1.0 - part) + f64::from(b) * part).round() as i16;
                }
            }
        });
    out
}

/// Raw samples of one frame, straight from the file.
fn decode(
    object: &DefaultDicomObject,
    format: &Format,
    index: u32,
) -> std::result::Result<Vec<i64>, String> {
    let incomplete = || "a DICOM image is incomplete".to_string();
    let count = format.pixels();
    let element = object.get(tags::PIXEL_DATA).ok_or_else(incomplete)?;
    let allocated = format.bits_allocated.div_ceil(8) as usize;
    let syntax = object.meta().transfer_syntax().trim_end_matches('\0');
    let packed = matches!(element.value(), Value::PixelSequence(_));
    let (bytes, width): (Cow<[u8]>, usize) = if !packed {
        let all: Cow<[u8]> = match element.value() {
            Value::Primitive(PrimitiveValue::U8(bytes)) => Cow::Borrowed(bytes),
            #[cfg(target_endian = "little")]
            Value::Primitive(PrimitiveValue::U16(words)) => {
                Cow::Borrowed(bytemuck::cast_slice(words))
            }
            value => value.to_bytes().map_err(|_| incomplete())?,
        };
        let start = count * allocated * index as usize;
        let part = all
            .get(start..start + count * allocated)
            .ok_or_else(incomplete)?;
        (Cow::Owned(part.to_vec()), allocated)
    } else {
        // JPEG-LS and JPEG 2000 go straight to their decoders, the rest through dicom-pixeldata.
        let data = || object.frame_pixel_data(index).ok_or_else(incomplete);
        match syntax {
            "1.2.840.10008.1.2.4.80" | "1.2.840.10008.1.2.4.81" => {
                let (info, pixels) =
                    codecsls::jpegls::decode(&data()?).map_err(|_| incomplete())?;
                (pixels.into(), info.bytes_per_sample())
            }
            "1.2.840.10008.1.2.4.90"
            | "1.2.840.10008.1.2.4.91"
            | "1.2.840.10008.1.2.4.201"
            | "1.2.840.10008.1.2.4.202"
            | "1.2.840.10008.1.2.4.203" => {
                return decode_jpeg2000(&data()?).ok_or_else(incomplete);
            }
            _ => {
                let decoded = object
                    .decode_pixel_data_frame(index)
                    .map_err(|_| format!("this DICOM compression is not supported ({syntax})"))?;
                let bytes = decoded.into_data();
                let width = if bytes.len() == count { 1 } else { allocated };
                (bytes.into(), width)
            }
        }
    };
    if bytes.len() < count * width {
        return Err(incomplete());
    }
    Ok(match width {
        1 => bytes.iter().map(|&b| b.into()).collect(),
        2 => bytes
            .as_chunks()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b).into())
            .collect(),
        _ => bytes
            .as_chunks()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b).into())
            .collect(),
    })
}

fn decode_jpeg2000(data: &[u8]) -> Option<Vec<i64>> {
    // Skip any JP2 wrapper and the padding after the end marker, which strict decoding rejects.
    let start = data
        .windows(4)
        .position(|bytes| bytes == [0xFF, 0x4F, 0xFF, 0x51])?;
    let end = data.windows(2).rposition(|bytes| bytes == [0xFF, 0xD9])?;
    let image = decode_codestream(data.get(start..end + 2)?, &DecodeOptions::default()).ok()?;
    Some(match image.components().first()?.samples() {
        TypedSamples::Signed(values) => values.iter().map(|&v| i64::from(v as i32)).collect(),
        TypedSamples::Unsigned(values) => values.iter().map(|&v| i64::from(v as i32)).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_bits_are_masked_and_signed() {
        let format = |bits_stored, signed| Format {
            columns: 2,
            rows: 2,
            bits_allocated: 16,
            bits_stored,
            high_bit: bits_stored - 1,
            signed,
        };
        assert_eq!(format(12, true).interpret(0xF800), -2048);
        assert_eq!(format(12, true).interpret(0x07FF), 2047);
        assert_eq!(format(12, false).interpret(0xF800), 2048);
        assert_eq!(format(16, true).interpret(65535), -1);
    }
}
