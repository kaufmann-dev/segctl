//! Command line: one JSON envelope per call and the same exit codes as `maskctl`.

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
};

use clap::{Args, Parser, Subcommand};
use maskctl::{error::EXIT_OK, geometry::VoxelBox};
use serde_json::{Map, Value, json};

use crate::{
    Error, Result, align, build, compare, dicom,
    engine::Engine,
    model::{self, Preset},
    refine,
    store::{DEFAULT_DIR, ScanMeta, Store, check_name},
    survey,
    volume::{Volume, write_nifti},
};

#[derive(Parser)]
#[command(
    name = "segctl",
    version,
    about = "Turns medical scans into a first labelmap"
)]
pub struct Cli {
    /// Folder with scans and model results
    #[arg(short = 'w', long, env = "SEGCTL_WORKSPACE", default_value = DEFAULT_DIR, global = true)]
    workspace: PathBuf,

    /// Print one JSON object
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Manage TotalSegmentator and its weights
    #[command(subcommand)]
    Engine(EngineCommand),
    /// Import and convert scans
    #[command(subcommand)]
    Scan(ScanCommand),
    /// Run segmentation models
    #[command(subcommand)]
    Model(ModelCommand),
    /// Align the other scans to the main one, with one transform per rigid body
    Align {
        /// The scan that sets the position of everything
        #[arg(long)]
        primary: String,
    },
    /// Merge everything into one labelmap and start a maskctl workspace with it
    Build {
        /// Voxel size in mm [default: that of the finest scan]
        #[arg(long)]
        spacing: Option<f64>,
        /// Take the grid of this labelmap instead
        #[arg(long, value_name = "FILE", conflicts_with = "spacing")]
        like: Option<PathBuf>,
        /// Folder of the new maskctl workspace
        #[arg(long, default_value = ".maskwork")]
        out: PathBuf,
        /// Replace an existing workspace and its history
        #[arg(long)]
        force: bool,
    },
    /// List doubtful places, worst first, as maskctl selections with pictures
    Survey {
        /// Only this voxel box
        #[arg(long = "box", num_args = 6, value_names = ["X0", "Y0", "Z0", "X1", "Y1", "Z1"])]
        bbox: Vec<u32>,
        /// Number of places to return
        #[arg(long, default_value_t = 12)]
        limit: usize,
        /// Folder of the maskctl workspace
        #[arg(long, default_value = ".maskwork")]
        out: PathBuf,
        #[arg(short, long)]
        branch: Option<String>,
    },
    /// Recompute the bone in one box from scans and models, as maskctl previews
    Refine {
        #[arg(long = "box", num_args = 6, required = true, value_names = ["X0", "Y0", "Z0", "X1", "Y1", "Z1"])]
        bbox: Vec<u32>,
        /// Trust in the model
        #[arg(long, default_value_t = 1.0)]
        model: f64,
        /// Add thin walls that the scan shows
        #[arg(long, default_value_t = 0.5)]
        wall: f64,
        /// Remove bone that lies in air
        #[arg(long, default_value_t = 0.5)]
        air: f64,
        /// More (positive) or less (negative) bone everywhere
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        bias: f64,
        /// Try up to 6 values of one weight side by side
        #[arg(long, value_name = "WEIGHT=A,B,C")]
        sweep: Option<String>,
        /// A point or line that is bone: X,Y,Z or X,Y,Z:X,Y,Z:...
        #[arg(long, value_name = "LINE", value_parser = line)]
        bone: Vec<refine::Line>,
        /// A point or line that is not bone
        #[arg(long, value_name = "LINE", value_parser = line)]
        empty: Vec<refine::Line>,
        /// Show slices along this voxel axis instead of a 3D view
        #[arg(long, value_parser = ["x", "y", "z"])]
        slice: Option<String>,
        /// Folder of the maskctl workspace
        #[arg(long, default_value = ".maskwork")]
        out: PathBuf,
        #[arg(short, long)]
        branch: Option<String>,
    },
    /// Measure a labelmap against a finished one on the same grid
    Compare {
        reference: PathBuf,
        /// Folder of the maskctl workspace
        #[arg(long, default_value = ".maskwork")]
        out: PathBuf,
        #[arg(short, long)]
        branch: Option<String>,
        /// Only this voxel box
        #[arg(long = "box", num_args = 6, value_names = ["X0", "Y0", "Z0", "X1", "Y1", "Z1"])]
        bbox: Vec<u32>,
    },
}

#[derive(Subcommand)]
enum EngineCommand {
    /// Install the engine and the weights of a preset
    Install(TaskChoice),
    /// Show the installed versions
    Status,
    /// Move to the newest TotalSegmentator and report what changed
    Update,
}

#[derive(Subcommand)]
enum ScanCommand {
    /// Import a DICOM folder, ZIP archive or file, or a NIfTI, NRRD or MetaImage file in HU
    Add {
        path: PathBuf,
        /// Short name for this scan. Do not use personal data
        #[arg(long)]
        name: String,
        /// Which series to use when there are several, counted from 1
        #[arg(long)]
        series: Option<usize>,
    },
    /// List the imported scans
    List,
    /// Write a scan as NIfTI
    Export { name: String, output: PathBuf },
}

#[derive(Subcommand)]
enum ModelCommand {
    /// Run models on the scans and keep their probabilities
    Run {
        #[command(flatten)]
        tasks: TaskChoice,
        /// Only this scan. Repeat for several
        #[arg(long)]
        scan: Vec<String>,
        /// Replace results that exist
        #[arg(long)]
        again: bool,
    },
}

#[derive(Args)]
struct TaskChoice {
    /// Set of tasks to use
    #[arg(long, value_enum, default_value = "head", conflicts_with = "task")]
    preset: Preset,
    /// A single TotalSegmentator task instead. Repeat for several
    #[arg(long)]
    task: Vec<String>,
}

impl TaskChoice {
    fn names(&self) -> Vec<String> {
        if self.task.is_empty() {
            self.preset.tasks().iter().map(|t| t.to_string()).collect()
        } else {
            self.task.clone()
        }
    }
}

/// Runs the program and returns its exit code.
pub fn run() -> i32 {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) => {
            let _ = error.print();
            return error.exit_code();
        }
    };
    let json_out = cli.json;
    match dispatch(cli) {
        Ok(value) => {
            if json_out {
                let mut envelope = Map::new();
                envelope.insert("ok".into(), Value::Bool(true));
                if let Value::Object(map) = value {
                    envelope.extend(map);
                }
                print(&Value::Object(envelope).to_string());
            } else {
                print(&format!("{value:#}"));
            }
            EXIT_OK
        }
        Err(error) => {
            if json_out {
                print(&json!({ "ok": false, "error": error.to_json() }).to_string());
            } else {
                eprintln!("error [{}]: {error}", error.code());
            }
            error.exit_code()
        }
    }
}

fn print(text: &str) {
    // A closed pipe is not worth a message.
    let _ = writeln!(io::stdout().lock(), "{text}");
}

fn dispatch(cli: Cli) -> Result<Value> {
    let root = cli.workspace.as_path();
    match cli.command {
        Command::Engine(command) => engine(command),
        Command::Scan(command) => scan(root, command),
        Command::Align { primary } => align::run(&Store::open(root)?, &primary),
        Command::Survey {
            bbox,
            limit,
            out,
            branch,
        } => survey::run(
            &Store::open(root)?,
            &survey::Options {
                workspace: &out,
                branch: branch.as_deref(),
                bbox: voxel_box(&bbox)?,
                limit,
            },
        ),
        Command::Refine {
            bbox,
            model,
            wall,
            air,
            bias,
            sweep,
            bone,
            empty,
            slice,
            out,
            branch,
        } => refine::run(
            &Store::open(root)?,
            &refine::Options {
                workspace: &out,
                branch: branch.as_deref(),
                bbox: voxel_box(&bbox)?.ok_or_else(|| Error::usage("--box needs 6 numbers"))?,
                weights: refine::Weights {
                    model,
                    wall,
                    air,
                    bias,
                },
                sweep: sweep.as_deref(),
                bone: &bone,
                empty: &empty,
                slice_axis: slice.and_then(|axis| ["x", "y", "z"].iter().position(|a| *a == axis)),
            },
        ),
        Command::Compare {
            reference,
            out,
            branch,
            bbox,
        } => compare::run(&out, branch.as_deref(), &reference, voxel_box(&bbox)?),
        Command::Build {
            spacing,
            like,
            out,
            force,
        } => build::run(
            &Store::open(root)?,
            &build::Options {
                spacing,
                like: like.as_deref(),
                output: &out,
                force,
            },
        ),
        Command::Model(ModelCommand::Run { tasks, scan, again }) => {
            let store = Store::open(root)?;
            let scans = if scan.is_empty() {
                store.scans()?.into_iter().map(|scan| scan.name).collect()
            } else {
                scan
            };
            let required = !tasks.task.is_empty();
            model::run(
                &store,
                &Engine::open()?,
                &scans,
                &tasks.names(),
                required,
                again,
            )
        }
    }
}

fn engine(command: EngineCommand) -> Result<Value> {
    match command {
        EngineCommand::Install(tasks) => {
            let engine = Engine::install()?;
            let names = tasks.names();
            engine.fetch(&names.iter().map(String::as_str).collect::<Vec<_>>())?;
            engine.status()
        }
        EngineCommand::Status => Engine::open()?.status(),
        EngineCommand::Update => Engine::open()?.update(),
    }
}

fn scan(root: &Path, command: ScanCommand) -> Result<Value> {
    match command {
        ScanCommand::Add { path, name, series } => add_scan(root, &path, &name, series),
        ScanCommand::List => {
            let scans = Store::open(root)?.scans()?;
            Ok(json!({ "scans": scans.iter().map(summary).collect::<Vec<_>>() }))
        }
        ScanCommand::Export { name, output } => {
            let volume = Store::open(root)?.volume(&name)?;
            write_nifti(&output, &volume.geometry, &volume.values)?;
            Ok(json!({ "scan": name, "output": output }))
        }
    }
}

fn add_scan(root: &Path, path: &Path, name: &str, choice: Option<usize>) -> Result<Value> {
    check_name(name)?;
    if !path.exists() {
        return Err(Error::not_found(format!(
            "{} does not exist",
            path.display()
        )));
    }
    let (volume, recording) = if dicom::is_dicom_input(path) {
        let series = dicom::find_series(path)?;
        let list = || {
            let list: Vec<Value> = series.iter().map(dicom::Series::summary).collect();
            json!({ "series": list })
        };
        let index = match choice {
            None if series.len() > 1 => {
                return Err(Error::usage_with(
                    format!("there are {} series, pick one with --series", series.len()),
                    list(),
                ));
            }
            None => 0,
            Some(number) if (1..=series.len()).contains(&number) => number - 1,
            Some(_) => return Err(Error::usage_with("there is no such series", list())),
        };
        let series = &series[index];
        if series.recording.modality != "CT" {
            return Err(Error::usage(format!(
                "only CT is supported, this is {}",
                series.recording.modality
            )));
        }
        (dicom::load(series)?, series.summary())
    } else {
        (Volume::read(path)?, Value::Null)
    };
    let store = Store::create(root)?;
    let meta = ScanMeta::new(name, &volume, recording);
    store.add_scan(&meta, &volume)?;
    Ok(summary(&meta))
}

fn summary(scan: &ScanMeta) -> Value {
    json!({
        "name": scan.name,
        "dimensions": scan.geometry.dimensions,
        "spacing_mm": scan.geometry.spacing,
        "orientation": scan.geometry.orientation_string(),
        "recording": scan.recording,
        "missing_voxels": scan.missing_voxels,
    })
}

/// The box of a `--box X0 Y0 Z0 X1 Y1 Z1` argument.
fn voxel_box(values: &[u32]) -> Result<Option<VoxelBox>> {
    match *values {
        [x0, y0, z0, x1, y1, z1] => VoxelBox::new([x0, y0, z0], [x1, y1, z1]).map(Some),
        _ => Ok(None),
    }
}

/// Reads `X,Y,Z:X,Y,Z:...`.
fn line(text: &str) -> std::result::Result<Vec<[u32; 3]>, String> {
    text.split(':')
        .map(|point| {
            let numbers: Vec<u32> = point
                .split(',')
                .map(|v| {
                    v.trim()
                        .parse()
                        .map_err(|_| format!("{v:?} is not a voxel index"))
                })
                .collect::<std::result::Result<_, _>>()?;
            numbers
                .try_into()
                .map_err(|_| format!("{point:?} needs three numbers"))
        })
        .collect()
}
