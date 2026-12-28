//! Command line: one JSON envelope per call and the same exit codes as `maskctl`.

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
};

use clap::{Args, Parser, Subcommand};
use maskctl::error::EXIT_OK;
use serde_json::{Map, Value, json};

use crate::{
    Error, Result, align, build, dicom,
    engine::Engine,
    model::{self, Preset},
    store::{DEFAULT_DIR, ScanMeta, Store, check_name},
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
