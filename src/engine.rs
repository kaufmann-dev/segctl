//! The managed Python environment with TotalSegmentator.
//!
//! Everything it needs is embedded in this program. Each version gets its own folder, and the
//! weights are shared between versions.

use std::{
    ffi::OsStr,
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use maskctl::store::workspace::write_json_atomic;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Error, Result};

const PROJECT: &str = include_str!("../engine/pyproject.toml");
const LOCK: &str = include_str!("../engine/uv.lock");
const RUNNER: &str = include_str!("../engine/runner.py");

#[derive(Clone, Debug, Deserialize)]
pub struct Task {
    pub task: String,
    /// Voxel size of the model along the patient's right, front and up.
    pub spacing: [f64; 3],
    pub crop: Vec<String>,
    pub crop_task: String,
    pub crop_margin_mm: [f64; 3],
    pub needs_license: bool,
    pub mr: bool,
    pub models: Vec<Model>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub task_id: Value,
    pub folder: String,
    pub trainer: String,
    pub plans: String,
    pub configuration: String,
    pub folds: Option<Vec<Value>>,
    pub installed: bool,
    pub classes: Vec<TaskClass>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskClass {
    pub channel: u16,
    pub id: u16,
    pub name: String,
}

pub struct Engine {
    folder: PathBuf,
    home: PathBuf,
}

fn home() -> Result<PathBuf> {
    if let Some(home) = std::env::var_os("SEGCTL_HOME") {
        return Ok(home.into());
    }
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join(".local/share")))
        .ok_or_else(|| Error::Internal("the home folder is unknown".into()))?;
    Ok(data.join("segctl"))
}

/// Name of the engine folder for a project definition.
fn version_id(project: &str, lock: &str) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(project.as_bytes());
    hash.update(lock.as_bytes());
    hash.finalize().to_hex()[..12].to_string()
}

fn run_uv(folder: &Path, arguments: &[&str]) -> Result<()> {
    let status = Command::new("uv")
        .args(arguments)
        .current_dir(folder)
        .env_remove("VIRTUAL_ENV")
        .env_remove("UV_PROJECT_ENVIRONMENT")
        .stdout(Stdio::null())
        .status()
        .map_err(|_| {
            Error::usage("uv is needed to install the engine: https://docs.astral.sh/uv")
        })?;
    if status.success() {
        Ok(())
    } else {
        Err(Error::Internal(format!(
            "`uv {}` failed",
            arguments.join(" ")
        )))
    }
}

fn hardware() -> &'static str {
    let nvidia = Command::new("nvidia-smi")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if nvidia { "cuda" } else { "cpu" }
}

impl Engine {
    pub fn open() -> Result<Self> {
        let home = home()?;
        let active = fs::read_to_string(home.join("engine/active")).map_err(|_| {
            Error::not_found("the engine is not installed (run `segctl engine install`)")
        })?;
        let engine = Self {
            folder: home.join("engine").join(active.trim()),
            home,
        };
        // The script belongs to this program, whichever versions are installed.
        fs::write(engine.folder.join("runner.py"), RUNNER)?;
        Ok(engine)
    }

    /// Installs the versions that belong to this program.
    pub fn install() -> Result<Self> {
        Self::set_up(PROJECT, LOCK)
    }

    fn set_up(project: &str, lock: &str) -> Result<Self> {
        let home = home()?;
        let id = version_id(project, lock);
        let folder = home.join("engine").join(&id);
        fs::create_dir_all(&folder)?;
        fs::write(folder.join("pyproject.toml"), project)?;
        fs::write(folder.join("uv.lock"), lock)?;
        run_uv(&folder, &["sync", "--frozen", "--extra", hardware()])?;
        let weights = home.join("totalseg");
        fs::create_dir_all(&weights)?;
        write_json_atomic(
            &weights.join("config.json"),
            &json!({ "totalseg_id": "", "send_usage_stats": false, "prediction_counter": 0 }),
        )?;
        let engine = Self { folder, home };
        fs::write(engine.folder.join("runner.py"), RUNNER)?;
        engine.version()?;
        fs::write(engine.home.join("engine/active"), &id)?;
        engine.remove_others(&id)?;
        Ok(engine)
    }

    /// Every version takes about 2 GB, so only the active one is kept.
    fn remove_others(&self, id: &str) -> Result<()> {
        for entry in fs::read_dir(self.home.join("engine"))? {
            let entry = entry?;
            if entry.file_type()?.is_dir() && entry.file_name() != OsStr::new(id) {
                fs::remove_dir_all(entry.path())?;
            }
        }
        Ok(())
    }

    /// Moves to the newest TotalSegmentator and reports what is different.
    pub fn update(self) -> Result<Value> {
        let before = self.version()?;
        let newest = self.call(&["newest"])?;
        let commit = newest["commit"]
            .as_str()
            .ok_or_else(|| Error::Internal("GitHub did not name a newest commit".into()))?;
        let project = fs::read_to_string(self.folder.join("pyproject.toml"))?;
        let marker = "rev = \"";
        let start = project
            .find(marker)
            .map(|at| at + marker.len())
            .ok_or_else(|| Error::Internal("the engine has no pinned version".into()))?;
        let end = start + project[start..].find('"').unwrap_or(0);
        let current = project[start..end].to_string();
        let project = format!("{}{commit}{}", &project[..start], &project[end..]);

        let scratch = tempfile::tempdir()?;
        fs::write(scratch.path().join("pyproject.toml"), &project)?;
        fs::copy(self.folder.join("uv.lock"), scratch.path().join("uv.lock"))?;
        run_uv(scratch.path(), &["lock", "--upgrade"])?;
        let lock = fs::read_to_string(scratch.path().join("uv.lock"))?;
        let engine = Self::set_up(&project, &lock)?;
        Ok(json!({
            "commit": { "before": current, "after": commit },
            "versions": { "before": before, "after": engine.version()? },
            "newest_release": newest["release"],
            "unused_weights": newest["unused_weights"],
        }))
    }

    pub fn status(&self) -> Result<Value> {
        let id = self.folder.file_name().unwrap_or_default();
        Ok(json!({
            "folder": self.folder,
            "versions": self.version()?,
            "newer_than_program": id != OsStr::new(&version_id(PROJECT, LOCK)),
        }))
    }

    pub fn version(&self) -> Result<Value> {
        self.call(&["version"])
    }

    pub fn describe(&self, task: &str) -> Result<Task> {
        let mut answer = self.call(&["describe", task])?;
        Ok(serde_json::from_value(answer["tasks"][0].take())?)
    }

    /// Downloads the weights of the given tasks unless they are there already.
    pub fn fetch(&self, tasks: &[&str]) -> Result<Value> {
        let mut arguments = vec!["fetch"];
        arguments.extend(tasks);
        self.call(&arguments)
    }

    /// Runs one network. `request` describes the image and where the result goes.
    pub fn predict(&self, request: &Value) -> Result<Value> {
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(request.to_string().as_bytes())?;
        self.call(&["predict", &file.path().to_string_lossy()])
    }

    fn call(&self, arguments: &[&str]) -> Result<Value> {
        let mut child = Command::new(self.folder.join(".venv/bin/python"))
            .arg("-I")
            .arg(self.folder.join("runner.py"))
            .args(arguments)
            .env("TOTALSEG_HOME_DIR", self.home.join("totalseg"))
            .env_remove("TOTALSEG_WEIGHTS_PATH")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|_| Error::not_found("the engine is damaged (run `segctl engine install`)"))?;
        // Progress goes to the terminal right away; the last lines explain a failure.
        let errors = child.stderr.take().map(|errors| {
            std::thread::spawn(move || {
                let mut last = Vec::new();
                for line in BufReader::new(errors).lines().map_while(|line| line.ok()) {
                    if line.starts_with("block ") || line.starts_with("downloading ") {
                        eprintln!("{line}");
                    }
                    last.push(line);
                    if last.len() > 5 {
                        last.remove(0);
                    }
                }
                last.join("\n")
            })
        });
        let mut text = String::new();
        if let Some(mut out) = child.stdout.take() {
            out.read_to_string(&mut text)?;
        }
        let errors = errors.and_then(|thread| thread.join().ok());
        if !child.wait()?.success() {
            return Err(Error::Internal(format!(
                "the engine stopped: {}",
                errors.unwrap_or_default()
            )));
        }
        let answer = text.lines().last().unwrap_or_default();
        serde_json::from_str(answer)
            .map_err(|_| Error::Internal("the engine gave no usable answer".into()))
    }
}

/// Model results name the versions they were made with.
pub fn provenance(engine: &Engine) -> Result<Value> {
    let project = fs::read_to_string(engine.folder.join("pyproject.toml"))?;
    let commit = project
        .split("rev = \"")
        .nth(1)
        .and_then(|rest| rest.split('"').next());
    let mut versions: Value = engine.version()?;
    versions["totalsegmentator_commit"] = json!(commit);
    Ok(versions)
}
