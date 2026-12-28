//! The installed TotalSegmentator, driven through a small Python script.

use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Error, Result};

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
    /// The Python that has TotalSegmentator.
    python: PathBuf,
}

impl Engine {
    /// Finds the `TotalSegmentator` command and the Python that it runs with.
    pub fn open() -> Result<Self> {
        let path = std::env::var_os("PATH").unwrap_or_default();
        let command = std::env::split_paths(&path)
            .map(|folder| folder.join("TotalSegmentator"))
            .find(|file| file.is_file())
            .ok_or_else(|| {
                Error::not_found(
                    "TotalSegmentator is not installed, or its command is not on PATH \
                     (https://github.com/wasserth/TotalSegmentator)",
                )
            })?;
        let python = interpreter(&command)?.ok_or_else(|| {
            Error::Internal(format!(
                "the first line of {} does not name its Python",
                command.display()
            ))
        })?;
        Ok(Self { python })
    }

    /// The installed versions, stored with every result.
    pub fn version(&self) -> Result<Value> {
        self.call(&["version"])
    }

    pub fn describe(&self, task: &str) -> Result<Task> {
        Ok(serde_json::from_value(self.call(&["describe", task])?)?)
    }

    /// Downloads the missing weights of a task to where TotalSegmentator keeps them.
    pub fn fetch(&self, task: &str) -> Result<Task> {
        Ok(serde_json::from_value(self.call(&["fetch", task])?)?)
    }

    /// Runs one network. `request` describes the image and where the result goes.
    pub fn predict(&self, request: &Value) -> Result<Value> {
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(request.to_string().as_bytes())?;
        self.call(&["predict", &file.path().to_string_lossy()])
    }

    fn call(&self, arguments: &[&str]) -> Result<Value> {
        let mut child = Command::new(&self.python)
            // No modules from the current folder or from PYTHONPATH.
            .args(["-EP", "-c", RUNNER])
            .args(arguments)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|_| {
                Error::not_found(format!(
                    "the Python of TotalSegmentator is missing: {}",
                    self.python.display()
                ))
            })?;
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
                "TotalSegmentator stopped: {}",
                errors.unwrap_or_default()
            )));
        }
        let answer = text.lines().last().unwrap_or_default();
        serde_json::from_str(answer)
            .map_err(|_| Error::Internal("TotalSegmentator gave no usable answer".into()))
    }
}

/// The program in the `#!` line of a script.
fn interpreter(script: &Path) -> Result<Option<PathBuf>> {
    let mut start = Vec::new();
    File::open(script)?.take(4096).read_to_end(&mut start)?;
    let line = start.split(|byte| *byte == b'\n').next();
    Ok(line
        .and_then(|line| std::str::from_utf8(line).ok())
        .and_then(|line| line.strip_prefix("#!"))
        .map(|program| PathBuf::from(program.trim()))
        .filter(|program| program.is_absolute()))
}
