//! The `.segwork` folder: scans, model results and alignment. Labels live in `.maskwork`.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use maskctl::{geometry::VolumeGeometry, store::workspace::write_json_atomic};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::{
    Error, Result,
    volume::{MISSING, Volume},
};

pub const DEFAULT_DIR: &str = ".segwork";

pub struct Store {
    pub root: PathBuf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScanMeta {
    pub name: String,
    pub geometry: VolumeGeometry,
    /// How the scan was recorded, as far as the file says. Never patient data.
    pub recording: serde_json::Value,
    pub missing_voxels: usize,
}

impl Store {
    pub fn create(root: &Path) -> Result<Self> {
        fs::create_dir_all(root.join("scans"))?;
        // Scans are private, and the folder is often inside a repository.
        fs::write(root.join(".gitignore"), "*\n")?;
        Ok(Self {
            root: root.to_path_buf(),
        })
    }

    pub fn open(root: &Path) -> Result<Self> {
        if !root.join("scans").is_dir() {
            return Err(Error::workspace_not_found(format!(
                "no scans in {} (start with `segctl scan add PATH --name NAME`)",
                root.display()
            )));
        }
        Ok(Self {
            root: root.to_path_buf(),
        })
    }

    pub fn add_scan(&self, meta: &ScanMeta, volume: &Volume) -> Result<()> {
        write_values(&self.scan_file(&meta.name, "raw"), &volume.values)?;
        write_json_atomic(&self.scan_file(&meta.name, "json"), meta)
    }

    fn scan_file(&self, name: &str, extension: &str) -> PathBuf {
        self.root.join("scans").join(format!("{name}.{extension}"))
    }

    pub fn scans(&self) -> Result<Vec<ScanMeta>> {
        let mut scans = Vec::new();
        for entry in fs::read_dir(self.root.join("scans"))? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "json") {
                scans.push(read_json::<ScanMeta>(&path)?);
            }
        }
        scans.sort_by(|a, b| a.name.cmp(&b.name));
        if scans.is_empty() {
            return Err(Error::not_found("no scans have been added yet"));
        }
        Ok(scans)
    }

    pub fn scan(&self, name: &str) -> Result<ScanMeta> {
        self.scans()?
            .into_iter()
            .find(|scan| scan.name == name)
            .ok_or_else(|| Error::not_found(format!("there is no scan named {name:?}")))
    }

    pub fn volume(&self, name: &str) -> Result<Volume> {
        let meta = self.scan(name)?;
        let bytes = fs::read(self.scan_file(name, "raw"))?;
        let values: Vec<i16> = bytes
            .as_chunks()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect();
        if values.len() as u64 != meta.geometry.voxel_count() {
            return Err(Error::Internal(format!("scan {name:?} is incomplete")));
        }
        Ok(Volume {
            geometry: meta.geometry,
            values,
        })
    }

    pub fn dir(&self, name: &str) -> Result<PathBuf> {
        let dir = self.root.join(name);
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }
}

pub fn check_name(name: &str) -> Result<()> {
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_');
    if name.is_empty() || !name.chars().all(plain) {
        return Err(Error::usage(
            "names may only contain letters, digits, - and _",
        ));
    }
    Ok(())
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_str(&fs::read_to_string(path)?)?)
}

pub fn write_values(path: &Path, values: &[i16]) -> Result<()> {
    let folder = path.parent().unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(folder)?;
    for part in values.chunks(1 << 20) {
        let bytes: Vec<u8> = part.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all(&bytes)?;
    }
    file.persist(path).map_err(|e| Error::Io(e.error))?;
    Ok(())
}

impl ScanMeta {
    pub fn new(name: &str, volume: &Volume, recording: serde_json::Value) -> Self {
        Self {
            name: name.into(),
            geometry: volume.geometry.clone(),
            recording,
            missing_voxels: volume.values.iter().filter(|&&v| v == MISSING).count(),
        }
    }
}
