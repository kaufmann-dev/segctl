//! `segctl`: turns medical scans into a first labelmap.

pub mod align;
pub mod build;
pub mod cli;
pub mod compare;
pub mod dicom;
pub mod engine;
pub mod evidence;
pub mod fusion;
pub mod model;
pub mod picture;
pub mod refine;
pub mod store;
pub mod survey;
pub mod volume;
pub mod wall;

pub use maskctl::error::{MaskctlError as Error, Result};
