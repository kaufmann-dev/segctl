//! Reading DICOM files and running a model, through the program itself.
#![cfg(unix)]

use std::{fs, os::unix::fs::PermissionsExt, path::Path, process::Command};

use dicom_core::{DataElement, PrimitiveValue, VR};
use dicom_dictionary_std::{tags, uids};
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};
use serde_json::Value;

/// Writes one slice whose values are `100 * slice + column`, stored with an offset of 1000.
fn slice(folder: &Path, number: usize, position: [f64; 3], orientation: &str) {
    let mut file = InMemDicomObject::new_empty();
    let mut text = |tag, vr, value: &str| {
        file.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
    };
    text(tags::SOP_CLASS_UID, VR::UI, uids::CT_IMAGE_STORAGE);
    text(
        tags::SOP_INSTANCE_UID,
        VR::UI,
        &format!("1.2.3.{}", number + 1),
    );
    text(tags::SERIES_INSTANCE_UID, VR::UI, "1.2.3");
    text(tags::MODALITY, VR::CS, "CT");
    text(tags::PATIENT_NAME, VR::PN, "SECRET^NAME");
    text(tags::IMAGE_ORIENTATION_PATIENT, VR::DS, orientation);
    let [x, y, z] = position;
    text(
        tags::IMAGE_POSITION_PATIENT,
        VR::DS,
        &format!("{x}\\{y}\\{z}"),
    );
    text(tags::PIXEL_SPACING, VR::DS, "0.5\\0.5");
    text(tags::RESCALE_SLOPE, VR::DS, "1");
    text(tags::RESCALE_INTERCEPT, VR::DS, "-1000");
    text(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2");
    let mut count = |tag, value: u16| {
        file.put(DataElement::new(tag, VR::US, PrimitiveValue::from(value)));
    };
    count(tags::ROWS, 6);
    count(tags::COLUMNS, 8);
    count(tags::SAMPLES_PER_PIXEL, 1);
    count(tags::BITS_ALLOCATED, 16);
    count(tags::BITS_STORED, 16);
    count(tags::HIGH_BIT, 15);
    count(tags::PIXEL_REPRESENTATION, 0);
    let pixels: Vec<u16> = (0..48)
        .map(|i| (1000 + 100 * number + i % 8) as u16)
        .collect();
    file.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::U16(pixels.into()),
    ));
    file.with_meta(FileMetaTableBuilder::new().transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN))
        .unwrap()
        // The names say nothing about the order.
        .write_to_file(folder.join(format!("{}.dcm", (number * 7) % 9)))
        .unwrap();
}

fn segctl(folder: &Path, arguments: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_segctl"))
        .current_dir(folder)
        .env(
            "PATH",
            format!("{}:/usr/bin:/bin", folder.join("bin").display()),
        )
        .args(arguments)
        .arg("--json")
        .output()
        .unwrap();
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn a_tilted_series_keeps_its_shape_and_its_secrets() {
    let folder = tempfile::tempdir().unwrap();
    let series = folder.path().join("series");
    fs::create_dir(&series).unwrap();
    for number in 0..9 {
        // Slices stand upright, but each one starts 0.3 mm further back: a tilted gantry.
        let n = number as f64;
        slice(
            &series,
            number,
            [-10.0, 20.0 + 0.3 * n, 5.0 + 2.0 * n],
            "1\\0\\0\\0\\1\\0",
        );
    }
    let answer = segctl(folder.path(), &["scan", "add", "series", "--name", "ct"]);
    assert_eq!(answer["ok"], true, "{answer}");

    let store = segctl::store::Store::open(&folder.path().join(".segwork")).unwrap();
    let volume = store.volume("ct").unwrap();
    assert_eq!(volume.dims(), [8, 6, 9]);
    assert_eq!(volume.values[3 + 8 * (2 + 6 * 4)], 403);
    let p = volume.geometry.voxel_to_world([3.0, 2.0, 4.0]);
    // DICOM counts towards the left and the back, segctl towards the right and the front.
    for (a, b) in p.iter().zip([8.5, -22.2, 13.0]) {
        assert!((a - b).abs() < 1e-6, "{p:?}");
    }
    for entry in fs::read_dir(folder.path().join(".segwork/scans")).unwrap() {
        let bytes = fs::read(entry.unwrap().path()).unwrap();
        assert!(!bytes.windows(6).any(|w| w == b"SECRET"));
    }
    assert!(!answer.to_string().contains("SECRET"));
}

#[test]
fn a_model_runs_once_and_its_result_is_kept() {
    let folder = tempfile::tempdir().unwrap();
    let series = folder.path().join("series");
    fs::create_dir(&series).unwrap();
    for number in 0..9 {
        slice(
            &series,
            number,
            [0.0, 0.0, 2.0 * number as f64],
            "1\\0\\0\\0\\1\\0",
        );
    }
    segctl(folder.path(), &["scan", "add", "series", "--name", "ct"]);
    let answer = segctl(folder.path(), &["model", "run", "--preset", "body"]);
    assert_eq!(answer["error"]["code"], "not_found", "{answer}");

    // Stands in for TotalSegmentator: one class in one voxel, and a list of what was done.
    let bin = folder.path().join("bin");
    fs::create_dir(&bin).unwrap();
    let program = bin.join("python");
    let command = format!("#!{}\nimport sys\n", program.display());
    fs::write(bin.join("TotalSegmentator"), command).unwrap();
    let script = r#"#!/bin/sh
task() {
  echo '{"task":"total_v3","spacing":[1.5,1.5,1.5],"crop":[],"crop_task":"","crop_margin_mm":[0,0,0],"needs_license":false,"mr":false,"models":[{"task_id":1,"folder":"f","trainer":"t","plans":"p","configuration":"c","folds":null,"installed":'$1',"classes":[{"channel":1,"id":4,"name":"sacrum"}]}]}'
}
case "$4" in
version) echo '{"torch":"0"}' ;;
describe) task false ;;
fetch)
  echo fetch >> "$(dirname "$0")/runs"
  task true ;;
predict)
  output=$(sed 's/.*"output":"\([^"]*\)".*/\1/' "$5")
  printf '\377' > "$output"
  echo run >> "$(dirname "$0")/runs"
  echo '{"classes":[{"id":4,"name":"sacrum","offset":0,"low":[1,1,1],"size":[1,1,1]}],"weights_sha256":["w"]}' ;;
esac
"#;
    fs::write(&program, script).unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();

    for _ in 0..2 {
        let answer = segctl(folder.path(), &["model", "run", "--preset", "body"]);
        assert_eq!(answer["results"][0]["found"][0], "sacrum", "{answer}");
    }
    let runs = fs::read_to_string(bin.join("runs")).unwrap();
    assert_eq!(runs, "fetch\nrun\n");
    let store = segctl::store::Store::open(&folder.path().join(".segwork")).unwrap();
    let evidence = segctl::evidence::load(&store, "ct", "total_v3").unwrap();
    assert!(evidence.classes[0].at([1, 1, 1]) > 7.9);
    assert!(evidence.classes[0].at([2, 1, 1]) < -7.9);
}
