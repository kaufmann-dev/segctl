//! From two partial scans of a synthetic head to one refined labelmap.

use std::{fs, path::Path};

use glam::{DMat3, DVec3};
use maskctl::{geometry::VoxelBox, store::workspace::Workspace};
use segctl::{
    align, build, evidence,
    fusion::Fusion,
    refine,
    store::{ScanMeta, Store},
    survey,
    volume::Volume,
};
use serde_json::json;

const SKULL: u16 = 3;
const JAW: u16 = 1;

/// Distance to the surface of an ellipsoid, negative inside. Good enough near the surface.
fn ellipsoid(p: DVec3, radii: DVec3) -> f64 {
    let near = (p / radii).length();
    let steep = (p / (radii * radii)).length().max(1e-6);
    near * (near - 1.0) / steep
}

fn block(p: DVec3, center: DVec3, half: DVec3) -> f64 {
    let q = (p - center).abs() - half;
    q.max(DVec3::ZERO).length() + q.max_element().min(0.0) - 2.0
}

/// Distance to the bone of the skull: a shell with some landmarks.
fn skull(p: DVec3) -> f64 {
    let p = p - DVec3::new(0.0, 0.0, 20.0);
    let outer = ellipsoid(p, DVec3::new(38.0, 48.0, 42.0));
    let shell = outer.max(-(outer + 5.0));
    let nose = block(p, DVec3::new(2.0, 50.0, -14.0), DVec3::new(3.0, 5.0, 8.0));
    let ear = block(p, DVec3::new(-37.0, -8.0, -12.0), DVec3::new(4.0, 6.0, 4.0));
    let cheek = block(p, DVec3::new(32.0, 26.0, -16.0), DVec3::new(5.0, 5.0, 3.0));
    shell.min(nose).min(ear).min(cheek)
}

/// Distance to the jaw: two branches and a chin.
fn jaw(p: DVec3) -> f64 {
    let side = |x: f64| block(p, DVec3::new(x, 14.0, -36.0), DVec3::new(2.0, 24.0, 5.0));
    let rise = |x: f64| block(p, DVec3::new(x, -8.0, -28.0), DVec3::new(2.0, 4.0, 10.0));
    let chin = block(p, DVec3::new(1.0, 40.0, -38.0), DVec3::new(26.0, 2.0, 5.0));
    side(-27.0)
        .min(side(27.0))
        .min(rise(-27.0))
        .min(rise(27.0))
        .min(chin)
}

/// How the second scan lies in space, and how the jaw moved before it.
fn second_pose(p: DVec3) -> DVec3 {
    turn() * p + DVec3::new(12.0, -30.0, 400.0)
}

fn turn() -> DMat3 {
    DMat3::from_axis_angle(DVec3::new(1.0, 0.3, -0.2).normalize(), 0.15)
}

fn jaw_moved(p: DVec3) -> DVec3 {
    p + DVec3::new(0.5, 1.0, -2.5)
}

fn back(q: DVec3) -> DVec3 {
    turn().transpose() * (q - DVec3::new(12.0, -30.0, 400.0))
}

/// Adds a scan and what a model would say about it. `bones` gives the distances to skull and jaw
/// at a place in the scanner; `extra` is bone that the model misses.
fn add(
    store: &Store,
    name: &str,
    origin: [f64; 3],
    size_mm: [f64; 3],
    spacing: [f64; 3],
    bones: impl Fn(DVec3) -> [f64; 2],
    extra: impl Fn(DVec3) -> f64,
) {
    let grid = |spacing: [f64; 3]| {
        let dims = std::array::from_fn(|a| (size_mm[a] / spacing[a]) as u32);
        maskctl::geometry::VolumeGeometry::from_origin_spacing(dims, origin, spacing).unwrap()
    };
    let places = |grid: &maskctl::geometry::VolumeGeometry| {
        let [nx, ny, nz] = grid.dimensions;
        let mut out = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    out.push(grid.voxel_to_world_vec(DVec3::new(x.into(), y.into(), z.into())));
                }
            }
        }
        out
    };
    let geometry = grid(spacing);
    let mut state = 1u64;
    let values = places(&geometry)
        .into_iter()
        .map(|p| {
            let [a, b] = bones(p);
            let distance = a.min(b).min(extra(p));
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1442);
            let noise = (state >> 40) as f64 / f64::from(1 << 24) - 0.5;
            (40.0 + 1000.0 / (1.0 + (distance / 0.3).exp()) + 80.0 * noise) as i16
        })
        .collect();
    let volume = Volume { geometry, values };
    store
        .add_scan(&ScanMeta::new(name, &volume, json!({})), &volume)
        .unwrap();

    let grid = grid([1.0; 3]);
    let places = places(&grid);
    let mut bytes = Vec::new();
    let mut classes = Vec::new();
    for (index, (id, class)) in [(SKULL, "skull"), (JAW, "mandible")]
        .into_iter()
        .enumerate()
    {
        classes.push(json!({
            "id": id, "name": class, "offset": bytes.len(),
            "low": [0, 0, 0], "size": grid.dimensions,
        }));
        bytes.extend(places.iter().map(|p| {
            let odds = (-4.0 * bones(*p)[index]).clamp(-8.0, 8.0);
            ((odds + 8.0) / 16.0 * 255.0).round() as u8
        }));
    }
    let task = "craniofacial_structures";
    fs::write(
        evidence::result_file(store, name, task, "bin").unwrap(),
        bytes,
    )
    .unwrap();
    let meta = json!({
        "task": task, "scan": name, "grid": grid, "engine": {}, "seconds": 0.0,
        "parts": [{ "file": format!("{task}.bin"), "task_id": 0, "weights_sha256": [], "classes": classes }],
    });
    let file = evidence::result_file(store, name, task, "json").unwrap();
    fs::write(file, meta.to_string()).unwrap();
}

/// The first scan lacks the top of the head, the second one the lower half of the jaw.
fn two_scans(folder: &Path) -> Store {
    let store = Store::create(&folder.join(".segwork")).unwrap();
    let plate = |p: DVec3| block(p, DVec3::new(0.0, 0.0, 12.0), DVec3::new(10.0, 10.0, -1.8));
    add(
        &store,
        "low",
        [-50.0, -60.0, -50.0],
        [100.0, 125.0, 85.0],
        [0.8, 0.8, 1.0],
        |p| [skull(p), jaw(p)],
        plate,
    );
    add(
        &store,
        "high",
        [-45.0, -95.0, 362.0],
        [115.0, 130.0, 112.0],
        [0.9, 0.9, 0.7],
        |q| {
            let p = back(q);
            [skull(p), jaw(p - (jaw_moved(p) - p))]
        },
        |q| plate(back(q)),
    );
    store
}

#[test]
fn partial_scans_become_one_complete_head() {
    let folder = tempfile::tempdir().unwrap();
    let store = two_scans(folder.path());

    // Every body gets its own transform.
    align::run(&store, "low").unwrap();
    let alignment = align::load(&store).unwrap();
    let fit = &alignment.scans[0];
    let body = |name: &str| fit.bodies.iter().find(|b| b.body == name).unwrap();
    for p in [
        DVec3::new(30.0, 10.0, 0.0),
        DVec3::new(0.0, 60.0, 5.0),
        DVec3::new(-20.0, -30.0, 40.0),
    ] {
        let error = body("skull").transform.apply(p).distance(second_pose(p));
        assert!(error < 0.3, "skull {error}");
    }
    let p = DVec3::new(27.0, 14.0, -30.0);
    let error = body("jaw")
        .transform
        .apply(p)
        .distance(second_pose(jaw_moved(p)));
    assert!(error < 0.5, "jaw {error}");
    let [median, _] = body("jaw").movement_mm.unwrap();
    assert!((median - 2.74).abs() < 0.4, "jaw moved {median}");

    // One labelmap shows everything, with the jaw where the first scan has it.
    let output = folder.path().join(".maskwork");
    let options = build::Options {
        spacing: None,
        like: None,
        output: &output,
        force: false,
    };
    build::run(&store, &options).unwrap();
    assert!(
        build::run(&store, &options).is_err(),
        "an existing history must be safe"
    );
    let ws = Workspace::open(&output).unwrap();
    let manifest = ws.manifest(0).unwrap();
    let grid = manifest.geometry.clone();
    let whole = VoxelBox::full(grid.dimensions);
    let labels = manifest.load_roi(&ws.objects_dir(), whole).unwrap();
    let [nx, ny, nz] = labels.size();
    let (mut wrong, mut bone, mut top, mut bottom) = (0, 0, 0, 0);
    for (i, &label) in labels.data.iter().enumerate() {
        let v = [i % nx, i / nx % ny, i / (nx * ny)].map(|v| v as f64);
        let p = grid.voxel_to_world_vec(v.into());
        let (a, b) = (skull(p), jaw(p));
        bone += usize::from(a.min(b) < 0.0);
        top += usize::from(label == SKULL && p.z > 55.0);
        bottom += usize::from(label == JAW && p.z < -40.0);
        // Everywhere, also along the borders of the scans, the surface is right to about a voxel.
        let expected = if a < b { SKULL } else { JAW };
        wrong += usize::from(a.min(b) < -0.9 && label != expected || a.min(b) > 1.1 && label != 0);
    }
    assert!(
        nz > 100 && top > 1000 && bottom > 1000,
        "{nz} {top} {bottom}"
    );
    assert!(
        wrong * 1000 < bone,
        "{wrong} of {bone} voxels are more than a voxel off"
    );

    // The plate that the model missed is on the list, and can be added.
    let list = survey::run(
        &store,
        &survey::Options {
            workspace: &output,
            branch: None,
            bbox: None,
            limit: 5,
        },
    )
    .unwrap();
    assert!(list["found"].is_number());
    let middle = grid.world_to_voxel_vec(DVec3::new(0.0, 0.0, 12.0)).round();
    let reach = (14.0 / grid.spacing[0]) as u32;
    let center = middle.to_array().map(|v| v as u32);
    let bbox = VoxelBox {
        min: center.map(|v| v - reach),
        max: center.map(|v| v + reach),
    };
    let seed = vec![center];
    let options = refine::Options {
        workspace: &output,
        branch: None,
        bbox,
        weights: refine::Weights {
            model: 1.0,
            wall: 1.8,
            air: 0.0,
            bias: 0.0,
        },
        sweep: None,
        bone: &[seed],
        empty: &[],
        slice_axis: Some(1),
    };
    let preview = refine::run(&store, &options).unwrap();
    assert_eq!(preview["preview"], true);
    let changed: VoxelBox = serde_json::from_value(preview["changed_bbox"].clone()).unwrap();
    assert!((0..3).all(|a| changed.min[a] > bbox.min[a] && changed.max[a] < bbox.max[a]));
    let (_, new) = ws
        .load_preview(preview["preview_id"].as_str().unwrap())
        .unwrap();
    let new = new.load_roi(&ws.objects_dir(), bbox).unwrap();
    let plate = new.data.iter().filter(|label| **label == SKULL).count() as f64;
    let area = plate * grid.voxel_volume_mm3();
    assert!(area > 200.0, "only {area} mm3 of the plate was found");

    // Later calls keep the drawn line and what other commands have changed.
    let id = preview["preview_id"].as_str().unwrap();
    maskctl::api::commit_preview_cmd(&ws, "main", id, false).unwrap();
    let head = ws.manifest(1).unwrap();
    let outside = center.map(|v| v + 5);
    let spot = VoxelBox {
        min: outside,
        max: outside,
    };
    let mut edit = head.load_roi(&ws.objects_dir(), spot).unwrap();
    let by_hand = if edit.data[0] == SKULL { 0 } else { SKULL };
    edit.data[0] = by_hand;
    let (edited, stats) = head.apply_roi(&ws.objects_dir(), &edit).unwrap();
    ws.commit_manifest(
        "main",
        1,
        &[],
        &edited,
        &stats,
        "sculpt",
        json!({}),
        String::new(),
        json!({}),
    )
    .unwrap();
    let options = refine::Options {
        bone: &[],
        weights: refine::Weights {
            wall: 0.0,
            ..options.weights
        },
        ..options
    };
    let preview = refine::run(&store, &options).unwrap();
    let (_, new) = ws
        .load_preview(preview["preview_id"].as_str().unwrap())
        .unwrap();
    let label = |p: [u32; 3]| {
        let one = VoxelBox { min: p, max: p };
        new.load_roi(&ws.objects_dir(), one).unwrap().data[0]
    };
    assert_eq!(label(center), SKULL);
    assert_eq!(label(outside), by_hand);
}

#[test]
fn another_person_is_refused() {
    let folder = tempfile::tempdir().unwrap();
    let store = Store::create(&folder.path().join(".segwork")).unwrap();
    let nothing = |_: DVec3| 100.0;
    add(
        &store,
        "a",
        [-50.0, -60.0, -50.0],
        [100.0, 125.0, 85.0],
        [1.0; 3],
        |p| [skull(p), jaw(p)],
        nothing,
    );
    let other = |p: DVec3| {
        let tube = (p.truncate().length() - 14.0).abs() - 3.0;
        [tube.max(p.z.abs() - 36.0), 100.0]
    };
    add(
        &store,
        "b",
        [-40.0, -40.0, -40.0],
        [80.0, 80.0, 80.0],
        [1.0; 3],
        other,
        nothing,
    );
    assert!(align::run(&store, "a").is_err());
    assert!(align::load(&store).is_err());
}

#[test]
fn a_single_scan_needs_no_alignment() {
    let folder = tempfile::tempdir().unwrap();
    let store = Store::create(&folder.path().join(".segwork")).unwrap();
    add(
        &store,
        "a",
        [-50.0, -60.0, -50.0],
        [100.0, 125.0, 85.0],
        [1.0; 3],
        |p| [skull(p), jaw(p)],
        |_| 100.0,
    );
    let alignment = align::load(&store).unwrap();
    let fusion = Fusion::load(&store, &alignment, None, 1.0).unwrap();
    assert_eq!(fusion.scan_names(), ["a"]);
}
