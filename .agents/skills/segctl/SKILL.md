---
name: segctl
description: Use the segctl CLI to turn CT scans (DICOM folders, ZIPs, NIfTI, NRRD, MetaImage) into a first 3D labelmap with TotalSegmentator, to merge several partial scans of one person into one complete labelmap, and to correct doubtful regions from the scan itself. Use when the user asks to segment a scan, convert DICOM to a labelmap, merge or align two scans, or improve an automatic segmentation. Later editing, checks and exports belong to maskctl.
---

# segctl

`segctl` makes the first labelmap, `maskctl` edits it. `segctl` keeps scans, alignment and model
results in `.segwork/`, and writes labels into a normal `maskctl` workspace (`.maskwork/`). For
viewing, committing, undoing, checking and exporting, use the `maskctl` skill.

## Conventions

- Pass `--json` to every command. Exit codes are those of `maskctl`: `0` success, `1` operational
  error, `2` wrong usage or input, `3` refused.
- Boxes, points and lines are voxel indices of the labelmap, the same as in `maskctl`.
- `.segwork/` and `.maskwork/` hold private scans. Never commit, upload or publish them, and do not use
  names or dates of birth as scan names.
- Labels of the `head` preset: 1 mandible, 2 lower teeth, 3 skull, 5 maxillary sinuses, 6 frontal
  sinuses, 7 upper teeth. 5 and 6 are air.

## From Scans to a Labelmap

```bash
segctl scan add ct_a.zip --name a --json
segctl scan add ct_b.zip --name b --json
segctl model run --json                            # minutes per scan, run it in the background
                                                   # downloads missing weights the first time
segctl align --primary a --json                    # only with several scans
segctl build --json
```

- **TotalSegmentator:** `model run` uses the installed `TotalSegmentator` command. If it is missing or its
  version does not fit, tell the user. Do not install or update it yourself, other programs may use it.
- **Main scan:** `--primary` sets the position of everything, also of movable parts such as the jaw. Take
  the scan whose position and quality should win. Another scan adds what the main scan does not show, and
  thin bone it shows better. It never removes bone inside the main scan.
- **After `align`:** open the overlay picture and read `movement_mm` of each body. The skull should fit to
  about half a voxel. A refusal means that the scans do not show the same person or share too little.
- **Grid:** `build` picks the voxel size from the finest scan. Use `--like FILE` to match an existing
  labelmap, for example to run its saved checks or `segctl compare`.
- **`--force`** deletes the existing `.maskwork/` with its history. Ask first if it holds edits.

## Correcting Doubtful Places

Decide from the scan, never from the labelmap alone.

1. `segctl survey --json` lists places, worst first, with box, reason, picture and a sweep to try. Yellow
   is the current outline, red is the find.
2. Work region by region, not entry by entry: one box around a whole ear bone or the whole nose.
3. Try several strengths. All candidates are `maskctl` previews in one picture:
   ```bash
   segctl refine --box X0 Y0 Z0 X1 Y1 Z1 --slice y --sweep air=0.5,1,1.5 --json
   maskctl slice --image fused --window -1000 1200 --axis y --at Y --box X0 Y0 Z0 X1 Y1 Z1 --json
   maskctl commit-preview <preview_id> -m "why" --json
   ```
4. Compare the candidates with the scan at the same slice. Take the strongest one that adds no specks and
   cuts no wall.
5. Run `survey` again and stop when the remaining entries are not real errors.

| Region or reason                                    | Start with                                |
| --------------------------------------------------- | ----------------------------------------- |
| Air cells filled with bone (`bone_in_air`)          | `--sweep air=0.5,1,1.5`                   |
| Thin walls of nose and orbits (`wall_not_labelled`) | `--sweep wall=0.5,0.75,1,1.25 --air 0.25` |
| Faint wall that no weight closes                    | `--bone` lines along the wall             |
| Canal or opening filled with bone                   | `--empty` lines along its middle          |

- **Lines:** `--bone 300,303,280:300,314,276:300,320,277`. Draw one line per slice, at most two slices
  apart, and repeat the option for each. Later `refine` calls and edits made with `maskctl` keep
  their voxels.
- **Limits:** a box holds up to 8 million voxels, a sweep up to 6 values. Labels at the border of the box
  stay, so leave a margin around the place you want to change.
- **Order:** a preview can only be committed on the revision it was made from. Commit one region before
  you sweep the next.
- **Leave alone:** finds between biting teeth (enamel looks like a wall) and walls that only one noisy
  slice shows. Nasal lining looks similar to bone, so do not raise `wall` until everything is closed.

## Finishing

```bash
maskctl clean -l 3 --drop-islands --keep-largest 1 -m "remove loose crumbs" --json
maskctl render --mode raking --view overview --json
maskctl path --from X Y Z --to X Y Z --json        # is a canal open, is a wall closed?
maskctl check add ... ; maskctl check run --json   # keep both true from now on
maskctl export first.nii.gz --json
```

- Prove important canals and walls with `maskctl path`. One missing voxel opens a wall, and `survey` does
  not find gaps that small.
- With a finished labelmap of the same scan, `segctl compare REF --json` reports overlap, missing and extra
  bone, and how much thin bone was found.
