# Repository Instructions

To use `segctl` on scans, read the `skull-modeling` skill. It is the only guide for `segctl` and `maskctl`, and lives in the
dotfiles repository: `../dotfiles/dot_agents/skills/skull-modeling/`
([GitHub](https://github.com/kaufmann-dev/dotfiles/tree/main/dot_agents/skills/skull-modeling)). This file is about
changing the code.

## Build and Verification

```bash
cargo fmt --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release    # debug builds are far too slow
```

- Tests use synthetic data and a stub engine only. Never add real scans, or pictures or numbers from them that
  identify a person.
- Judge a change to merging or refining on real scans with `segctl compare` and saved `maskctl` checks. The
  synthetic tests do not show whether a result gets better.

## Boundaries

- `maskctl` is a Git dependency and stays free of medical features. Labels, history, previews, renders and
  checks come from its library; do not build them again here.
- Python is only allowed in `engine/`. `runner.py` calls the networks directly to keep their probabilities; do
  not replace it with the `TotalSegmentator` command, which returns only final labels.
- `runner.py` is embedded in the binary and runs with the Python of the installed `TotalSegmentator` command. It
  uses internals of TotalSegmentator and nnU-Net. After an update of either, run a model again and compare it
  with a stored result, then raise `TESTED`.
- Never install or update TotalSegmentator from `segctl`; other programs use the same installation.
- Never store or print patient fields of a DICOM header. The only network access is the download of missing
  weights in `model run`.
- A change to commands, options, defaults, or stored files also changes `README.md` and the skill, in the same piece of
  work: `references/scan-to-labelmap.md`, and `scripts/prepare_teeth.py`, which reads `.segwork/` directly. Do not add a
  second guide or a skill to this repository.

## Geometry

- World coordinates are RAS in mm. DICOM is LPS, so x and y change sign on import.
- Voxel data is stored x fastest. NumPy arrays from Python are therefore indexed `[z, y, x]`.
- Transforms map from the main scan to the other scan.

## Decisions Backed by Measurements

Do not undo these without measuring again:

- Another scan may only add bone inside the main scan. Equal weights blurred the ear bone.
- `refine` has no term for edges in the image. It made every test region worse.
- Averaging shifted runs, softer input images, and the tasks `head_glands_cavities` and
  `headneck_bones_vessels` cost time without a useful gain.
- The jaw canal of the `teeth` task is mostly bone in the finished reference. Do not carve it out.
