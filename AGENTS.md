# Repository Instructions

To use `segctl` on scans, read `.agents/skills/segctl/SKILL.md`. This file is about changing the code.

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
- `engine/` is embedded in the binary. Any change to it creates a new engine folder on the next
  `engine install`. Change `uv.lock` only with `uv lock`.
- Never store or print patient fields of a DICOM header. Never access the network outside `engine` commands.
- A change to commands or options also changes `README.md` and the skill.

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
