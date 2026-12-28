# segctl

[Quick Start](#quick-start) · [Commands](#commands) · [How It Works](#how-it-works) ·
[Development](#development) · [Agent Skill][skill]

[skill]: https://github.com/kaufmann-dev/dotfiles/tree/main/dot_agents/skills/skull-modeling

Rust CLI that turns CT scans into a first 3D labelmap, made to be used by AI agents. It runs
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator), merges several partial scans of one person
into one complete labelmap, and corrects doubtful places from the scan itself. The result is a workspace for
[maskctl](https://github.com/kaufmann-dev/maskctl), which does all further editing.

Not a medical device. Do not use it for diagnosis or treatment.

## Quick Start

Requires Rust 1.89+, `maskctl`, and
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator#installation) with its `TotalSegmentator` command
on `PATH` (tested with 2.18.0). A graphics card is optional.

```sh
cargo install --path .

segctl scan add first_ct.zip --name a
segctl scan add second_ct.zip --name b
segctl model run                            # downloads missing weights the first time
segctl align --primary a                    # only with several scans
segctl build                                # writes .maskwork/

maskctl render --view overview
maskctl export skull.nii.gz
```

Without a graphics card, `model run` takes about 7 to 13 minutes and up to 4 GB of memory per head scan.

## Commands

| Command                  | Purpose                                                           |
| ------------------------ | ----------------------------------------------------------------- |
| `scan add\|list\|export` | Import DICOM folders, ZIPs, NIfTI, NRRD or MetaImage; write NIfTI |
| `model run`              | Run the models (`--preset head` or `body`, or single `--task`s)   |
| `align --primary NAME`   | Align the other scans, with one transform per rigid body          |
| `build`                  | Merge everything into one labelmap                                |
| `survey`                 | List doubtful places, worst first, with pictures                  |
| `refine --box ...`       | Recompute the bone in one box; candidates are `maskctl` previews  |
| `compare REF`            | Measure the labelmap against a finished one                       |

Every command supports `--json` and uses the exit codes of `maskctl`.

## How It Works

- **The model says what a voxel is, the scan says where the edge is.** The probabilities of the model are
  kept, sampled smoothly, and turned into labels only once, at the end.
- **Merging:** parts that only one scan shows come from that scan. Where scans overlap, the main scan wins and
  the others only add bone it does not show. Skull, jaw and vertebrae are aligned separately, because they
  move between scans.
- **Corrections:** `refine` combines the model, thin walls seen in the scan, air, and lines drawn by the agent.
- **Privacy:** no patient data from DICOM headers is stored or printed. Models run on your computer; the
  only network access is the download of missing weights.
  `.segwork/` and `.maskwork/` still hold the scans, so never share them.

## Development

```sh
cargo fmt --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release
```
