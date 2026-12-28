"""Runs TotalSegmentator's networks for segctl and keeps their probabilities.

segctl prepares the image on the model's own grid and reads the result back, so this script only
looks up tasks, downloads weights and runs the network. It prints one JSON object on stdout and
progress on stderr.
"""

import contextlib
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn.functional as F

from totalsegmentator.config import get_weights_dir, setup_nnunet

setup_nnunet()

from nnunetv2.inference.sliding_window_prediction import (  # noqa: E402
    compute_gaussian,
    compute_steps_for_sliding_window,
)
from totalsegmentator import map_to_binary as maps  # noqa: E402
from totalsegmentator.libs import download_pretrained_weights  # noqa: E402
from totalsegmentator.map_tasks_config import TASK_CONFIGS, TASK_ID_WEIGHTS_CONFIGS  # noqa: E402
from totalsegmentator.nnunet import nnUNetPredictor  # noqa: E402
from totalsegmentator.python_api import get_task_config  # noqa: E402

# Log-odds are stored in 8 bits over this range. Must match `LOG_ODDS_RANGE` in src/evidence.rs.
LOG_ODDS_RANGE = 8.0
# Below these log-odds a class is treated as absent, which keeps the stored boxes small.
ABSENT = -6.0
# A block without a single value above this holds only air.
AIR_HU = -400.0

PARTS = [
    (maps.map_taskid_to_partname_ct, maps.class_map_5_parts),
    (maps.map_taskid_to_partname_ct_v3, maps.class_map_5_parts_total_v3),
    (maps.map_taskid_to_partname_mr, maps.class_map_parts_mr),
    (maps.map_taskid_to_partname_headneck_muscles, maps.class_map_parts_headneck_muscles),
]


def log(message):
    print(message, file=sys.stderr, flush=True)


def weights_folder(task_id):
    info = TASK_ID_WEIGHTS_CONFIGS[task_id]
    return get_weights_dir() / (info.get("rel_path") or "") / info["foldername"]


def describe(name):
    """`task` or `task:fast` / `task:fastest`, as a description that segctl can work from."""
    task, _, mode = name.partition(":")
    if task not in TASK_CONFIGS:
        raise SystemExit(f"unknown task {task!r}")
    config = get_task_config(task, fast=mode == "fast", fastest=mode == "fastest", quiet=True)
    names = maps.class_map[task]
    ids = {label: number for number, label in names.items()}
    task_ids = config["task_id"] if isinstance(config["task_id"], list) else [config["task_id"]]
    models = []
    for task_id in task_ids:
        classes = names
        for part_of_task, parts in PARTS:
            if len(task_ids) > 1 and task_id in part_of_task:
                classes = parts[part_of_task[task_id]]
        models.append({
            "task_id": task_id,
            "folder": str(weights_folder(task_id)),
            "trainer": config["trainer"],
            "plans": config["plans"] or "nnUNetPlans",
            "configuration": config["model"],
            "folds": config["folds"],
            "installed": weights_folder(task_id).exists(),
            "classes": [{"channel": c, "id": ids[label], "name": label} for c, label in classes.items()],
        })
    spacing = config["resample"]
    return {
        "task": name,
        "spacing": [float(s) for s in spacing] if isinstance(spacing, list) else [float(spacing or 1.5)] * 3,
        "crop": config["crop"] or [],
        "crop_task": config["crop_model"] or "total_v3:fastest",
        "crop_margin_mm": [float(v) for v in config["crop_addon"]],
        "needs_license": bool(TASK_CONFIGS[task].get("commercial")) or task in maps.commercial_models,
        "mr": task.endswith("_mr"),
        "models": models,
    }


def fetch(names):
    for name in names:
        for model in describe(name)["models"]:
            if not model["installed"]:
                log(f"downloading weights {model['task_id']} for {name}")
                with contextlib.redirect_stdout(sys.stderr):
                    download_pretrained_weights(model["task_id"])
    return {"tasks": [describe(name) for name in names]}


def newest():
    """What TotalSegmentator has published, compared with what this version uses."""
    api = "https://api.github.com/repos/wasserth/TotalSegmentator"
    used = {info["foldername"] for info in TASK_ID_WEIGHTS_CONFIGS.values()}
    published = {
        asset["name"].removesuffix(".zip"): release["published_at"][:10]
        for release in requests.get(f"{api}/releases?per_page=100", timeout=30).json()
        for asset in release["assets"]
        if asset["name"].startswith("Dataset")
    }
    unused = sorted((date, name) for name, date in published.items() if name not in used)
    return {
        "commit": requests.get(f"{api}/commits/master", timeout=30).json()["sha"][:12],
        "release": requests.get("https://pypi.org/pypi/TotalSegmentator/json", timeout=30).json()["info"]["version"],
        "unused_weights": [{"name": name, "published": date} for date, name in unused[-10:]],
    }


def checksum(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    torch.set_num_threads(os.cpu_count())
    return torch.device("cpu")


def predict(request):
    """Runs one network over an image and writes the log-odds of every class.

    Works through the image from bottom to top and keeps only as many slices in memory as the
    network looks at in one step.
    """
    device = pick_device()
    model = request["model"]
    folder = Path(model["folder"]) / f"{model['trainer']}__{model['plans']}__{model['configuration']}"
    with contextlib.redirect_stdout(sys.stderr):
        predictor = nnUNetPredictor(device=device, use_mirroring=False)
        predictor.initialize_from_trained_model_folder(str(folder), tuple(model["folds"] or [0]))
    if predictor.label_manager.has_regions:
        raise SystemExit("models with overlapping classes are not supported")
    config = predictor.configuration_manager
    network = predictor.network.to(device).eval()

    shape = tuple(request["shape"])  # z, y, x
    image = np.fromfile(request["input"], dtype="<f4").reshape(shape)
    empty_above = AIR_HU
    normalize = config.preprocessor_class(verbose=False)._normalize
    data = normalize(
        image[None].copy(),
        np.zeros((1, *shape), dtype=np.int8),
        config,
        predictor.plans_manager.foreground_intensity_properties_per_channel,
    )[0]

    patch = tuple(config.patch_size)
    missing = [max(0, p - s) for p, s in zip(patch, shape)]
    pad = [(m // 2, m - m // 2) for m in missing]
    data = np.pad(data, pad)
    image = np.pad(image, pad, constant_values=-1000)
    full = data.shape

    keep = [c["channel"] for c in model["classes"] if c["id"] in request["classes"]]
    channels = predictor.label_manager.num_segmentation_heads
    steps = compute_steps_for_sliding_window(full, patch, request["step"])
    gaussian = compute_gaussian(patch, sigma_scale=1.0 / 8, value_scaling_factor=10, device=torch.device("cpu"))
    gaussian = gaussian.float()

    work = Path(request["output"] + ".part")
    result = np.memmap(work, dtype=np.uint8, mode="w+", shape=(len(keep), *full))
    logits = torch.zeros((channels, patch[0], *full[1:]))
    weight = torch.zeros((patch[0], *full[1:]))
    air = torch.zeros((channels, 1, 1, 1))
    air[0] = 12.0
    total = len(steps[0]) * len(steps[1]) * len(steps[2])
    done = skipped = 0
    # Half precision halves the time where the processor supports it.
    fast = device.type == "cuda" or (
        request["half"] and "AVX512" in torch.backends.cpu.get_cpu_capability()
    )
    half = torch.autocast(device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)

    with torch.inference_mode(), half if fast else contextlib.nullcontext():
        for index, z in enumerate(steps[0]):
            for y in steps[1]:
                for x in steps[2]:
                    at = (slice(z, z + patch[0]), slice(y, y + patch[1]), slice(x, x + patch[2]))
                    here = (slice(None), slice(None), at[1], at[2])
                    if image[at].max() < empty_above:
                        logits[here] += air * gaussian
                        skipped += 1
                    else:
                        block = torch.from_numpy(data[at]).to(device)[None, None]
                        logits[here] += network(block)[0].float().cpu() * gaussian
                    weight[here[1:]] += gaussian
                    done += 1
                    if done % 10 == 0 or done == total:
                        log(f"block {done}/{total}")
            following = steps[0][index + 1] if index + 1 < len(steps[0]) else full[0]
            ready = min(following - z, patch[0])
            finished = logits[:, :ready] / weight[:ready]
            finished = F.log_softmax(finished, dim=0)[keep]
            finished = finished - torch.log(-torch.expm1(finished.clamp(max=-1e-6)))
            scaled = (finished + LOG_ODDS_RANGE) * (255 / (2 * LOG_ODDS_RANGE))
            result[:, z : z + ready] = scaled.round().clamp(0, 255).byte().numpy()
            if ready < patch[0]:
                logits[:, :-ready] = logits[:, ready:].clone()
                weight[:-ready] = weight[ready:].clone()
                logits[:, -ready:] = 0
                weight[-ready:] = 0

    # Store every class only inside the box where it is possible at all.
    result = result[(slice(None), *(slice(b, b + s) for (b, _), s in zip(pad, shape)))]
    limit = round((ABSENT + LOG_ODDS_RANGE) * 255 / (2 * LOG_ODDS_RANGE))
    classes, offset = [], 0
    names = {c["channel"]: c for c in model["classes"]}
    with open(request["output"], "wb") as file:
        for row, channel in enumerate(keep):
            values = result[row]
            planes = [np.flatnonzero((values > limit).any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
            if not len(planes[0]):
                continue
            low = [int(p[0]) for p in planes]
            size = [int(p[-1]) + 1 - int(p[0]) for p in planes]
            box = tuple(slice(a, a + s) for a, s in zip(low, size))
            np.ascontiguousarray(values[box]).tofile(file)
            classes.append({
                "id": names[channel]["id"],
                "name": names[channel]["name"],
                "offset": offset,
                "low": low[::-1],
                "size": size[::-1],
            })
            offset += size[0] * size[1] * size[2]
    del result
    work.unlink()
    return {
        "classes": classes,
        "blocks": total,
        "air_blocks": skipped,
        "device": device.type,
        "half_precision": bool(fast),
        "weights_sha256": [
            checksum(folder / f"fold_{fold}" / "checkpoint_final.pth") for fold in (model["folds"] or [0])
        ],
    }


def main():
    command, *rest = sys.argv[1:]
    if command == "tasks":
        result = {"tasks": [name for name in TASK_CONFIGS if not name.endswith("_test")]}
    elif command == "describe":
        result = {"tasks": [describe(name) for name in rest]}
    elif command == "fetch":
        result = fetch(rest)
    elif command == "newest":
        result = newest()
    elif command == "predict":
        result = predict(json.loads(Path(rest[0]).read_text()))
    elif command == "version":
        result = {name: importlib.metadata.version(name) for name in ("totalsegmentator", "nnunetv2", "torch")}
        result["cuda"] = torch.cuda.is_available()
    else:
        raise SystemExit(f"unknown command {command!r}")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
