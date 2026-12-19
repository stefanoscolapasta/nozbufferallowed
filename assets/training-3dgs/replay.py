"""Replay the current 8x8 backward paths over one frozen forward pass per view.

Run in a perf-gs checkout with its normal Python environment, Mip-NeRF 360
Stump and an exported Stump PLY. Provide --ply if the snapshot lives elsewhere.
All times are Vulkan GPU timestamp intervals. No optimizer updates are run.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from _pipeline_testkit import TestPipeline
from trainer.backend.compute.device import create_device
from trainer.backend.compute.execution import TILE_WIDTH, TILE_HEIGHT
from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.compute.timing import StepTimer
from trainer.backend.render.backward import RasterBackward
from trainer.config.config import RasterConfig, LossConfig
from trainer.data.colmap import load_colmap, load_colmap_image
from trainer.data.ply import load_ply

OUT = Path(__file__).resolve().parent
WARMUP, REPEATS = 12, 36
VIEWS = (0, 40, 80)


def variant(p, per_splat):
    b = p.buffers
    return RasterBackward(
        p.commands, p.kernels, rasterizer=p.rasterizer, primitive=b.primitive,
        raster=b.raster, backward=b.backward, gradients=b.gradients,
        image_gradient=b.loss.image_gradient, tracking=b.densification, sh=b.sh,
        scan=p.scan, capacity=p.max_splats, max_sort_pairs=p.max_sort_pairs,
        per_splat=per_splat, per_bucket=False)


def comparisons(a, b):
    # Compare all 14 raw parameter gradients, before Adam or regularization.
    def dot(x, y):
        return sum(float(np.einsum("i,i->", x[k], y[k])) for k in x)
    aa, bb, ab = dot(a, a), dot(b, b), dot(a, b)
    assert aa > 0 and bb > 0 and np.isfinite(aa + bb + ab)
    cosine = float(ab / np.sqrt(aa * bb))
    return {"cosine": cosine,
            "relative_l2": float(np.sqrt(max(0., aa + bb - 2 * ab) / aa)),
            "exact": all(np.array_equal(a[k], b[k]) for k in a)}


def time_pass(p, timer, path):
    p.backward = path
    timer.begin_step()
    with p.commands.recording("replay"):
        p.optimizer.zero_grad()
        p.run_backward()
    p.device.wait_for_idle()
    markers = timer.read().markers_ms
    assert markers["rasterize_backward"] > 0
    return markers


def stats(xs):
    return dict(zip(("min", "p10", "median", "p90", "max"),
                    map(float, np.percentile(xs, [0, 10, 50, 90, 100]))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ply", type=Path, default=ROOT / "outputs/project_page_realtime_77b3cee/stump/stump.ply")
    ap.add_argument("--scene", type=Path, default=ROOT / "datasets/360_v2/stump")
    args = ap.parse_args()
    data = load_colmap(args.scene, downsample=4)
    assert data.image_dir.name == "images_4"
    assert [x.image_name for x in data.images] == sorted(x.image_name for x in data.images)
    w, h = data.images[0].camera.image_size
    snapshot = load_ply(args.ply)
    state = {k: snapshot[k] for k in ("means", "log_scales", "rot_quats", "opacities", "color_logits")}
    del snapshot
    n = len(state["means"])
    device = create_device(backend="vulkan")
    print("Loaded", n, "splats on", device.info.adapter_name, w, h, flush=True)
    p = TestPipeline(device=device, width=w, height=h, max_splats=n, initial_state=state,
                     raster_config=RasterConfig(mip_enabled=False),
                     loss_config=LossConfig(ssim_weight=0.2, alpha_weight=0.0))
    del state
    assert p.active_sh_degree == 0 and p.buffers.sh is None and not p.raster_config.mip_enabled
    assert n == p.primitives.count()
    variants = {"pixel": variant(p, False), "tile": variant(p, True), "flat": p.backward}
    assert p.backward.per_bucket
    orders = list(itertools.permutations(variants))
    timer = StepTimer(device)
    with args.ply.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    summary = {"gpu": device.info.adapter_name, "backend": device.info.api_name,
               "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                  "--format=csv,noheader"], text=True).strip(),
               "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slangpy": version("slangpy"), "ply": args.ply.name, "ply_sha256": digest,
               "fixed_point": fixed_point_format(device).buffer_dtype,
               "scene": "Stump", "images": data.image_dir.name, "width": w, "height": h,
               "splats": n, "pair_capacity": p.max_sort_pairs, "tile": [TILE_WIDTH, TILE_HEIGHT],
               "sh_degree": 0, "mip": False, "ssim_weight": 0.2, "pixel_fraction": 1.,
               "warmups_per_variant_per_view": WARMUP, "repetitions_per_variant_per_view": REPEATS,
               "metric_ms": "rasterize_backward, inclusive of projection and live bucket compaction where applicable",
               "views": []}
    with (OUT / "replay.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image", "phase", "round", "position", "variant",
                         "rasterize_backward_ms", "projection_backward_ms", "live_bucket_compaction_ms"])
        for idx in VIEWS:
            entry = data.images[idx]
            p.commands.timer = None
            p.targets.set_image(load_colmap_image(entry, data.image_dir, w, h))
            p.forward_and_loss(entry.camera)
            device.wait_for_idle()
            counts, processed, nx, ny = p.read_bin_debug()
            emitted = int(p.buffers.raster.tile_count_per_gaussian.to_numpy().view(np.uint32).sum())
            assert emitted == int(counts.sum()) and 0 < emitted < p.max_sort_pairs, (emitted, int(counts.sum()))
            assert counts.size == nx * ny
            padded = np.pad(processed, ((0, ny*TILE_HEIGHT-h), (0, nx*TILE_WIDTH-w)))
            max_visited = padded.reshape(ny, TILE_HEIGHT, nx, TILE_WIDTH).max(axis=(1, 3)).ravel()
            assert np.all(max_visited <= counts.ravel())
            v = {"index": idx, "image": entry.image_name, "pair_count": emitted,
                 "tiles": [nx, ny], "tile_lengths": stats(counts), "max_visited": stats(max_visited),
                 "live_buckets": int(((max_visited + 31) // 32).sum())}
            print("Measuring", v, flush=True)
            times = {name: [] for name in variants}
            parts = {name: {} for name in variants}
            grads = {}
            p.commands.timer = timer
            for phase, rounds in (("warmup", WARMUP), ("measurement", REPEATS)):
                for j in range(rounds):
                    for pos, key in enumerate(orders[j % len(orders)]):
                        markers = time_pass(p, timer, variants[key])
                        ms = markers["rasterize_backward"]
                        writer.writerow([idx, entry.image_name, phase, j, pos, key, ms,
                                         markers.get("projection_backward", ""),
                                         markers.get("live_bucket_compaction", "")])
                        if phase == "measurement":
                            times[key].append(ms)
                            for label in ("projection_backward", "live_bucket_compaction"):
                                if label in markers:
                                    parts[key].setdefault(label, []).append(markers[label])
                        if phase == "warmup" and j == 0:
                            grads[key] = p.read_gradients()
                f.flush()
            v["rasterize_backward_ms"] = {k: stats(xs) for k, xs in times.items()}
            v["nested_medians_ms"] = {k: {label: float(np.median(xs)) for label, xs in nested.items()}
                                      for k, nested in parts.items()}
            v["gradient_agreement"] = {k+"_"+l: comparisons(grads[k], grads[l])
                                       for k, l in itertools.combinations(variants, 2)}
            del grads
            print(json.dumps(v, indent=2), flush=True)
            summary["views"].append(v)
            (OUT / "replay.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    p.commands.timer = None
    device.wait_for_idle()


if __name__ == "__main__":
    main()
