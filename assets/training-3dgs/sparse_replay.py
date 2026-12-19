"""Replay three backward paths over one masked loss on a frozen Stump view.

Run in a perf-gs checkout with its normal Python environment, Mip-NeRF 360
Stump and an exported Stump PLY. Provide --ply if the snapshot lives elsewhere.
Requires the NVIDIA STBN scalar tile used by perf-gs (scripts/data/download_stbn.py).
All three paths receive the exact same image-gradient texture, including the
flat full-loop control. Both flat variants compact live buckets using the same
mask. Only the compact pixel loops use STBN_ENABLED. Times are Vulkan GPU
timestamp intervals, excluding the loss. No optimizer updates are run.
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
from trainer.backend.compute.device import create_device, create_slang_session
from trainer.backend.compute.execution import TILE_WIDTH, TILE_HEIGHT, TILE_AREA
from trainer.backend.compute.fixed_point import fixed_point_format
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.timing import StepTimer
from trainer.backend.render.backward import RasterBackward
from trainer.backend.render import stbn_table
from trainer.config.config import (RasterConfig, LossConfig, StbnConfig,
                                   StbnVariables, IterationContextualVariables)
from trainer.data.colmap import load_colmap, load_colmap_image
from trainer.data.ply import load_ply

OUT = Path(__file__).resolve().parent
WARMUP, REPEATS = 60, 120
VIEWS = (0, 40, 80)
SLICE, BUDGET = 0, 16
STBN = StbnVariables(slice_index=SLICE, pixels_per_tile=BUDGET)


def compact_variant(p, kernels, per_bucket):
    b = p.buffers
    return RasterBackward(
        p.commands, kernels, rasterizer=p.rasterizer, primitive=b.primitive,
        raster=b.raster, backward=b.backward, gradients=b.gradients,
        image_gradient=b.loss.image_gradient, tracking=b.densification, sh=b.sh,
        scan=p.scan, capacity=p.max_splats, max_sort_pairs=p.max_sort_pairs,
        per_splat=True, per_bucket=per_bucket, stbn_compacted=True)


def expected_mask(w, h):
    assert (TILE_WIDTH, TILE_HEIGHT, TILE_AREA) == (8, 8, 64)
    spec = stbn_table.StbnSpec(source="nvidia", select_mode="global", fraction=BUDGET/TILE_AREA)
    selected = stbn_table.selected_volume(spec, BUDGET)[SLICE]
    assert int(selected.sum()) == spec.selected_per_slice
    tile_counts = selected.reshape(spec.height // 8, 8, spec.width // 8, 8).sum(axis=(1, 3))
    print("STBN pixels per complete mask tile", int(tile_counts.min()), "to", int(tile_counts.max()))
    mask = selected[np.arange(h)[:, None] % spec.height, np.arange(w)[None, :] % spec.width]
    return mask, [int(tile_counts.min()), int(tile_counts.max())]


def mask_loss(p, mask):
    # Re-run only the loss on the frozen render. All three paths below share
    # this single masked texture, and no path recomputes the loss.
    texture = p.buffers.loss.image_gradient
    dense = texture.to_numpy().copy()
    with p.commands.recording("masked_loss"):
        p.record_loss(IterationContextualVariables(hardness_value=1.0, sh_degree=0,
                                                   contextual_stbn=STBN))
    p.device.wait_for_idle()
    sparse = texture.to_numpy()
    assert np.isfinite(sparse).all() and not sparse[~mask].any() and sparse[mask].any()
    expected = dense[mask] * (TILE_AREA / BUDGET)
    np.testing.assert_allclose(sparse[mask], expected, rtol=1e-5, atol=1e-6)
    return float(np.abs(sparse[mask] - expected).max())


def comparisons(a, b):
    # Compare all 14 raw parameter gradients, before Adam or regularization.
    def dot(x, y):
        return sum(float(np.einsum("i,i->", x[k], y[k])) for k in x)
    aa, bb, ab = dot(a, a), dot(b, b), dot(a, b)
    assert aa > 0 and bb > 0 and np.isfinite(aa + bb + ab)
    cosine = float(ab / np.sqrt(aa * bb))
    assert len(a) == len(b) == 14
    # Match the per-component acceptance test in tests/test_stbn_gradients.py.
    for k in a:
        error = float(np.max(np.abs(a[k] - b[k])))
        assert error <= max(1e-4, 0.02 * np.max(np.abs(a[k]))), (k, error)
    return {"cosine": cosine,
            "relative_l2": float(np.sqrt(max(0., aa + bb - 2 * ab) / aa)),
            "exact": all(np.array_equal(a[k], b[k]) for k in a)}


def time_pass(p, timer, path):
    p.backward = path
    timer.begin_step()
    with p.commands.recording("replay"):
        p.optimizer.zero_grad()
        p.run_backward(stbn=STBN)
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
    mask, mask_range = expected_mask(w, h)
    snapshot = load_ply(args.ply)
    state = {k: snapshot[k] for k in ("means", "log_scales", "rot_quats", "opacities", "color_logits")}
    del snapshot
    n = len(state["means"])
    device = create_device(backend="vulkan")
    print("Loaded", n, "splats on", device.info.adapter_name, w, h, flush=True)
    p = TestPipeline(device=device, width=w, height=h, max_splats=n, initial_state=state,
                     raster_config=RasterConfig(mip_enabled=False),
                     stbn_config=StbnConfig(source="nvidia", pixel_fraction=BUDGET/TILE_AREA,
                                            select_mode="global", backward_compacted=False),
                     loss_config=LossConfig(ssim_weight=0.2, alpha_weight=0.0))
    del state
    assert p.active_sh_degree == 0 and p.buffers.sh is None and not p.raster_config.mip_enabled
    assert n == p.primitives.count()
    compact_session = create_slang_session(device, {"STBN_ENABLED": "1"})
    compact_kernels = KernelLibrary(device, compact_session)
    variants = {"flat_full": p.backward,
                "tile_compact": compact_variant(p, compact_kernels, False),
                "flat_compact": compact_variant(p, compact_kernels, True)}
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
               "sh_degree": 0, "mip": False, "ssim_weight": 0.2, "pixel_fraction": BUDGET/TILE_AREA,
               "mask_source": "NVIDIA STBN global", "slice": SLICE,
               "selected_pixels": int(mask.sum()), "total_pixels": int(mask.size),
               "complete_mask_tile_count_range": mask_range, "selected_weight": TILE_AREA/BUDGET,
               "variants": {"flat_full": "masked flat with full pixel loop",
                            "tile_compact": "masked per-tile with compact pixel loop",
                            "flat_compact": "masked flat with compact pixel loop"},
               "warmups_per_variant_per_view": WARMUP, "repetitions_per_variant_per_view": REPEATS,
               "metric_ms": "rasterize_backward, inclusive of projection and live bucket compaction where applicable",
               "views": []}
    with (OUT / "sparse.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image", "phase", "round", "position", "variant",
                         "rasterize_backward_ms", "projection_backward_ms", "live_bucket_compaction_ms"])
        for idx in VIEWS:
            entry = data.images[idx]
            p.commands.timer = None
            p.targets.set_image(load_colmap_image(entry, data.image_dir, w, h))
            p.forward_and_loss(entry.camera)
            device.wait_for_idle()
            mask_error = mask_loss(p, mask)
            counts, processed, nx, ny = p.read_bin_debug()
            emitted = int(p.buffers.raster.tile_count_per_gaussian.to_numpy().view(np.uint32).sum())
            assert emitted == int(counts.sum()) and 0 < emitted < p.max_sort_pairs, (emitted, int(counts.sum()))
            assert counts.size == nx * ny
            padded = np.pad(processed, ((0, ny*TILE_HEIGHT-h), (0, nx*TILE_WIDTH-w)))
            max_visited = padded.reshape(ny, TILE_HEIGHT, nx, TILE_WIDTH).max(axis=(1, 3)).ravel()
            assert np.all(max_visited <= counts.ravel())
            masked = np.pad(np.where(mask, processed, 0), ((0, ny*TILE_HEIGHT-h), (0, nx*TILE_WIDTH-w)))
            masked_max = masked.reshape(ny, TILE_HEIGHT, nx, TILE_WIDTH).max(axis=(1, 3)).ravel()
            expected_live = int(((masked_max + 31) // 32).sum())
            v = {"index": idx, "image": entry.image_name, "pair_count": emitted,
                 "tiles": [nx, ny], "tile_lengths": stats(counts), "max_visited": stats(max_visited),
                 "dense_live_buckets": int(((max_visited + 31) // 32).sum()),
                 "masked_live_buckets": expected_live, "selected_max_abs_weight_error": mask_error}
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
                            if variants[key].per_bucket:
                                live = p.buffers.backward.live_bucket_total.to_numpy().view(np.uint32)
                                assert int(live.ravel()[0]) == expected_live, (key, live, expected_live)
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
            (OUT / "sparse.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    p.commands.timer = None
    device.wait_for_idle()


if __name__ == "__main__":
    main()

