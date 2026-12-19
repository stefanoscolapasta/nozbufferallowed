"""Current-code GPU step experiment. Keep replay.py next to this file.

Run from the perf-gs checkout. Re-use Stump, the 3 cameras, dense SH0 paths
and variant order from replay.py. Each sample runs the unmodified train_step
on the same initial model. This is not total training time or historical code.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
from importlib.metadata import version

import replay as r
import numpy as np
import slangpy as spy
from trainer.config.config import AdamLRs

OUT = Path(__file__).resolve().parent
ZERO = AdamLRs(mean=0., scale=0., rot=0., opacity=0., color=0., sh_rest=0.)
SCOPES = ("whole_step", "forward", "loss", "backward", "rasterize_backward",
          "regularization", "adam")


class WholeStepTimer(r.StepTimer):
    """Add a single continuous query pair to the production marker boundaries."""

    def open(self, label, encoder):
        if label not in SCOPES:
            return -1
        if label == "forward":
            self.whole = super().open("whole_step", encoder)
            self.adam = None
        idx = super().open(label, encoder)
        if label == "adam":
            self.adam = idx
        return idx

    def close(self, idx, encoder):
        super().close(idx, encoder)
        if idx >= 0 and idx == self.adam:
            super().close(self.whole, encoder)


def measure(p, timer, original, path, camera):
    p.commands.timer = None
    p.backward = path
    # lr=0 by itself does not freeze the quaternion: Adam normalizes it.
    # Restore the original records and reset the optimizer outside the query.
    with p.commands.recording("untimed_restore"):
        p.commands.batch.encoder.copy_buffer(p.buffers.primitive.values.storage,
                                             0, original, 0, original.size)
        p.optimizer.clear_state()
        p.optimizer.zero_grad()
        p.densify_stats.clear()
    p.optimizer.reset()
    p.device.wait_for_idle()
    p.commands.timer = timer
    timer.begin_step()
    p.train_step(camera, lrs=ZERO)
    p.device.wait_for_idle()
    result = timer.read().markers_ms
    assert p.optimizer.step_count == 1
    assert result["whole_step"] >= result["backward"] >= result["rasterize_backward"] > 0.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, default=r.ROOT / "outputs/project_page_realtime_77b3cee/stump/stump.ply")
    parser.add_argument("--scene", type=Path, default=r.ROOT / "datasets/360_v2/stump")
    args = parser.parse_args()
    data = r.load_colmap(args.scene, downsample=4)
    assert data.image_dir.name == "images_4"
    assert [e.image_name for e in data.images] == sorted(e.image_name for e in data.images)
    w, h = data.images[0].camera.image_size
    snapshot = r.load_ply(args.ply)
    state = {k: snapshot[k] for k in ("means", "log_scales", "rot_quats", "opacities", "color_logits")}
    del snapshot
    n = len(state["means"])
    device = r.create_device(backend="vulkan")
    p = r.TestPipeline(device=device, width=w, height=h, max_splats=n, initial_state=state,
                       raster_config=r.RasterConfig(mip_enabled=False),
                       loss_config=r.LossConfig(ssim_weight=0.2, alpha_weight=0.0))
    del state
    assert p.active_sh_degree == 0 and p.buffers.sh is None and not p.raster_config.mip_enabled
    assert not p.stbn_config.enabled and p.rasterizer.natural_vignetting == 0.
    assert p.primitives.count() == n and p.backward.per_bucket and r.TILE_WIDTH == r.TILE_HEIGHT == 8
    source = p.buffers.primitive.values.storage
    original = device.create_buffer(size=source.size,
                                    usage=spy.BufferUsage.copy_source | spy.BufferUsage.copy_destination)
    with p.commands.recording("save_original"):
        p.commands.batch.encoder.copy_buffer(original, 0, source, 0, source.size)
    device.wait_for_idle()
    variants = {"pixel": r.variant(p, False), "tile": r.variant(p, True), "flat": p.backward}
    orders = list(itertools.permutations(variants))
    timer = WholeStepTimer(device)
    with args.ply.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    summary = {
        "gpu": device.info.adapter_name, "backend": device.info.api_name,
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                           "--format=csv,noheader"], text=True).strip(),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "slangpy": version("slangpy"), "ply": args.ply.name, "ply_sha256": digest,
        "fixed_point": r.fixed_point_format(device).buffer_dtype,
        "scene": "Stump", "images": data.image_dir.name, "width": w, "height": h,
        "splats": n, "pair_capacity": p.max_sort_pairs, "tile": [r.TILE_WIDTH, r.TILE_HEIGHT],
        "sh_degree": 0, "mip": False, "ssim_weight": 0.2, "pixel_fraction": 1.,
        "warmups_per_variant_per_view": r.WARMUP, "repetitions_per_variant_per_view": r.REPEATS,
        "metric_ms": "Continuous GPU interval from forward through Adam. Rasterize_backward is nested.",
        "controls": "Zero LR, no growth. Original splats and zero Adam state restored before each timed step. "
                    "GPU-resident image, same checkpoint-writing forward path for every variant.",
        "views": []}
    with (OUT / "step.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image", "phase", "round", "position", "variant",
                         *(k + "_ms" for k in SCOPES)])
        for idx in r.VIEWS:
            entry = data.images[idx]
            print("Measuring", idx, entry.image_name, flush=True)
            p.targets.set_image(r.load_colmap_image(entry, data.image_dir, w, h))
            samples = {name: [] for name in variants}
            image = None
            pairs = None
            for phase, rounds in (("warmup", r.WARMUP), ("measurement", r.REPEATS)):
                for j in range(rounds):
                    for pos, key in enumerate(orders[j % len(orders)]):
                        row = measure(p, timer, original, variants[key], entry.camera)
                        writer.writerow([idx, entry.image_name, phase, j, pos, key,
                                         *(row[k] for k in SCOPES)])
                        if phase == "measurement":
                            samples[key].append(row)
                        elif j == 0:
                            out = p.read_output_image()
                            assert np.isfinite(out).all()
                            if image is None:
                                image = out.copy()
                            assert np.array_equal(image, out), "forward differs between paths"
                            counts = p.read_bin_debug()[0]
                            emitted = int(p.buffers.raster.tile_count_per_gaussian.to_numpy().view(np.uint32).sum())
                            assert 0 < emitted == int(counts.sum()) < p.max_sort_pairs
                            assert pairs is None or pairs == emitted
                            pairs = emitted
                            for buffer in (*p.buffers.gradients.params.values(), *p.buffers.gradients.seeds.values()):
                                assert not buffer.to_numpy().view(np.uint8).any(), "gradient not reset"
                f.flush()
            assert p.primitives.count() == n
            view = {"index": idx, "image": entry.image_name, "pair_count": pairs,
                    "forward_matched_across_variants": True, "post_step_gradients_zero": True}
            for scope in SCOPES:
                view[scope + "_ms"] = {key: r.stats([x[scope] for x in rows])
                                      for key, rows in samples.items()}
            print(entry.image_name, view["whole_step_ms"], flush=True)
            summary["views"].append(view)
            (OUT / "step.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    p.commands.timer = None
    device.wait_for_idle()


if __name__ == "__main__":
    main()
