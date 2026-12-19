"""Present the three frozen Stump backward paths in every Nsight Graphics frame.

Run under ngfx from the perf-gs root with the same PLY and images as replay.py.
Start collecting after 20 presents to exclude initial kernel compilation.
Compare the nested rasterize_backward ranges. The resets, bookkeeping and
the present blit are outside those ranges. This script makes no optimizer steps.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from _pipeline_testkit import TestPipeline
from trainer.backend.compute.device import create_device
from trainer.backend.render.backward import RasterBackward
from trainer.config.config import LossConfig, RasterConfig
from trainer.data.colmap import load_colmap, load_colmap_image
from trainer.data.ply import load_ply
from trainer.frontend.profiling.profiler import Profiler


def variant(p, per_splat):
    b = p.buffers
    return RasterBackward(
        p.commands, p.kernels, rasterizer=p.rasterizer, primitive=b.primitive,
        raster=b.raster, backward=b.backward, gradients=b.gradients,
        image_gradient=b.loss.image_gradient, tracking=b.densification, sh=b.sh,
        scan=p.scan, capacity=p.max_splats, max_sort_pairs=p.max_sort_pairs,
        per_splat=per_splat, per_bucket=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", "--capture-frames", type=int, default=240)
    parser.add_argument("--ply", type=Path, default=ROOT / "outputs/project_page_realtime_77b3cee/stump/stump.ply")
    parser.add_argument("--scene", type=Path, default=ROOT / "datasets/360_v2/stump")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shader-debug", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    data = load_colmap(args.scene, downsample=4)
    entry = data.images[0]
    w, h = entry.camera.image_size
    assert (data.image_dir.name, entry.image_name, w, h) == ("images_4", "_DSC9213.JPG", 1245, 825)
    snapshot = load_ply(args.ply)
    state = {k: snapshot[k] for k in ("means", "log_scales", "rot_quats", "opacities", "color_logits")}
    del snapshot
    n = len(state["means"])
    device = create_device(backend="vulkan", enable_debug=args.debug, shader_debug_info=args.shader_debug)
    print(f"[replay] {device.info.adapter_name}, {entry.image_name}, {w}x{h}, {n} splats", flush=True)
    p = TestPipeline(device=device, width=w, height=h, max_splats=n, initial_state=state,
                     raster_config=RasterConfig(mip_enabled=False),
                     loss_config=LossConfig(ssim_weight=0.2, alpha_weight=0.0))
    del state
    assert p.active_sh_degree == 0 and p.buffers.sh is None and p.backward.per_bucket
    paths = [("A_per_pixel", variant(p, False)), ("B_per_tile", variant(p, True)),
             ("C_flat_buckets", p.backward)]
    p.targets.set_image(load_colmap_image(entry, data.image_dir, w, h))
    p.forward_and_loss(entry.camera)
    device.wait_for_idle()
    counts, _, _, _ = p.read_bin_debug()
    emitted = int(p.buffers.raster.tile_count_per_gaussian.to_numpy().view(np.uint32).sum())
    assert 0 < emitted == int(counts.sum()) < p.max_sort_pairs
    print(f"[replay] {emitted} pairs, median list {np.median(counts)}, max {counts.max()}", flush=True)
    presenter = Profiler(args)
    presenter.open_window(p, w, h)
    shown = 0
    try:
        for _ in range(args.frames):
            if presenter.should_stop():
                break
            # One compute command buffer. Profiler fences its completion, then
            # blits the frozen rendered image and presents in its own submit.
            with p.commands.recording("Stump_replay"):
                for label, path in paths:
                    p.backward = path
                    with p.commands.marker_group("reset_" + label[0]):
                        p.optimizer.zero_grad()
                    with p.commands.marker_group(label):
                        p.run_backward()
            presenter.present_frame(p.last_submit_id)
            shown += 1
            if shown in (1, 20) or shown % 100 == 0:
                print(f"[replay] frame {shown}/{args.frames}", flush=True)
    finally:
        device.wait_for_idle()
        presenter.close()
    print(f"[replay] finished {shown} frames", flush=True)


if __name__ == "__main__":
    main()
