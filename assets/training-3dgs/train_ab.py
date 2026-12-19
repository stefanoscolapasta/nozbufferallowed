"""Stump ablations in two blocks, using normal Ultrafast trainer reports.
Run from a perf-gs root with Stump prepared. No source files are modified.
"""
import sys
import argparse
from pathlib import Path
import subprocess
from datetime import datetime

root = Path.cwd()
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--one", choices=("tile", "flat", "dense", "unculled"))
    p.add_argument("--block", choices=("backward", "sampling", "all"), default="all")
    p.add_argument("--name", default="stump_ab_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = p.parse_args()
    if not args.one:
        runs = []
        if args.block in ("backward", "all"):
            runs += ["flat", "tile", "tile", "flat"]
        if args.block in ("sampling", "all"):
            runs += ["unculled", "dense", "dense", "unculled"]
        for j, key in enumerate(runs, 1):
            name = f"{args.name}_{j}_{key}"
            print(name, flush=True)
            subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                            "--one", key, "--name", name], check=True)
    else:
        sys.path.insert(0, str(root / "src"))
        from trainer.backend.render.pipeline import TrainingPipeline
        from trainer.frontend.app import main
        original = TrainingPipeline.__init__
        def configure(self, *pos, **kw):
            kw["use_flat_bucket_backward"] = args.one != "tile"
            original(self, *pos, **kw)
            assert self.backward.per_splat and self.backward.per_bucket == kw["use_flat_bucket_backward"]
            assert self.raster_config.cluster_cull == (args.one != "unculled")
            print("[A/B] use_flat_bucket_backward", self.backward.per_bucket, flush=True)
        TrainingPipeline.__init__ = configure
        assert not (root / "outputs/train" / args.name).exists()
        sys.argv = ["trainer.frontend.app", "--scene", "datasets/360_v2/stump",
                    "--preset", "ultrafast", "--iters", "3000", "--downsample", "4",
                    "--seed", "42", "--backend", "vulkan", "--no-viewer", "--evaluation",
                    "--final-test-psnr", "--log-every", "0", "--eval-every", "0",
                    "--preview-every", "0", "--no-write-ground-truths", "--run-report",
                    "--run-name", args.name]
        if args.one in ("dense", "unculled"):
            sys.argv.extend(["--stbn-pixel-fraction", "1.0"])
        if args.one == "unculled":
            sys.argv.append("--no-cluster-cull")
        main()
