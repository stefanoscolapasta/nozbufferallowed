"""Prepare an isolated dense 16x16 Stump replay, without running the GPU.

From the perf-gs checkout root, run this script beside replay.py, then run
the generated tiles16/replay.py from that same checkout root. Inputs and
the benchmark protocol stay the same. Only the two sets of tile constants
change in the copied trainer and shaders.
"""
from pathlib import Path
import shutil

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
OUT = HERE / "tiles16"
if OUT.resolve().parent != HERE or OUT.is_symlink():
    raise RuntimeError("Expected tiles16 to be a local directory beside this script")

for tree, pattern in (("src/trainer", "*.py"), ("shaders", "*.slang"), ("tests", "_pipeline_testkit.py")):
    for src in (ROOT / tree).rglob(pattern):
        dst = OUT / src.relative_to(ROOT)
        if not dst.resolve().is_relative_to(OUT):
            raise RuntimeError(f"Unsafe destination: {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

for rel in ("src/trainer/backend/compute/execution.py", "shaders/common/execution.slang"):
    path = OUT / rel
    data = path.read_bytes()
    for name, old, new in (("TILE_WIDTH", 8, 16), ("TILE_HEIGHT", 8, 16), ("TILE_AREA", 64, 256)):
        needle = f"{name} = {old}".encode()
        assert data.count(needle) == 1, (rel, needle)
        data = data.replace(needle, f"{name} = {new}".encode())
    path.write_bytes(data)

script = (HERE / "replay.py").read_text(encoding="utf-8")
script = script.replace("8x8 backward", "16x16 backward")
imports = 'sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]'
guard = "    assert p.backward.per_bucket"
assert script.count(imports) == script.count(guard) == 1
local_imports = '''LOCAL = Path(__file__).resolve().parent
sys.path[:0] = [str(LOCAL / "src"), str(LOCAL / "tests")]
from trainer.backend.compute.device import SHADERS_DIR
from trainer.backend.compute.execution import TILE_AREA
assert SHADERS_DIR.resolve() == LOCAL / "shaders" and TILE_AREA == 256'''
script = script.replace(imports, local_imports)
# The flat shader's two lens gains per lane assume 64 pixels, but they
# are identically 1 with this lens. The dense path never reads a packed
# STBN table, whose 8-bit count cannot encode 256 selected pixels.
script = script.replace(guard, guard + '''
    assert TILE_WIDTH == TILE_HEIGHT == 16
    assert p.rasterizer.natural_vignetting == 0.0
    assert not p.stbn_config.enabled and not p.stbn_config.backward_compacted
    assert p.stbn.step_kwargs(None)["stbn_tile_pixels"] == 256''')
target = OUT / "replay.py"
assert target.resolve().parent == OUT
compile(script, str(target), "exec")
target.write_text(script, encoding="utf-8")
print(f"Prepared {target}. Run from {ROOT}.")
if (HERE / "live_replay.py").is_file():
    script = (HERE / "live_replay.py").read_text(encoding="utf-8")
    paths = '    paths = [("A_per_pixel"'
    assert script.count(imports) == script.count(paths) == 1
    script = script.replace(imports, local_imports).replace(paths, '''
    assert p.rasterizer.natural_vignetting == 0 and not p.stbn_config.enabled and not p.stbn_config.backward_compacted
''' + paths)
    target = OUT / "live_replay.py"
    assert target.resolve().parent == OUT
    compile(script, str(target), "exec")
    target.write_text(script, encoding="utf-8")
    print(f"Prepared {target}. Run from {ROOT}.")
