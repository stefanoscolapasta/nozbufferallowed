"""Read saved Nsight GPU Traces locally. No capture, replay, or networking.

Requires Python 3.10+ and Nsight Graphics 2026.4.1 on Windows. By default, use
the two adjacent Bonsai traces and write nsight-bonsai-dispatches.csv. Examples:

  python trace_dispatches.py --trace new.ngfx-gputrace --list-markers
  python trace_dispatches.py --trace new.ngfx-gputrace --marker rasterize_backward --output new.csv
  python trace_dispatches.py --trace new.ngfx-gputrace --all-dispatches --min-us 100 --output all.csv

Each row covers one dispatch's GPU timestamps. For the Bonsai traces the longest
dispatch in each rasterize_backward marker is the blend backward pass, excluding
projection and, on July 20, bucket compaction. Check action names and timestamps
before reusing that selection on other captures. Grouped actions are identified
by batch_count. The register estimate uses the active compute warps and register
allocation over the same time range. It requires one isolated compute kernel,
no overlapping work, and the correct hardware warp limit. It includes register
allocation granularity and cannot measure the shader compiler's register count.
"""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import subprocess


HERE = Path(__file__).resolve().parent
NGFX = Path(r"C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.1"
            r"\host\windows-desktop-nomad-x64\ngfx-mcp.exe")
META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientInfo": {"name": "offline-trace-reader", "version": "1.0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}


class Reader:
    def __init__(self, exe):
        self.proc = subprocess.Popen(
            [str(exe), "--profile", "native", "--transport", "stdio",
             "--tool-discovery", "flat-detailed"],
            cwd=exe.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.serial = 0
        self.request("server/discover")

    def request(self, method, **args):
        self.serial += 1
        request = {"jsonrpc": "2.0", "id": self.serial, "method": method,
                   "params": {"_meta": META, **args}}
        self.proc.stdin.write((json.dumps(request) + "\n").encode())
        self.proc.stdin.flush()
        while line := self.proc.stdout.readline():
            response = json.loads(line)
            if response.get("id") != self.serial:
                continue
            if "error" in response:
                raise RuntimeError(response["error"])
            return response["result"]
        raise RuntimeError(f"Nsight disconnected, process status {self.proc.poll()}")

    def call(self, name, **args):
        result = self.request("tools/call", name="gpu_trace." + name, arguments=args)
        if result.get("isError"):
            raise RuntimeError(result.get("content", result))
        if "structuredContent" in result:
            return result["structuredContent"]
        return json.loads(result["content"][0]["text"])

    def records(self, name, **args):
        offset = 0
        while True:
            page = self.call("get_" + name, offset=offset, limit=500, **args)
            yield from page["records"]
            offset += len(page["records"])
            if offset >= page["total"] or not page["records"]:
                return

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def inspect(reader, path, opts):
    result = reader.call("open_trace", path=str(path.resolve()))
    trace_id = result["trace_id"]
    try:
        device = result["trace_info"]["main_device_index"]
        which = dict(device_index=device, queue_index=opts.queue)

        def records(name, query, **kwargs):
            return reader.records(name, trace_id=trace_id, query=query, **kwargs)

        tables = {t["table_name"]: t["table_index"] for t in records("trace_info", "info_tables")}
        gpu = {}
        if "GPU" in tables:
            gpu = {r["name"]: r["value"] for r in
                   records("trace_info", "info_table_entries", table_index=tables["GPU"])}
        chip = gpu.get("Chip Name", "")
        max_warps = opts.max_warps or {"GA102": 48, "AD102": 48}.get(chip)
        catalog = {m["name"]: m for m in records("metric_catalog", "metrics")}
        markers = list(records("timeline_events", "markers", **which, hierarchy_kind="main"))
        if opts.list_markers:
            print(path.name, gpu.get("Device Name", ""), f"queue {opts.queue}")
            for name, count in Counter(m["name"] for m in markers).items():
                print(f"{count:5}  {name}")
            print("Counters:", ", ".join(catalog))
            return []
        frames = list(records("timeline_structure", "frames"))
        frame_starts = [f["time_range"]["start_ns"] for f in frames]

        def selected_actions():
            if opts.all_dispatches:
                for action in records("timeline_events", "queue_ranges", **which):
                    if action["type"] == "dispatch":
                        yield {}, action
                return
            for marker in markers:
                if marker["name"] != opts.marker:
                    continue
                selector = dict(type="marker", **which, hierarchy_kind="main",
                                marker_index=marker["marker_index"])
                actions = records("timeline_events", "queue_ranges", **which, range_selector=selector)
                dispatches = [a for a in actions if a["type"] == "dispatch"]
                if dispatches:
                    yield marker, max(dispatches, key=lambda a: a["time_range"]["duration_ns"])

        rows = []
        for marker, action in selected_actions():
            t = action["time_range"]
            if not t["duration_ns"] or t["duration_ns"] < opts.min_us * 1000:
                continue
            selector = dict(type="time_range", start_ns=t["start_ns"], end_ns=t["end_ns"])

            def value(name, subname=None):
                counter = catalog.get(name)
                if not counter:
                    return None
                sub = next((s for s in counter["sub_metrics"] if s["has_samples"]
                            and (not subname or s["name"] == subname)), None)
                if not sub:
                    return None
                return reader.call("get_metric_data", query="value", trace_id=trace_id,
                                   metric_index=counter["metric_index"], range_selector=selector,
                                   sub_metric_index=sub["sub_metric_index"]).get("value")

            warps_pct = value("Compute Warps")
            reg_sync = value("CS Register Allocation (Sync)", "Avg Registers per SM")
            reg_async = value("CS Register Allocation (Async)", "Avg Registers per SM")
            registers = None if reg_sync is None or reg_async is None else reg_sync + reg_async
            estimate = None
            if max_warps and registers and warps_pct and action.get("batch_count") == 1:
                estimate = registers / (32 * max_warps * warps_pct / 100)
            index = bisect_right(frame_starts, t["start_ns"]) - 1
            row = dict(trace=path.stem, gpu=gpu.get("Device Name", ""), chip=chip,
                       frame_index=frames[index]["frame_index"] if index >= 0 else None,
                       queue_index=opts.queue, marker=marker.get("name"),
                       marker_index=marker.get("marker_index"), action=action["name"],
                       action_index=action["action_index"], batch_count=action.get("batch_count"),
                       start_ns=t["start_ns"], end_ns=t["end_ns"], duration_ms=t["duration_ns"]/1e6,
                       avg_registers_per_sm=registers, cs_register_file_sync_pct=value("CS Register Allocation (Sync)", "Occupancy %"),
                       cs_register_file_async_pct=value("CS Register Allocation (Async)", "Occupancy %"),
                       compute_warps_pct=warps_pct, max_warps_per_sm=max_warps,
                       estimated_allocated_registers_per_resident_thread=estimate,
                       sm_throughput_pct=value("SM Throughput"), vram_throughput_pct=value("VRAM Throughput"),
                       shared_memory_sync_pct=value("Shared Memory Allocated (Sync)", "Throughput %"))
            rows.append({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
        if not rows:
            raise ValueError(f"No matching dispatches in {path.name}. Try --list-markers or --all-dispatches.")
        print(path.name, len(rows), "dispatches")
        for key in list(rows[0])[12:]:
            values = [r[key] for r in rows if r[key] is not None]
            if values:
                print(f"  median {key} = {statistics.median(values):.6f}")
        return rows
    finally:
        reader.call("close_trace", trace_id=trace_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", action="append", type=Path)
    parser.add_argument("--ngfx", type=Path, default=NGFX)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--list-markers", action="store_true")
    parser.add_argument("--queue", type=int, default=0)
    parser.add_argument("--max-warps", type=int, help="Maximum resident warps per SM for this GPU")
    parser.add_argument("--min-us", type=float, default=0)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all-dispatches", action="store_true")
    selection.add_argument("--marker", default="rasterize_backward")
    opts = parser.parse_args()
    if opts.trace and not opts.output and not opts.list_markers:
        parser.error("Pass --output for custom traces, or use --list-markers.")
    paths = opts.trace or [HERE / f"bonsai-{d}.ngfx-gputrace" for d in ("17", "20")]
    output = opts.output or HERE / "nsight-bonsai-dispatches.csv"
    if output.suffix.lower() != ".csv":
        parser.error("Output must be a CSV.")
    reader = Reader(opts.ngfx.resolve())
    try:
        rows = [row for path in paths for row in inspect(reader, path, opts)]
    finally:
        reader.close()
    if rows:
        with output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
