"""Compare two slimdeer builds and opt-in fast WebP on a folder of still WebPs.

python bench/webp_devices.py OLD_EXE NEW_EXE SOURCE_DIR NEW_RESULTS_DIR [--old-fast] [--batch-trials N]
Use --old-fast to compare a previous fast build with the new full and fast modes.
Check the new build's fast and full outputs and reports separately for each device.
Uses a new process for every trial. The first batch warms caches only.
"""
import argparse
import hashlib
import json
import re
import statistics
import subprocess
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_equal(rows, seen):
    def stable(report):
        return {k: stable(v) if isinstance(v, dict) else v for k, v in report.items()
                if k not in ("ms", "file_ms", "output")}

    for row in rows:
        if row["mode"] not in ("fast", "full"):
            continue
        for report in row["files"]:
            key = row["device"], report["input"]
            current = stable(report)  # includes the output SHA-256
            expected = seen.setdefault(key, current)
            if current != expected:
                fields = sorted(k for k in current.keys() | expected.keys()
                                if k not in current or k not in expected or current[k] != expected[k])
                raise RuntimeError(f"WebP mismatch for {key} at trial {row['trial']} ({row['mode']}): {fields}")


def run(exe, device, mode, dest, files, trial, batch):
    out = dest / f"{mode}-{device}"
    flags = ["--webp-fast"] if mode in ("fast", "old-fast") else []
    args = [exe, "-v", "--json", "--device", device, *flags, "-d", out, *files]
    start = time.perf_counter()
    process = subprocess.run(args, capture_output=True, encoding="utf-8", check=True)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    if (device == "gpu") != ("GPU processing on " in process.stderr):
        raise RuntimeError(process.stderr)
    times = re.findall(r", ([\d.]+) s\s*$", process.stderr, re.M)
    init = re.search(r"initialized in ([\d.]+) s", process.stderr)
    reports = [json.loads(line) for line in process.stdout.splitlines()]
    if len(reports) != len(times) or len(times) != len(files):
        raise RuntimeError(process.stderr)
    for path, seconds, report in zip(files, times, reports):
        output = out / path.name
        if Path(report["input"]) != path or output.stat().st_size != report["bytes"] or report["bytes"] > path.stat().st_size:
            raise RuntimeError(f"Unexpected report for {path}")
        report.update(file_ms=round(float(seconds) * 1000), sha256=digest(output))
    print(trial, mode, device, "batch" if batch else files[0].name, elapsed, flush=True)
    return dict(trial=trial, mode=mode, device=device, batch=batch, wall_ms=elapsed,
                init_ms=round(float(init[1]) * 1000) if init else None, files=reports)


def summarize(rows, pictures, variants):
    median = statistics.median
    summary = {}
    for mode, device in variants:
        trials = [r for r in rows if r["trial"] and (r["mode"], r["device"]) == (mode, device)]
        batch = median(r["wall_ms"] for r in trials if r["batch"])
        stats = {"batch_ms": batch, "batch_per_image_ms": round(batch / len(pictures), 2)}
        starts = [r["init_ms"] for r in trials if r["init_ms"] is not None]
        if starts:
            stats["init_ms"] = median(starts)
        for p in pictures:
            single = [r for r in trials if not r["batch"] and r["files"][0]["input"] == str(p)]
            stats[p.name] = {
                "wall_ms": median(r["wall_ms"] for r in single),
                "file_ms": median(r["files"][0]["file_ms"] for r in single),
            }
        summary[f"{mode}-{device}"] = stats
    for p in pictures:
        files = [f for r in rows for f in r["files"] if f["input"] == str(p)]
        summary[p.name] = {key: sorted({f[key] for f in files}) for key in ("bytes", "sha256", "score", "target")}
    return summary


def main(old, new, source, dest, old_fast=False, batch_trials=3):
    if batch_trials < 1:
        raise ValueError("At least one timed batch is required")
    pictures = sorted(p.resolve() for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".webp")
    if not pictures:
        raise ValueError("No WebP inputs")
    dest.mkdir(parents=True, exist_ok=False)
    sources = {p.name: digest(p) for p in pictures}
    baseline = "old-fast" if old_fast else "old"
    versions = {baseline: old.resolve(), "full": new.resolve(), "fast": new.resolve()}
    variants = [(mode, device) for mode in versions for device in ("cpu", "gpu")]
    rows = []
    seen = {}
    data = {"sources": sources, "executables": {k: digest(v) for k, v in versions.items()}, "runs": rows}

    def record(files, trial, batch, offset, reverse=False):
        order = variants[offset:] + variants[:offset]
        if reverse:
            order.reverse()
        for mode, device in order:
            rows.append(run(versions[mode], device, mode, dest, files, trial, batch))
        (dest / "timing.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        check_equal(rows[-len(order):], seen)

    record(pictures, 0, True, 0)
    for i in range(5):
        for j in range(len(pictures)):
            record([pictures[(i + j) % len(pictures)]], i + 1, False, (i * 2 + j) % len(variants))
    for i in range(batch_trials):
        # Rotate the starting mode and reverse the order every three batches.
        record(pictures, i + 1, True, i % 3 * 2, reverse=i // 3 % 2 == 1)
    if sources != {p.name: digest(p) for p in pictures}:
        raise RuntimeError("Source files changed")
    summary = json.dumps(summarize(rows, pictures, variants), indent=2)
    (dest / "summary.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "source", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--old-fast", action="store_true")
    parser.add_argument("--batch-trials", type=int, default=3)
    main(**vars(parser.parse_args()))
