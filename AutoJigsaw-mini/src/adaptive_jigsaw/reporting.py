"""Streaming reports; per-sample atomic records remain the source of truth."""
from __future__ import annotations
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import csv
import json
import os
from pathlib import Path
import statistics
from adaptive_jigsaw.common import read_json, sample_key, write_json

FIELDS = ["puzzle_id", "split", "grid_size", "random_rotation", "status", "valid_layout", "pa", "aa",
          "rotation_accuracy", "em", "seconds", "wrong_piece_ids", "error"]

def write_csv(path: Path, fields: list[str], rows) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)

class Reporter:
    """One O(N) rebuild at start/resume; subsequent batches append in O(batch)."""
    def __init__(self, run: Path):
        self.run = run
        manifest = read_json(run / "manifest.json")
        self.expected = {sample_key(s): s for s in manifest["samples"]}
        if len(self.expected) != len(manifest["samples"]):
            raise ValueError("Duplicate sample keys in frozen manifest")
        self.signature = read_json(run / "run.json")["run_fingerprint"]
        self.totals = defaultdict(int)
        self.counts = defaultdict(lambda: defaultdict(float))
        self.timings = defaultdict(list)
        self.known = set()
        for sample in manifest["samples"]:
            self.totals[(sample["split"], sample["grid_size"])] += 1
        self._rebuild()
        self.summary = self._summary()

    def _accumulate(self, record: dict) -> dict:
        key = record.get("sample_key")
        if key not in self.expected or record.get("run_fingerprint") != self.signature:
            raise ValueError("Result identity differs from frozen run")
        if any(record.get(field) != self.expected[key][field] for field in ("puzzle_id", "split", "grid_size")):
            raise ValueError("Result sample fields differ from frozen manifest")
        metric = record.get("metrics", {})
        row = {**self.expected[key], "status": record["status"], "random_rotation": record["random_rotation"],
               "valid_layout": metric.get("valid_layout", False), "pa": metric.get("pa", 0.0),
               "aa": metric.get("aa"), "rotation_accuracy": metric.get("rotation_accuracy", 0.0),
               "em": metric.get("em", 0.0), "seconds": record.get("timing_seconds", {}).get("total"),
               "wrong_piece_ids": json.dumps(metric.get("wrong_piece_ids", [])), "error": record.get("error", "")}
        row["reason"] = (record["status"] if record["status"] != "ok" else
                         "invalid_layout" if not row["valid_layout"] else "wrong_layout_or_orientation")
        group = self.counts[(record["split"], record["grid_size"])]
        group["recorded"] += 1
        group["execution_failures"] += record["status"] != "ok"
        group["timeouts"] += record["status"] == "timeout"
        group["invalid_layouts"] += record["status"] == "ok" and not row["valid_layout"]
        for name in ("pa", "aa", "rotation_accuracy", "em"):
            group[name] += row[name] or 0.0
        seconds = record.get("timing_seconds", {}).get("serial_cycle", row["seconds"])
        if isinstance(seconds, (int, float)) and seconds >= 0:
            self.timings[record["grid_size"]].append(float(seconds))
        self.known.add(key)
        return row

    def _streams(self, stack, suffix: str, append: bool):
        json_stream = stack.enter_context((self.run / ("results.jsonl" + suffix)).open("a" if append else "w", encoding="utf-8"))
        csv_stream = stack.enter_context((self.run / ("results.csv" + suffix)).open("a" if append else "w", encoding="utf-8" if append else "utf-8-sig", newline=""))
        wrong_stream = stack.enter_context((self.run / ("wrong_puzzle_ids.csv" + suffix)).open("a" if append else "w", encoding="utf-8" if append else "utf-8-sig", newline=""))
        csv_writer = csv.DictWriter(csv_stream, fieldnames=FIELDS, extrasaction="ignore")
        wrong_writer = csv.DictWriter(wrong_stream, fieldnames=FIELDS + ["reason"], extrasaction="ignore")
        if not append:
            csv_writer.writeheader()
            wrong_writer.writeheader()
        return json_stream, csv_stream, wrong_stream, csv_writer, wrong_writer

    def _write(self, record, streams):
        row = self._accumulate(record)
        streams[0].write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        streams[3].writerow(row)
        if not row["em"]:
            streams[4].writerow(row)

    def _rebuild(self):
        with ExitStack() as stack:
            streams = self._streams(stack, ".tmp", False)
            for key in self.expected:
                path = self.run / "samples" / key / "result.json"
                if path.exists():
                    self._write(read_json(path), streams)
        for name in ("results.jsonl", "results.csv", "wrong_puzzle_ids.csv"):
            (self.run / (name + ".tmp")).replace(self.run / name)

    def update(self, records: list[dict]) -> dict:
        with ExitStack() as stack:
            streams = self._streams(stack, "", True)
            for record in records:
                if record.get("sample_key") not in self.known:
                    self._write(record, streams)
            for stream in streams[:3]:
                stream.flush()
                os.fsync(stream.fileno())
        self.summary = self._summary()
        return self.summary

    def _summary(self) -> dict:
        rows = []
        for (split, grid), total in sorted(self.totals.items()):
            group = self.counts[(split, grid)]
            done = int(group["recorded"])
            complete = done == total
            means = {name: group[name] / done if done else None for name in ("pa", "aa", "rotation_accuracy", "em")}
            rows.append({"split": split, "grid_size": grid, "planned": total, "recorded": done,
                         "unprocessed": total - done, "complete": complete,
                         **{name: int(group[name]) for name in ("execution_failures", "timeouts", "invalid_layouts")},
                         **{name: value if complete else None for name, value in means.items()},
                         **{name + "_recorded": value for name, value in means.items()}})
        if rows:
            write_csv(self.run / "summary.csv", list(rows[0]), rows)
        summary = {"complete": len(self.known) == len(self.expected), "planned": len(self.expected),
                   "recorded": len(self.known), "groups": rows}
        eta = self._eta()
        summary["eta"] = eta
        write_json(self.run / "eta.json", eta)
        write_json(self.run / "summary.json", summary)
        return summary

    def _eta(self) -> dict:
        planned = defaultdict(int)
        for (split, grid), count in self.totals.items():
            planned[grid] += count
        by_size, remaining_seconds, missing = [], 0.0, []
        for grid, total in sorted(planned.items()):
            completed = sum(int(group["recorded"]) for (split, g), group in self.counts.items() if g == grid)
            remaining = total - completed
            timings = self.timings[grid]
            mean = statistics.fmean(timings) if timings else None
            if remaining and mean is None:
                missing.append(grid)
            if mean is not None:
                remaining_seconds += remaining * mean
            by_size.append({"grid_size": grid, "planned": total, "recorded": completed,
                            "timing_observations": len(timings), "remaining": remaining,
                            "mean_serial_seconds": mean,
                            "median_serial_seconds": statistics.median(timings) if timings else None})
        complete = len(self.known) == len(self.expected)
        remaining_seconds = 0.0 if complete else remaining_seconds if not missing else None
        now = datetime.now(timezone.utc)
        return {"status": "completed" if complete else "waiting_for_sizes" if missing else "estimated",
                "confidence": "preliminary" if any(row["timing_observations"] < 3 for row in by_size) else "observed_sample_mean",
                "missing_sizes": missing, "sizes": by_size, "updated_utc": now.isoformat(),
                "estimated_remaining_seconds": remaining_seconds,
                "estimated_finish_utc": (now + timedelta(seconds=remaining_seconds)).isoformat() if remaining_seconds is not None else None,
                "note": "Serial solver estimate based on observed critical-path cycles; parallel download time is not added twice. Timeouts are included. Recomputed after each result."}

def summarize(run: Path) -> dict:
    return Reporter(run).summary
