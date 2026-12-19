"""Validate configuration before network access or solver execution."""
from __future__ import annotations
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def load_config(path: str | Path, *, limit: int | None = None,
                random_rotation: bool | None = None) -> dict:
    import yaml
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    for section in ("experiment", "data", "preprocessing", "solver", "output"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    config = copy.deepcopy(config)
    data, prep, solver = config["data"], config["preprocessing"], config["solver"]
    data.setdefault("download_workers", 1)
    data.setdefault("sampling", "first")
    data.setdefault("schedule", "grouped")
    if limit is not None:
        data["limit_per_group"] = limit
    if random_rotation is not None:
        prep["random_rotation"] = random_rotation
    if not isinstance(data.get("repo_id"), str) or len(data["repo_id"].split("/")) != 2:
        raise ValueError("data.repo_id must be an owner/dataset ID")
    if not data.get("splits") or any(s not in ("train", "validation") for s in data["splits"]):
        raise ValueError("data.splits must select train and/or validation")
    if len(set(data["splits"])) != len(data["splits"]):
        raise ValueError("Duplicate split selection")
    if not data.get("grids") or any(type(n) is not int or n not in (4, 8, 12, 16) for n in data["grids"]):
        raise ValueError("data.grids must select 4, 8, 12 and/or 16")
    if len(set(data["grids"])) != len(data["grids"]):
        raise ValueError("Duplicate grid selection")
    for section, key in ((data, "batch_size"), (data, "download_retries"),
                         (data, "download_timeout_seconds"), (data, "download_workers"),
                         (solver, "workers"), (solver, "timeout_seconds")):
        if type(section.get(key)) is not int or section[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if data.get("limit_per_group") is not None:
        if type(data["limit_per_group"]) is not int or data["limit_per_group"] < 1:
            raise ValueError("limit_per_group must be null or positive")
    for section, key in ((data, "cleanup_downloaded"), (prep, "random_rotation")):
        if type(section.get(key)) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if type(config["experiment"].get("seed")) is not int:
        raise ValueError("experiment.seed must be an integer")
    if data["sampling"] not in ("first", "random"):
        raise ValueError("data.sampling must be first or random")
    if data["schedule"] not in ("grouped", "round_robin"):
        raise ValueError("data.schedule must be grouped or round_robin")
    if data["schedule"] == "round_robin" and solver["workers"] != 1:
        raise ValueError("round_robin requires one solver worker to preserve serial size alternation")
    quotas = data.get("counts_per_grid")
    if quotas is not None:
        if not isinstance(quotas, dict):
            raise ValueError("counts_per_grid must be a mapping")
        normalized = {}
        for grid in data["grids"]:
            selected = quotas.get(str(grid), quotas.get(grid))
            if not isinstance(selected, dict):
                raise ValueError(f"Missing quota for grid {grid}")
            normalized[str(grid)] = {}
            for split in data["splits"]:
                count = selected.get(split)
                if type(count) is not int or count < 0:
                    raise ValueError(f"Invalid quota for {split}, grid {grid}")
                normalized[str(grid)][split] = count
        data["counts_per_grid"] = normalized
    if type(prep.get("background_threshold")) is not int or not 1 <= prep["background_threshold"] <= 255:
        raise ValueError("background_threshold must be between 1 and 255")
    if prep.get("min_piece_area", 0) <= 0:
        raise ValueError("min_piece_area must be positive")
    if not 0 < solver.get("identity_min_overlap", 0) <= 1:
        raise ValueError("identity_min_overlap must be in (0, 1]")
    if not 0 < solver.get("rotation_tolerance_degrees", 0) < 45:
        raise ValueError("rotation_tolerance_degrees must be in (0, 45)")
    if type(solver.get("extraction_workers", 1)) is not int or solver.get("extraction_workers", 1) < 1:
        raise ValueError("extraction_workers must be a positive integer")
    if config.get("matching", {}).get("mode", "original") != "original":
        raise ValueError("This runner accepts only original scoring")
    for section, key in ((data, "raw_dir"), (data, "prepared_dir"),
                         (solver, "source_dir"), (config["output"], "run_dir")):
        if not isinstance(section.get(key), str) or not section[key]:
            raise ValueError(f"Missing path: {key}")
    return config

def project_path(value: str | Path) -> Path:
    value = Path(value)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()
