"""One isolated native-solver process, receiving only prepared input metadata."""
from __future__ import annotations
import argparse
from pathlib import Path
import traceback
from adaptive_jigsaw.common import read_json, write_json

def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    args = parser.parse_args(argv)
    request = read_json(args.request)
    forbidden = {"truth", "ground_truth", "id_to_position", "augmentation"}
    if forbidden & set(request):
        raise ValueError("Evaluation labels must not be passed to the solver worker")
    try:
        from adaptive_jigsaw.solvers.zolver import solve_native
        result = solve_native(Path(request["prepared"]), Path(request["mapping"]), Path(request["labels"]),
                              Path(request["source"]), Path(request["runtime"]), request["options"],
                              Path(request["shared_cache"]) if request.get("shared_cache") else None)
    except Exception:
        result = {"status": "worker_failed", "pieces": [], "error": traceback.format_exc()}
    write_json(request["result"], result)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
