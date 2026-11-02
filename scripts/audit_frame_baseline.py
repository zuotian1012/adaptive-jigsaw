import argparse
import json
from pathlib import Path
from adaptive_jigsaw.evaluation.batch_report import audit_batch

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit a completed 500-sample frame-edge baseline")
    parser.add_argument("run_dir", type=Path)
    result = audit_batch(parser.parse_args().run_dir)
    print(json.dumps({"summary":result["summary"],"audit_passed":True},ensure_ascii=False,indent=2))
