"""Join persisted scores to labels and produce diagnostic JSON evidence."""
import argparse
from pathlib import Path
from adaptive_jigsaw.evaluation.mismatch import summarize_analysis,first_error_scores,shape_resolution,strategy_probes

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('analysis_dir',type=Path)
    args=parser.parse_args()
    out=args.analysis_dir.resolve()
    summarize_analysis(out)
    first_error_scores(out)
    shape_resolution(out)
    strategy_probes(out)
    print(f'Diagnostic summaries written to {out}')
