"""Copy verified compact baseline evidence into a new publishable directory."""
import argparse
from pathlib import Path
from adaptive_jigsaw.evaluation.release_results import export

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--suite',type=Path,required=True)
    parser.add_argument('--analysis',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(export(args.suite.resolve(),args.analysis.resolve(),args.output.resolve()))
