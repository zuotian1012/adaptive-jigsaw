"""Read finalized baseline files and freeze diagnostic sample selection."""
import argparse
from pathlib import Path
from adaptive_jigsaw.evaluation.mismatch import scan

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('suite',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    rows, probes = scan(args.suite,args.output)
    print(f'Analyzed {len(rows)} records; selected {len(probes)} diagnostic probes in {args.output}')
