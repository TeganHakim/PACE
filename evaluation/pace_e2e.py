"""Run the PACE end-to-end evaluator with comparison-friendly outputs.

Usage: python evaluation/pace_e2e.py [pace/evaluate.py options]
Forwards command-line arguments and adds paired-JPG and fused-image output
flags. Executes the original evaluator rather than reimplementing inference.
"""

from __future__ import annotations
import runpy
import sys
from common import ROOT

def main():
    source=ROOT/'pace/evaluate.py'
    sys.path.insert(0,str(source.parent))
    sys.argv=[str(source),*sys.argv[1:],'--paired-jpg-samples','--save-fused']
    runpy.run_path(str(source),run_name='__main__')

if __name__=='__main__':
    main()
