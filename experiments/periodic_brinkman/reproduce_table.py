"""periodic_brinkman: table entry point with unified output."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from experiments.run_common import run_cli


def main():
    run_cli('periodic_brinkman', 'table')


if __name__ == '__main__':
    main()
