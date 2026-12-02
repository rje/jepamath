"""Fit the larger identity bank under the matched one-mark loss."""
from pathlib import Path
import sys
from dense_motion.quantity_region_competition import fit

if __name__ == '__main__':
    data, output = map(Path, sys.argv[1:])
    fit(data, data, output, arms=('one',))
