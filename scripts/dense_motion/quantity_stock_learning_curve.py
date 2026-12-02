"""Measure uninterrupted learning on the two prequalified identity banks."""
from pathlib import Path
import sys
from dense_motion.quantity_region_competition import fit

def train(small, regions, wide, output):
    progress = 0
    for name, photos, extra in [('8',small,regions),('32',wide,wide)]:
        progress = fit(photos, extra, output/name, arms=('one',), updates=9600,
                       checkpoint_steps=(2400,4800,9600), progress=progress)
    assert progress == 38400

if __name__ == '__main__':
    train(*map(Path,sys.argv[1:]))
