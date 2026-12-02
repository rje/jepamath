"""Compare removal-site lessons, mismatched removal sites and real-only supervision."""
import sys
from pathlib import Path
from dense_motion.quantity_partial_stock_fit import fit

if __name__ == '__main__':
    fit(Path(sys.argv[1]), Path(sys.argv[2]), arms=('removal','mismatch','varied'))
