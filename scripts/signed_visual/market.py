from pathlib import Path
from spatial_motion_staging import market

market.r = Path("/mnt/data/jepamath/signed-learning")
if __name__ == "__main__":
    market.main()
