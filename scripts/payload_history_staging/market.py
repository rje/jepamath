"""Fresh mode comparison for 81M fit hosts, using the same observed-success inventory."""

from pathlib import Path
from spatial_motion_staging import market

market.r = Path("/mnt/data/jepamath/payload-history")
if __name__ == "__main__":
    market.main()
