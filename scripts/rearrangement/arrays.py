"""Apply the original 103M input rules to the registered independent 107M panel."""

from pathlib import Path
from factorial_visible.qualify import qualify

if __name__ == "__main__":
    root = Path("/mnt/data/jepamath/visible-rearrangements")
    qualify(
        root / "arrays",
        first=107000000,
        registration=root,
        identity=Path(__file__).with_name("arrays-identity.json"),
    )
