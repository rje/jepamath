"""Independent challenge colors withheld from the supplementary motion lesson."""

import argparse
from pathlib import Path
from palette_transfer.render import run
from material_lesson.render import FRESH_OBJECTS, FRESH_TRAYS

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for a in ("base", "cell", "total"):
        p.add_argument(a, type=int)
    p.add_argument("shape", choices=["box", "cylinder"])
    run(**vars(p.parse_args()), object_palette=FRESH_OBJECTS, tray_palette=FRESH_TRAYS)
