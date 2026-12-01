#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
whole_dir=$(mktemp -d)
historical_dir=$(mktemp -d)
tar -xzf "$DATA/queries/whole-source.tgz" -C "$whole_dir"
tar -xzf "$DATA/models/baseline-source.tar.gz" -C "$historical_dir"
PYTHONPATH="$PWD/scripts" python -m dense_motion.quantity_uniform_delivery_fit "$DATA/queries" "$RUN_DIR"
PYTHONPATH="$whole_dir/src:$whole_dir/scripts" python scripts/dense_motion/quantity_uniform_native.py "$DATA" "$RUN_DIR" whole
PYTHONPATH="$historical_dir/src:$historical_dir/scripts" python scripts/dense_motion/quantity_uniform_native.py "$DATA" "$RUN_DIR" sum
