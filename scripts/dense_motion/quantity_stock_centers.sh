#!/usr/bin/env bash
set -eu
train_dir=$(mktemp -d)
tar -xzf "$DATA/fit/source.tar.gz" -C "$train_dir"
PYTHONPATH=scripts python -m dense_motion.quantity_stock_centers "$train_dir" "$RUN_DIR" "$@"
