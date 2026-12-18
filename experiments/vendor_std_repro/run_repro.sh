#!/bin/sh
# Run on the board from the copied build/ directory. Does not touch NPU or mediad.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$DIR" || exit 2
for lib in libprobe_plain.so libprobe_static_vendor.so libprobe_isolated_vendor.so; do
    [ -f "$DIR/$lib" ] || { echo "skip $lib (not built)"; continue; }
    ./std_repro "$DIR/$lib"
    echo
done 2>&1 | tee "$DIR/repro_result.txt"
echo "Summary:"
grep '^RESULT' "$DIR/repro_result.txt"
