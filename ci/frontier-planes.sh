#!/usr/bin/env bash
# The frontier's plane-rule column: ours (this checkout) and cwebp at the
# same -q and -m, every method in METHODS x QS on SETS, measured per plane of
# the Rec. 601 4:2:0 picture (oracle rdplanes, ENCODER=cwebp for cwebp).
# Writes out/frontier-planes/rd-SET-{ours,cwebp}.tsv; the BD tables are
# made from them with SSIM weighted 6:1:1 over Y:U:V (ci/planecols.py).
set -euo pipefail
export METHODS=${METHODS:-0,1,2,3,4,5,6}
export QUALITIES=${QUALITIES:-20,35,50,65,75,85,92}
export QS=$QUALITIES  # the oracle reads QS
export JOBS=${JOBS:-6}
. ci/libwebp-tools.sh
. ci/sets.sh
python3 ci/planecols.py
OUT=out/frontier-planes; rm -rf "$OUT"; mkdir -p "$OUT"
cargo build --release -q -p webp-oracle
O=${CARGO_TARGET_DIR:-$PWD/target}/release/webp-oracle
for set in ${SETS:-kodak clic}; do
  case $set in
    kodak) imgs=$KODAK ;;
    clic) clic_set; imgs=$CLIC ;;
  esac
  "$O" rdplanes "$imgs" "$OUT/rd-$set-ours.tsv"
  ENCODER=cwebp "$O" rdplanes "$imgs" "$OUT/rd-$set-cwebp.tsv"
  echo "FRONTIER PLANES $set: $(($(wc -l < "$OUT/rd-$set-ours.tsv") - 1)) + $(($(wc -l < "$OUT/rd-$set-cwebp.tsv") - 1)) rows"
done
