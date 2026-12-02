#!/usr/bin/env bash
# Calibration against cwebp, rate-distortion half (no timing): for each
# method in METHODS and each set in SETS (kodak, clic), ours and cwebp at the
# same -m over QUALITIES, decoded by dwebp; writes out/calib/rd-SET-mM.tsv
# (per image and quality: bpp, PSNR, SSIM dB, SSIMULACRA2) and prints the
# BD-rate of ours against cwebp per method (oracle `rd`).
set -euo pipefail
. ci/libwebp-tools.sh
. ci/sets.sh
METHODS=${METHODS:-0,2,4,6}
SETS=${SETS:-kodak clic}
export QUALITIES=${QUALITIES:-30,50,65,75,85,92}
export JOBS=${JOBS:-6}
T=${CARGO_TARGET_DIR:-$PWD/target}
OUT=out/calib; rm -rf "$OUT"; mkdir -p "$OUT"
cargo build --release -q -p webp-oracle
cache="${WEBP_CI_CACHE:-$PWD/.ci-cache}"
for set in $SETS; do
  case $set in
    kodak) imgs=$KODAK ;;
    clic) clic_set; imgs=$CLIC ;;
    *) echo "unknown set $set" >&2; exit 1 ;;
  esac
  for m in ${METHODS//,/ }; do
    d=$(mktemp -d)
    METHOD=$m CWEBP_ARGS="-m,$m" "$T/release/webp-oracle" rd "$imgs" "$d" | grep -E '^SUMMARY|^rd:' | sed "s/^/$set m$m /" | tee -a "$OUT/summary.txt"
    cp "$d/rd.tsv" "$OUT/rd-$set-m$m.tsv"
    rm -rf "$d"
  done
done
