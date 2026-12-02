#!/usr/bin/env bash
# Calibration against cwebp, timing half (a quiet machine): ours scalar, ours
# with --features simd (encode_rgb in process) and cwebp (a separate process,
# its encode-only time) on SET (kodak, default, or clic) at each method in
# METHODS and each quality in QUALITIES, one thread, pinned to core $CORE.
# REPS overrides the repetitions. Writes out/calib-time/time.tsv: encoder,
# method, quality, median seconds for the whole set.
set -euo pipefail
METHODS=${METHODS:-0,2,4,6}
QUALITIES=${QUALITIES:-30,50,65,75,85,92}
. ci/libwebp-tools.sh
. ci/sets.sh
. ci/bench-lib.sh
OUT=out/calib-time; rm -rf "$OUT"; mkdir -p "$OUT"
T=${CARGO_TARGET_DIR:-$PWD/target}
guard start | tee "$OUT/guards.txt"
CARGO_TARGET_DIR="$T/x-cal-scalar" cargo build --release -q -p webp-oracle
CARGO_TARGET_DIR="$T/x-cal-simd" cargo build --release -q -p webp-oracle --features simd
OS="$T/x-cal-scalar/release/webp-oracle"; OV="$T/x-cal-simd/release/webp-oracle"
SET=${SET:-kodak}
case $SET in
  kodak) IMGS=$KODAK ;;
  clic) clic_set; IMGS=$CLIC ;;
  *) echo "unknown SET $SET" >&2; exit 1 ;;
esac
"$OS" toppm "$IMGS" "$OUT/ppm"
reps_for() { if [ -n "${REPS:-}" ]; then echo "$REPS"; return; fi; case $1 in 0) echo 9 ;; 2) echo 5 ;; 4) echo 3 ;; *) echo 3 ;; esac; }
for m in ${METHODS//,/ }; do
  for q in ${QUALITIES//,/ }; do
    for side in scalar simd; do
      bin=$OS; [ "$side" = simd ] && bin=$OV
      wait_quiet; guard "ours $side m$m q$q" >> "$OUT/guards.txt"
      run_pinned "$bin" bench --method "$m" --quality "$q" --reps "$(reps_for "$m")" --label "$side" "$IMGS" > "$OUT/ours-$side-m$m-q$q.tsv" 2>> "$OUT/bench.txt"
    done
    wait_quiet; guard "cwebp m$m q$q" >> "$OUT/guards.txt"
    for rep in $(seq 0 $(( ${REPS:-3} - 1 ))); do
      for f in "$OUT"/ppm/*.ppm; do
        enc=$(run_pinned "$CWEBP" -v -q "$q" -m "$m" "$f" -o /dev/null 2>&1 | sed -n 's/.*Time to encode picture: *\([0-9.]*\)s.*/\1/p')
        [ -n "$enc" ] || { echo "no encode time from cwebp -m $m -q $q $f" >&2; exit 1; }
        printf 'cwebp\t%s\t%s\t%s\t%s\n' "$m" "$rep" "$(basename "$f" .ppm)" "$enc"
      done
    done > "$OUT/cwebp-m$m-q$q.tsv"
  done
done
python3 - "$OUT" ${METHODS//,/ } -- ${QUALITIES//,/ } <<'PY' | tee "$OUT/time.tsv"
import sys, statistics as st
a = sys.argv[1:]; out = a[0]; i = a.index("--"); methods, qs = a[1:i], a[i + 1:]
def total(path, col, scale):
    s = {}
    for line in open(path):
        c = line.rstrip("\n").split("\t")
        s[c[2]] = s.get(c[2], 0.0) + float(c[col]) * scale
    return st.median(s.values())
print("encoder\tmethod\tquality\tseconds")
for m in methods:
    for q in qs:
        print(f"ours-scalar\t{m}\t{q}\t{total(f'{out}/ours-scalar-m{m}-q{q}.tsv', 4, 1e-9):.4f}")
        print(f"ours-simd\t{m}\t{q}\t{total(f'{out}/ours-simd-m{m}-q{q}.tsv', 4, 1e-9):.4f}")
        print(f"cwebp\t{m}\t{q}\t{total(f'{out}/cwebp-m{m}-q{q}.tsv', 4, 1.0):.4f}")
PY
rm -rf "$OUT/ppm"
guard end | tee -a "$OUT/guards.txt"
