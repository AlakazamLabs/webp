#!/usr/bin/env bash
# Sourced by the measuring scripts (calib-time.sh).
#
# guard LABEL: one line with the machine state the method logs with every
#   block (load, governor, turbo, SMT, throttle counters, CPU, rustc).
# throttle_count: the sum of the thermal throttle counters (Linux).
# build_base SHA DIR TARGET: builds webp-oracle from this checkout's oracle/
#   against webp-lossy at SHA (the "before" arm), into TARGET. TARGET must be
#   used for this SHA only: git archive gives the files the commit's mtime,
#   so cargo can take another commit's build in TARGET as fresh.
# build_head TARGET [RUSTFLAGS]: builds this checkout's webp-oracle.

throttle_count() {
  if compgen -G "/sys/devices/system/cpu/cpu*/thermal_throttle/core_throttle_count" >/dev/null; then
    cat /sys/devices/system/cpu/cpu*/thermal_throttle/*_throttle_count | awk '{s+=$1} END {print s+0}'
  elif command -v pmset >/dev/null; then
    pmset -g therm 2>/dev/null | tr '\n' ' ' | sed 's/  */ /g'
  else
    echo none
  fi
}

load1() {
  if [ -r /proc/loadavg ]; then cut -d' ' -f1 /proc/loadavg; else sysctl -n vm.loadavg | awk '{print $2}'; fi
}

# others_running: runnable tasks right now besides the one reading (Linux
# procs_running); the 1-minute load would still carry our own last process.
others_running() {
  if [ -r /proc/stat ]; then awk '/^procs_running/ {print $2 - 1}' /proc/stat; else echo 0; fi
}

# wait_quiet: until nothing else is runnable for 3 samples 1 s apart, with
# a heartbeat line every minute. QUIET=0 skips it (exploratory runs on
# shared machines: their numbers are labelled exploratory).
wait_quiet() {
  if [ "${QUIET:-1}" = 0 ]; then return 0; fi
  local ok=0 n=0
  while [ $ok -lt 3 ]; do
    if [ "$(others_running)" -le 0 ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 1
    n=$((n + 1))
    if [ $((n % 60)) = 0 ]; then echo "waiting for a quiet moment: ${n}s, load $(load1)" >&2; fi
  done
  return 0
}

guard() {
  local gov=- turbo=- smt=- cpu
  [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ] && gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
  [ -r /sys/devices/system/cpu/intel_pstate/no_turbo ] && turbo=no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)
  [ -r /sys/devices/system/cpu/cpufreq/boost ] && turbo=boost=$(cat /sys/devices/system/cpu/cpufreq/boost)
  [ -r /sys/devices/system/cpu/smt/control ] && smt=$(cat /sys/devices/system/cpu/smt/control)
  cpu=$( (grep -m1 "model name" /proc/cpuinfo 2>/dev/null | cut -d: -f2 || sysctl -n machdep.cpu.brand_string) | sed 's/^ *//')
  local mac=""
  command -v pmset >/dev/null && mac=" | $(pmset -g 2>/dev/null | grep -E 'lowpowermode|powermode' | tr -s ' ' | tr '\n' ' ')| $(pmset -g batt 2>/dev/null | head -1)"
  echo "GUARD $1 | $(date -u +%H:%M:%SZ) | load $(load1) | governor $gov | $turbo | smt $smt | throttle $(throttle_count) | $cpu | $(rustc --version) | paranoid $(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo -)$mac"
}

build_head() {
  # FEATURES (e.g. simd) passes through to the oracle build.
  # shellcheck disable=SC2086
  CARGO_TARGET_DIR="$1" RUSTFLAGS="${2:-}" cargo build --release -q -p webp-oracle ${FEATURES:+--features $FEATURES}
}

build_base() {
  local sha=$1 dir=$2 target=$3
  rm -rf "$dir"; mkdir -p "$dir"
  # git archive, not a worktree: a job's shared git dir is read-only.
  git archive --format=tar "$sha" | tar -x -C "$dir"
  rm -rf "$dir/oracle"
  cp -R oracle "$dir/oracle"
  # An older library without the simd feature: drop the oracle's pass-through.
  grep -q '^simd' "$dir/webp-lossy/Cargo.toml" || { sed -i.bak '/^simd = \["webp-lossy\/simd"\]/d' "$dir/oracle/Cargo.toml" && rm -f "$dir/oracle/Cargo.toml.bak"; }
  (cd "$dir" && CARGO_TARGET_DIR="$target" RUSTFLAGS= cargo build --release -q -p webp-oracle)
}

# run_pinned CMD...: on Linux, on core $CORE (default 3); on macOS under
# caffeinate -i at default QoS (Apple Silicon keeps it on a P-core).
run_pinned() {
  if command -v taskset >/dev/null; then
    taskset -c "${CORE:-3}" "$@"
  elif command -v caffeinate >/dev/null; then
    caffeinate -i "$@"
  else
    "$@"
  fi
}
