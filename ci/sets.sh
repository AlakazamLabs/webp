#!/usr/bin/env bash
# Sourced: fetches the Kodak test images (24 PNGs, http://r0k.us/graphics/kodak/)
# into $WEBP_CI_CACHE/sets/kodak and sets KODAK to that folder.
KODAK="${WEBP_CI_CACHE:-$PWD/.ci-cache}/sets/kodak"
# The 24 files' SHA-256 (ci/kodak.sha256). The set comes from, in order: the
# cache, a local copy (an untracked kodak-shipped/ folder in the checkout),
# and only then the public site, which some networks are refused by.
# Whatever the source, the sums must match.
kodak_ok() { [ "$(ls "$1"/kodim*.png 2>/dev/null | wc -l)" -eq 24 ] && (cd "$1" && sha256sum -c --quiet "$OLDPWD/ci/kodak.sha256" >/dev/null 2>&1); }
if ! kodak_ok "$KODAK"; then
  rm -rf "$KODAK"; mkdir -p "$KODAK"
  if kodak_ok "$PWD/kodak-shipped"; then
    cp "$PWD"/kodak-shipped/kodim*.png "$KODAK"/
  else
    echo "Kodak set: no verified shipped copy (kodak-shipped/); fetching from r0k.us"
    for i in $(seq -w 1 24); do
      code=$(curl -sSL --retry 3 -o "$KODAK/kodim$i.png" -w '%{http_code}' "http://r0k.us/graphics/kodak/kodak/kodim$i.png" || true)
      if [ "$code" != 200 ]; then
        echo "Kodak download refused here (HTTP ${code:-none}); put the 24 PNGs in kodak-shipped/" >&2
        exit 1
      fi
    done
  fi
  kodak_ok "$KODAK" || { echo "Kodak set: SHA-256 mismatch against ci/kodak.sha256" >&2; exit 1; }
fi
export KODAK

# clic_set: the CLIC 2020 professional validation set (41 PNGs) in
# $WEBP_CI_CACHE/sets/clic, from its zip, checked against the zip's SHA-256.
# Sets CLIC to the folder.
CLIC_SHA256=00be38092ade2ab5163b65f7f6523d46c7bca147007f559adbb02c0afc236b7d
clic_set() {
  local cache="${WEBP_CI_CACHE:-$PWD/.ci-cache}"
  CLIC="$cache/sets/clic"
  if [ ! -f "$CLIC/.done" ]; then
    mkdir -p "$CLIC"
    curl -fsSL -o "$cache/clic.zip" "${CLIC_URL:-https://data.vision.ee.ethz.ch/cvl/clic/professional_valid_2020.zip}"
    echo "$CLIC_SHA256  $cache/clic.zip" | sha256sum -c --quiet - || { echo "CLIC zip: SHA-256 mismatch" >&2; return 1; }
    (cd "$CLIC" && python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('.')" "$cache/clic.zip")
    rm -rf "$CLIC/__MACOSX"
    find "$CLIC" -mindepth 2 -name '*.png' ! -name '._*' -exec mv {} "$CLIC"/ \;
    touch "$CLIC/.done"
  fi
  [ "$(ls "$CLIC"/*.png | wc -l)" -eq 41 ] || { echo "CLIC: expected 41 PNGs" >&2; return 1; }
  export CLIC
}
