#!/usr/bin/env bash
# Download the ATAC fragment files (and their index files) of DOGMA-plex libraries from GEO GSE309834.
# Each file is accepted only if its size equals the size in GEO's own file list; failures are retried.
#
# Usage:   bash download_dogmaplex.sh OUT_DIR LIBRARY [LIBRARY ...]      (library = 1 ... 28)
# Example: bash download_dogmaplex.sh /data/dogmaplex 5 6 7 8
# Files go to OUT_DIR/atac/ ; set INDEX_ONLY=1 to fetch only the small index files (for a quick test).
set -u
OUT="$1"; shift
BASE="https://ftp.ncbi.nlm.nih.gov/geo"
mkdir -p "$OUT/meta" "$OUT/atac"
LIST="$OUT/meta/filelist.txt"
[ -s "$LIST" ] || curl -sf -o "$LIST" "$BASE/series/GSE309nnn/GSE309834/suppl/filelist.txt" \
  || { echo "cannot download the GEO file list"; exit 1; }

fetch() {   # $1 = file name, $2 = size GEO lists for it
  local f="$1" exp="$2" g got try
  g="${f%%_*}"                                   # GSM id, e.g. GSM9282797
  for try in $(seq 1 12); do
    got=$(stat -c %s "$OUT/atac/$f" 2>/dev/null || echo 0)
    if [ "$got" = "$exp" ]; then echo "OK   $f"; return 0; fi
    # a tiny file is an error page from GEO, not data: start again
    if [ "$got" -gt 0 ] && [ "$got" -lt 2000 ]; then rm -f "$OUT/atac/$f"; fi
    curl -s -C - -m 3000 -o "$OUT/atac/$f" "$BASE/samples/${g:0:7}nnn/$g/suppl/$f"
    sleep 20                                     # GEO blocks fast repeated requests
  done
  echo "FAIL $f (size $(stat -c %s "$OUT/atac/$f" 2>/dev/null || echo 0), expected $exp)"
  return 1
}

for n in "$@"; do
  nn=$(printf "%02d" "$n")
  # name and size of this library's index file and fragment file, from the GEO list
  awk -F'\t' -v nn="$nn" '$2 ~ "DOGMAPLEX_EPI300_" nn "_.*atac_fragments[.]tsv[.]gz([.]tbi[.]gz)?$" {print $2 "\t" $4}' "$LIST" |
  sort -r |                                      # index file first (small), then the big fragment file
  while IFS=$'\t' read -r f size; do
    if [ "${INDEX_ONLY:-0}" = "1" ] && [[ "$f" != *.tbi.gz ]]; then echo "SKIP $f"; continue; fi
    fetch "$f" "$size"
  done
done
echo "finished"
