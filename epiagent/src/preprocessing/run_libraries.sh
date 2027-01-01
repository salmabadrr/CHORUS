#!/usr/bin/env bash
# Preprocess several DOGMA-plex libraries one after another with fragments_to_ccre.py.
# A library is skipped if its tokenized file already exists, so the script can be rerun after a stop.
#
# Usage:   bash run_libraries.sh DATA_DIR EPIAGENT_DIR LIBRARY [LIBRARY ...]
# Example: bash run_libraries.sh /data/dogmaplex ~/EpiAgent $(seq 5 28)
# DATA_DIR must contain raw/atac/ (fragment files) and labels/dogmaplex_cell_labels.csv.gz
set -u
DATA="$1"; EPI="$2"; shift 2
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$DATA/processed"
mkdir -p "$OUT"

for n in "$@"; do
  nn=$(printf "%02d" "$n")
  if [ -s "$OUT/${nn}_tokenized.h5ad" ]; then echo "$nn already done"; continue; fi
  frag=$(ls "$DATA"/raw/atac/*EPI300_${nn}_*atac_fragments.tsv.gz)
  echo "$(date) start library $nn"
  python "$HERE/fragments_to_ccre.py" --fragments "$frag" \
      --labels "$DATA/labels/dogmaplex_cell_labels.csv.gz" \
      --ccre "$EPI/data/cCRE.bed" --epiagent-dir "$EPI" \
      --out "$OUT" --library "$nn" --min-ccres 100 > "$OUT/log_$nn.txt" 2>&1 \
    && echo "$(date) done library $nn" || echo "$(date) FAILED library $nn (see log_$nn.txt)"
done
echo "all finished"
