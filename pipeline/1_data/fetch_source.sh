#!/usr/bin/env bash
# Fetch the two OpenNeuro sources for the FCD Tsallis study.
# Bonn ds004199 (tag 1.0.6 at original transfer) : whole dataset, 771 files, all 170 subjects.
# IDEAS ds005602 (tag 1.0.0 at original transfer): only the 116 cohort subjects.
# The 33 IDEAS resection-cavity masks are NOT on OpenNeuro and are not fetched here.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
B="$FCD_SRC/BONN_DATASET"; I="$FCD_SRC/IDEAS_DATASET"
mkdir -p "$B" "$I"
command -v aws >/dev/null 2>&1 || pip install -q awscli

echo "[fetch] Bonn ds004199 -> $B"
aws s3 sync --no-sign-request --only-show-errors s3://openneuro.org/ds004199 "$B"

echo "[fetch] IDEAS ds005602 top-level metadata -> $I"
for f in CHANGES README dataset_description.json participants.tsv; do
  aws s3 cp --no-sign-request --only-show-errors "s3://openneuro.org/ds005602/$f" "$I/$f" 2>/dev/null || true
done

echo "[fetch] IDEAS ds005602 cohort subjects -> $I"
SUBS=$(mktemp)
COHORT="$COHORT" python - <<'PY' > "$SUBS"
import pandas as pd, os
ci = pd.read_csv(os.environ['COHORT'] + '/cohort_ideas.csv', dtype=str)
print("\n".join("sub-" + x for x in ci['ID']))
PY
n=0
while read -r s; do
  [ -z "$s" ] && continue
  aws s3 sync --no-sign-request --only-show-errors "s3://openneuro.org/ds005602/$s" "$I/$s"
  n=$((n+1))
done < "$SUBS"
echo "[fetch] $n IDEAS subject directories synced"

echo "[fetch] NOTE: 33 resection-cavity masks must be placed at"
echo "        $I/masks/<ID>/<ID>_MaskInRawData.nii.gz"
echo "        They are not published in ds005602 and cannot be downloaded here."
