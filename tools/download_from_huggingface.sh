#!/usr/bin/env bash
# Download the trained models and predictions from the Hugging Face Hub with the `hf` command-line tool.
#
# Files land under nnunet/, exactly where the scripts expect them (see tools/upload_to_huggingface.sh).
#
# Usage, from anywhere (needs only the `hf` command; the repository is public, so no login):
#   bash tools/download_from_huggingface.sh                  # everything (about 10 GB)
#   bash tools/download_from_huggingface.sh --default-only   # default model only (about 3.9 GB): 5 checkpoints,
#                                                            # out-of-fold and IDEAS predictions
#   bash tools/download_from_huggingface.sh --dry-run        # list what would be downloaded, fetch nothing
#   bash tools/download_from_huggingface.sh --repo user/name
#
# Files that are already complete are not fetched again, so if the download stops, run the same command again.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=aerthurg/tsallis-loss-fcd
PATTERNS=("nnunet/*")
DRY_RUN=()
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO=${2:?--repo needs a name, for example user/name}; shift 2 ;;
    --default-only)
      PATTERNS=("nnunet/res/Dataset501_BonnFCD/nnUNetTrainer__nnUNetPlans__3d_fullres/*"
                "nnunet/pred_ideas_baseline5f/*"); shift ;;
    --dry-run) DRY_RUN=(--dry-run); shift ;;
    -h|--help) sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
  esac
done

command -v hf >/dev/null || { echo "the hf command was not found (pip install -U huggingface_hub, or see https://huggingface.co/docs/huggingface_hub/guides/cli)" >&2; exit 1; }

# One call per pattern: every version of hf accepts a single --include.
for pattern in "${PATTERNS[@]}"; do
  echo "downloading $pattern from https://huggingface.co/$REPO"
  hf download "$REPO" --repo-type model --include "$pattern" --local-dir "$ROOT" ${DRY_RUN[@]+"${DRY_RUN[@]}"}
done
[ ${#DRY_RUN[@]} -gt 0 ] || echo "done: files are in $ROOT/nnunet"
