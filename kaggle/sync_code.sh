#!/usr/bin/env bash
# Upload the committed course-repo code to the private Kaggle dataset
# francescopuliti/miniple-trackf-code as a new dataset version, and tag that commit.
#
# Usage:  KAGGLE_API_TOKEN=... bash kaggle/sync_code.sh "message describing the change"
# The token is read from the environment only; never write it into files.
#
# Traceability rules (since 6 December 2026):
#   - only committed code is uploaded: the script refuses if miniple-challenge/ has uncommitted changes;
#   - the upload is exactly `git archive HEAD miniple-challenge` plus CODE_VERSION.txt (commit, tag, date),
#     which every notebook copies into its report, minus templates/PROPOSAL.md: it holds the team's names
#     and student IDs, which stay off Kaggle (no notebook needs it);
#   - after a successful upload the commit is tagged kaggle-code-vN (N = Kaggle dataset version).
#     If a version was ever created outside this script, fix N by hand before tagging.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
KAGGLE="${KAGGLE_BIN:-kaggle}"
MESSAGE="${1:?Give a message describing the change}"
DATASET_ID="francescopuliti/miniple-trackf-code"

: "${KAGGLE_API_TOKEN:?Set KAGGLE_API_TOKEN in the environment}"
cd "$ROOT"
if [ -n "$(git status --porcelain -- miniple-challenge)" ]; then
  echo "Uncommitted changes in miniple-challenge/: commit them first (only committed code is uploaded)." >&2
  git status --short -- miniple-challenge >&2
  exit 1
fi
COMMIT="$(git rev-parse HEAD)"
N=$(( $(git tag -l 'kaggle-code-v*' | wc -l) + 1 ))
TAG="kaggle-code-v$N"
if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  echo "Tag $TAG already exists: check the numbering of kaggle-code-v* tags." >&2
  exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
# Code, docs and frozen references exactly as committed (data, runs and checkpoints are not tracked).
git archive "$COMMIT" miniple-challenge ':(exclude)miniple-challenge/templates/PROPOSAL.md' | tar -x -C "$STAGE"
cat > "$STAGE/miniple-challenge/CODE_VERSION.txt" <<EOF
commit $COMMIT
tag $TAG
uploaded_utc $(date -u +%Y-%m-%dT%H:%M:%SZ)
message $MESSAGE
excluded templates/PROPOSAL.md (personal data)
EOF
cat > "$STAGE/dataset-metadata.json" <<EOF
{"title": "MiniPLE Track F code", "id": "$DATASET_ID", "licenses": [{"name": "other"}]}
EOF

if "$KAGGLE" datasets status "$DATASET_ID" >/dev/null 2>&1; then
  "$KAGGLE" datasets version -p "$STAGE" -m "$TAG ${COMMIT:0:10}: $MESSAGE" -r zip -t
else
  "$KAGGLE" datasets create -p "$STAGE" -r zip -t
fi
git tag -a "$TAG" "$COMMIT" -m "Kaggle dataset $DATASET_ID version $N: $MESSAGE"
echo "Uploaded commit ${COMMIT:0:10} as $TAG. Wait for 'kaggle datasets status $DATASET_ID' = ready before launching a notebook."
