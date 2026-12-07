#!/usr/bin/env bash
#
# Pull results down from MIT Engaging to your computer.
#
# Run this ON YOUR LAPTOP. It rsyncs results/, plots/, and logs/ from Engaging
# down into your local code/ dir. Per the ORCD docs, downloads are initiated
# from your local machine (you may get a silent Duo push during auth).
#   https://orcd-docs.mit.edu/filesystems-file-transfer/transferring-files/
#
# Usage:
#   ./sync_down.sh            # dry run (shows what WOULD transfer, changes nothing)
#   ./sync_down.sh --go       # actually transfer
#
# First time: check USER / HOST / REMOTE below, then run a dry run.

set -euo pipefail

# ---- config -----------------------------------------------------------------
USER="akshatc"                                   # your MIT Kerberos username
HOST="orcd-login.mit.edu"                        # Engaging login node
REMOTE="/home/${USER}/projects/f26_8592/code"    # project code/ dir on Engaging

# Local destination = the code/ dir this script's project lives in.
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/code/"
# -----------------------------------------------------------------------------

# Dry run unless --go is passed.
DRY="--dry-run"
if [[ "${1:-}" == "--go" ]]; then
  DRY=""
fi

mkdir -p "${DEST}"

# Pull results/, plots/, logs/ from Engaging. Flags per ORCD docs: recursive,
# preserve links, resume partials, show progress. -z compresses in transit.
rsync -rlvzh --partial --progress ${DRY} \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.ipynb_checkpoints/' \
  "${USER}@${HOST}:${REMOTE}/results" \
  "${USER}@${HOST}:${REMOTE}/plots" \
  "${USER}@${HOST}:${REMOTE}/logs" \
  "${DEST}"

if [[ -n "${DRY}" ]]; then
  echo
  echo "^ DRY RUN only — nothing was transferred. Re-run with --go to sync for real."
fi
