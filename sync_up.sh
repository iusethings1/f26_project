#!/usr/bin/env bash
#
# Sync this project folder up to MIT Engaging.
#
# Usage:
#   ./sync_to_engaging.sh            # dry run (shows what WOULD transfer, changes nothing)
#   ./sync_to_engaging.sh --go       # actually transfer
#
# First time: fill in USER, HOST, and DEST below, then run a dry run.

set -euo pipefail

# ---- config -----------------------------------------------------------------
USER="akshatc"                 # your MIT Kerberos username
HOST="orcd-login.mit.edu"                 # Engaging login node (eofe7/eofe8; or an orcd-login node)
DEST="/home/${USER}/projects/f26_8592/"        # destination dir on Engaging (created if missing)

# Local source = the folder this script lives in.
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/"
# -----------------------------------------------------------------------------

# Dry run unless --go is passed.
DRY="--dry-run"
if [[ "${1:-}" == "--go" ]]; then
  DRY=""
fi

# Make sure the destination exists.
ssh "${USER}@${HOST}" "mkdir -p '${DEST}'"

rsync -avzh --partial --progress ${DRY} \
  --exclude='.git/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.ipynb_checkpoints/' \
  --exclude='.DS_Store' \
  --exclude='structure_disorder_dynamics.pdf' \
  --exclude='meeting_notes/' \
  --exclude='paper/' \
  --exclude='proposal/' \
  --exclude='literature/' \
  --exclude='results/' \
  --exclude='plots/' \
  --exclude='logs/' \
  "${SRC}" "${USER}@${HOST}:${DEST}/"

if [[ -n "${DRY}" ]]; then
  echo
  echo "^ DRY RUN only — nothing was transferred. Re-run with --go to sync for real."
fi
