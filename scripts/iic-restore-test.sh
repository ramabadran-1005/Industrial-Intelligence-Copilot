#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

REMOTE="drive IIC:Industrial-Intelligence-Copilot-Storage"
ARCHIVE="${1:-}"

if [[ -z "$ARCHIVE" ]]; then
    echo "Usage: $0 BACKUP_ARCHIVE_NAME"
    exit 1
fi

DEST="$ROOT/backups/restore-test-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$DEST"

echo "===== DOWNLOADING BACKUP ====="

rclone copyto \
    "${REMOTE}/${ARCHIVE}" \
    "$DEST/$ARCHIVE"

rclone copyto \
    "${REMOTE}/${ARCHIVE}.sha256" \
    "$DEST/${ARCHIVE}.sha256"

echo "===== VERIFYING CHECKSUM ====="

(cd "$DEST" && sha256sum -c "${ARCHIVE}.sha256")

echo "===== EXTRACTING ====="

mkdir "$DEST/extracted"
tar -xzf "$DEST/$ARCHIVE" -C "$DEST/extracted"

PACKAGE="$DEST/extracted/package"

test -f "$PACKAGE/data/experiments.db"
test -f "$PACKAGE/data/motor_dataset_v2.csv"

echo "===== DATABASE INTEGRITY ====="

python - "$PACKAGE/data/experiments.db" <<'PY'
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
print("SQLite:", db.execute("PRAGMA integrity_check").fetchone()[0])
print("Tables:", [
    row[0] for row in
    db.execute("SELECT name FROM sqlite_master WHERE type='table'")
])
db.close()
PY

echo "===== RESTORE CONTENTS ====="
find "$PACKAGE" -maxdepth 3 -type f

echo "===== RESTORE TEST PASSED ====="
echo "Recovered files: $PACKAGE"
