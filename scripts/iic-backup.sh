#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE="drive IIC:Industrial-Intelligence-Copilot-Storage"
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

for item in data results; do
    if [[ ! -d "$item" ]]; then
        echo "ERROR: Missing $item directory"
        exit 1
    fi
done

if ! rclone lsd "$REMOTE" >/dev/null; then
    echo "ERROR: Google Drive connection failed"
    exit 1
fi

STAMP="$(date -u +%Y%m%d-%H%M%S)"
NAME="IIC-full-backup-${STAMP}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/package/data" "$WORK/package/results"

# Copy the original data files.
cp -a data/. "$WORK/package/data/"
cp -a results/. "$WORK/package/results/"

# Create a transactionally consistent SQLite snapshot.
if [[ -f data/experiments.db ]]; then
    python - "$WORK/package/data/experiments.db" <<'PY'
import sqlite3
import sys

destination = sys.argv[1]
source = sqlite3.connect("data/experiments.db")
target = sqlite3.connect(destination)

try:
    source.backup(target)
    result = target.execute("PRAGMA integrity_check").fetchone()[0]
    if result != "ok":
        raise RuntimeError(f"SQLite integrity check failed: {result}")
finally:
    target.close()
    source.close()

print("SQLite snapshot verified.")
PY
fi

# Record backup metadata.
cat > "$WORK/package/BACKUP-MANIFEST.txt" <<MANIFEST
Project: Industrial Intelligence Copilot
Created UTC: ${STAMP}
Git branch: $(git branch --show-current)
Git commit: $(git rev-parse HEAD)
Contents: data/ and results/
MANIFEST

mkdir -p backups

tar -czf "backups/${NAME}.tar.gz" \
    -C "$WORK" package

(
    cd backups
    sha256sum "${NAME}.tar.gz" > "${NAME}.tar.gz.sha256"
)

echo "===== LOCAL VERIFICATION ====="
(cd backups && sha256sum -c "${NAME}.tar.gz.sha256")

echo "===== UPLOADING TO GOOGLE DRIVE ====="
rclone copyto \
    "backups/${NAME}.tar.gz" \
    "${REMOTE}/${NAME}.tar.gz"

rclone copyto \
    "backups/${NAME}.tar.gz.sha256" \
    "${REMOTE}/${NAME}.tar.gz.sha256"

echo "===== REMOTE VERIFICATION ====="
rclone check \
    "backups/${NAME}.tar.gz" \
    "$REMOTE" \
    --one-way

echo "===== BACKUP COMPLETE ====="
echo "Archive: backups/${NAME}.tar.gz"
echo "Remote: ${REMOTE}/${NAME}.tar.gz"
