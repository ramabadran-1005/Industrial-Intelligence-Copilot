# Industrial Intelligence Copilot — Operations Guide

## 1. Environment

- Repository: Industrial-Intelligence-Copilot
- Working branch: cloud-dev
- Python environment: .venv
- Dashboard: Streamlit
- Database: SQLite
- Backup destination: Google Drive

## 2. Start the application

    ./scripts/iic-start.sh

Open the forwarded port 8501 in Codespaces.

## 3. Backup

Ensure the rclone configuration is installed:

    rclone listremotes

Expected remote:

    drive IIC:

Run:

    ./scripts/iic-backup.sh

The script archives data and results, snapshots SQLite,
generates a SHA-256 checksum and uploads to Google Drive.

## 4. Recovery test

List available backups:

    rclone lsf "drive IIC:Industrial-Intelligence-Copilot-Storage"

Test a restore:

    ./scripts/iic-restore-test.sh BACKUP_ARCHIVE_NAME

Recovery is extracted into a separate directory.
It does not overwrite the active project.

## 5. Git synchronization

Before editing:

    git status
    git pull --rebase origin cloud-dev

After editing:

    git add .
    git diff --cached
    git commit -m "Describe your change"
    git push origin cloud-dev

Never commit credentials, tokens, .venv, or backup archives.

## 6. Moving to another computer

1. Sign in to GitHub.
2. Open the Industrial-Intelligence-Copilot repository.
3. Create or open a Codespace on cloud-dev.
4. Wait for environment setup.
5. Configure the rclone secret if needed.
6. Restore the latest backup if data/results are absent.
7. Start using ./scripts/iic-start.sh.

## 7. Important storage distinction

GitHub stores source code and configuration.
Codespaces provides remote development compute.
Google Drive stores backup archives.

A stopped or deleted Codespace is not a substitute
for a durable backup.

## 8. Safety

- Never overwrite the only good backup.
- Never run a restore directly over active data.
- Verify checksums before extraction.
- Keep credentials out of Git.
- Back up before major changes.
