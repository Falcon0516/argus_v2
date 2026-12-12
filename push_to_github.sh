#!/usr/bin/env bash
# =============================================================================
# Project ARGUS v2.0 — one-shot Git setup & push
#   1. writes a .gitignore (derived from ARGUS_COMPLETE_PROJECT_REPORT.md)
#   2. initialises the git repo (if needed)
#   3. adds the remote "origin"
#   4. runs safety checks (secrets, huge files, nested repos)
#   5. commits and pushes
#
# Usage (from anywhere):
#   chmod +x push_to_github.sh
#   ./push_to_github.sh                      # uses the folder this script lives in
#   ./push_to_github.sh /path/to/project     # or point it at the project root
#
# Optional env overrides:
#   REMOTE_URL, BRANCH, COMMIT_MSG
# =============================================================================
set -euo pipefail

REMOTE_URL="${REMOTE_URL:-https://github.com/Falcon0516/argus_v2.git}"
BRANCH="${BRANCH:-main}"
COMMIT_MSG="${COMMIT_MSG:-Initial commit: Project ARGUS v2.0}"
MAX_FILE_MB=95   # GitHub rejects files > 100 MB

PROJECT_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

command -v git >/dev/null 2>&1 || die "git is not installed."
[ -d "$PROJECT_DIR" ] || die "Project directory not found: $PROJECT_DIR"
cd "$PROJECT_DIR"
say "Project root: $(pwd)"
printf 'Is this the ARGUS project folder you want to push? [y/N] '
read -r ok || ok="n"
case "$ok" in [Yy]*) ;; *) die "Aborted. Run the script from inside the ARGUS project folder, or pass its path." ;; esac

# -----------------------------------------------------------------------------
# 1. .gitignore
# -----------------------------------------------------------------------------
say "Writing .gitignore"
if [ -f .gitignore ]; then
  cp .gitignore .gitignore.bak
  warn "Existing .gitignore backed up to .gitignore.bak"
fi

cat > .gitignore <<'EOF'
# =============================================================================
# Project ARGUS v2.0 — .gitignore
# =============================================================================

# ---------- 1. SECRETS (never commit these) ----------------------------------
keys.json                 # 20 live Groq API keys
**/keys.json
.env
.env.*
!.env.example
*.env
*.pem
*.key
secrets/
credentials*.json

# ---------- 2. RUNTIME DATA (generated while ARGUS runs) ---------------------
# SQLite WAL store + persisted camera slots
data/*
!data/.gitkeep
*.db
*.db-wal
*.db-shm
*.sqlite
*.sqlite3

# Forensic evidence JPEGs (annotated frames, crops, suppressed false positives)
evidence/*
!evidence/.gitkeep

# Police-search uploads, reference faces, exported dossiers
uploads/
dossiers/
demo_data/suspect_ref.*
Argus/person-reid-search/target_person.*

# ---------- 3. PYTHON --------------------------------------------------------
.venv/
venv/
env/
**/.venv/
__pycache__/
*.py[cod]
*.egg-info/
.eggs/
build/
dist/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/
.ipynb_checkpoints/

# ---------- 4. NODE / NEXT.JS DASHBOARD --------------------------------------
node_modules/
**/node_modules/
dashboard/.next/
dashboard/out/
.next/
.vercel/
*.tsbuildinfo
next-env.d.ts
npm-debug.log*
yarn-debug.log*
yarn-error.log*
pnpm-debug.log*

# ---------- 5. MODEL WEIGHTS & ML CACHES (large binaries) --------------------
# weapon.pt, fire_smoke.pt, shoplifting.pt, yolov8n.pt, yolov8s-worldv2.pt, ...
# Remove a line below (or use Git LFS) if you DO want specific weights in the repo.
*.pt
*.pth
*.onnx
*.engine
*.mlmodel
*.mlpackage/
*.weights
*.safetensors
*.ckpt
*.h5
.insightface/
.cache/
.torch/

# ---------- 6. VIDEO / MEDIA TEST FILES (large) ------------------------------
# test_feed.mp4, sample_video.mp4, demo_data/*.mp4 (symlinks), RTSP loops
*.mp4
*.avi
*.mov
*.mkv
*.webm
*.ts.bak

# ---------- 7. LOGS, PIDS, TEMP ----------------------------------------------
*.log
logs/
*.pid
*.tmp
*.swp
*.bak
.gitignore.bak
tmp/

# ---------- 8. OS / EDITOR ---------------------------------------------------
.DS_Store
.AppleDouble
.LSOverride
._*
Thumbs.db
.idea/
.vscode/
*.code-workspace

# ---------- 9. NESTED GIT METADATA (backed up by push_to_github.sh) ----------
.git_nested_backup
EOF

# keep empty runtime dirs in the repo so the app finds them after a clone
mkdir -p data evidence
touch data/.gitkeep evidence/.gitkeep

# -----------------------------------------------------------------------------
# 2. Nested git repos (e.g. live-vlm-webui cloned from upstream)
# -----------------------------------------------------------------------------
say "Checking for nested git repositories"
NESTED=()
while IFS= read -r -d '' g; do NESTED+=("$g"); done < <(
  find . -mindepth 2 \( -name node_modules -o -name .venv -o -name .git_nested_backup \) -prune -o \
         -name .git -print0 2>/dev/null
)

if [ "${#NESTED[@]}" -gt 0 ]; then
  warn "Found nested .git entries. Git would treat those folders as empty submodules"
  warn "and NOT upload their source code:"
  for g in "${NESTED[@]}"; do echo "    $g"; done
  printf 'Rename them to .git_nested_backup (reversible, gitignored) so the files get pushed? [Y/n] '
  read -r ans || ans="y"
  case "${ans:-y}" in
    [Nn]*) die "Aborted. Nested repos would be pushed as empty folders. Re-run and answer Y, or check you are in the right project folder." ;;
    *)
      for g in "${NESTED[@]}"; do
        mv "$g" "$(dirname "$g")/.git_nested_backup"
        echo "    moved $g -> $(dirname "$g")/.git_nested_backup"
      done
      ;;
  esac
fi

# -----------------------------------------------------------------------------
# 3. git init + remote
# -----------------------------------------------------------------------------
say "Initialising repository"
if [ ! -d .git ]; then
  git init -q
  echo "    initialised new repo"
else
  echo "    repo already initialised"
fi
git symbolic-ref HEAD "refs/heads/$BRANCH"

say "Configuring remote 'origin' -> $REMOTE_URL"
if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$REMOTE_URL"
else
  git remote add origin "$REMOTE_URL"
fi
git remote -v

# -----------------------------------------------------------------------------
# 4. Stage + safety checks
# -----------------------------------------------------------------------------
say "Staging files"
git add -A

say "Running safety checks on staged files"

# 4a. secrets that must never be staged
BAD_STAGED="$(git diff --cached --name-only | grep -E '(^|/)(keys\.json|\.env(\..*)?|.*\.pem|.*\.key)$' | grep -v '\.env\.example$' || true)"
if [ -n "$BAD_STAGED" ]; then
  git reset -q
  die "Secret files are staged:\n$BAD_STAGED\nFix .gitignore and re-run."
fi

# 4b. Groq-style API keys hard-coded inside any staged text file
if git grep --cached -I -l -E 'gsk_[A-Za-z0-9]{20,}' >/tmp/argus_secret_hits.txt 2>/dev/null; then
  git reset -q
  die "Possible Groq API key (gsk_...) found in:\n$(cat /tmp/argus_secret_hits.txt)\nRemove it, then re-run."
fi

# 4c. files too big for GitHub
LIMIT=$(( MAX_FILE_MB * 1024 * 1024 ))
TOO_BIG=""
while IFS= read -r -d '' f; do
  [ -L "$f" ] && continue
  [ -f "$f" ] || continue
  sz=$(wc -c < "$f" | tr -d ' ')
  if [ "$sz" -gt "$LIMIT" ]; then TOO_BIG+="    $f ($(( sz / 1024 / 1024 )) MB)"$'\n'; fi
done < <(git diff --cached --name-only -z)
if [ -n "$TOO_BIG" ]; then
  git reset -q
  die "Files exceed ${MAX_FILE_MB} MB (GitHub limit is 100 MB):\n${TOO_BIG}Add them to .gitignore or use Git LFS."
fi
echo "    OK: no secrets, no oversized files staged"

echo
echo "    Files to be committed: $(git diff --cached --name-only | wc -l | tr -d ' ')"

# -----------------------------------------------------------------------------
# 5. Commit
# -----------------------------------------------------------------------------
say "Committing"
if git diff --cached --quiet; then
  echo "    nothing new to commit"
else
  git commit -q -m "$COMMIT_MSG"
  git log --oneline -1
fi

# -----------------------------------------------------------------------------
# 6. Sync with remote (in case the GitHub repo already has a README/license)
# -----------------------------------------------------------------------------
say "Checking remote for existing '$BRANCH'"
if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
  echo "    remote already has '$BRANCH' — merging it in first"
  if ! git pull origin "$BRANCH" --allow-unrelated-histories --no-rebase --no-edit; then
    die "Merge conflict while pulling remote '$BRANCH'. Resolve it, commit, then run: git push -u origin $BRANCH"
  fi
else
  echo "    remote is empty — nothing to merge"
fi

# -----------------------------------------------------------------------------
# 7. Push
# -----------------------------------------------------------------------------
say "Pushing to origin/$BRANCH"
git push -u origin "$BRANCH"

say "Done. Repository: ${REMOTE_URL%.git}"
echo "    (Reminder: model weights *.pt and sample *.mp4 were NOT pushed — see .gitignore.)"
