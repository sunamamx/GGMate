#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${GGMATE_APP_DIR:-/opt/ggmate}"
BRANCH="${GGMATE_BRANCH:-main}"
SERVICE_NAME="${GGMATE_SERVICE:-ggmate}"
HEALTH_URL="${GGMATE_HEALTH_URL:-http://192.168.31.174:8020/health}"
VENV_PIP="${APP_DIR}/.venv/bin/pip"

cd "${APP_DIR}"

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "[deploy] ERROR: Working tree in ${APP_DIR} has uncommitted changes:" >&2
  git status --short >&2
  exit 1
fi

PREV_COMMIT="$(git rev-parse HEAD)"
echo "[deploy] Current commit: ${PREV_COMMIT}"

git fetch origin "${BRANCH}"
TARGET_COMMIT="$(git rev-parse "origin/${BRANCH}")"

if [[ "${PREV_COMMIT}" == "${TARGET_COMMIT}" && "${FORCE_RESTART:-0}" != "1" ]]; then
  echo "[deploy] Already up to date (${TARGET_COMMIT}); checking service health..."
  curl --noproxy '*' -fsS "${HEALTH_URL}"
  echo ""
  exit 0
fi

echo "[deploy] Updating ${PREV_COMMIT} -> ${TARGET_COMMIT}"
git pull --ff-only origin "${BRANCH}"

if git diff --name-only "${PREV_COMMIT}" "${TARGET_COMMIT}" | grep -qx "pyproject.toml"; then
  echo "[deploy] pyproject.toml changed; updating editable install..."
  if ! "${APP_DIR}/.venv/bin/python" -c "import hatchling" 2>/dev/null; then
    echo "[deploy] Installing missing build backend hatchling..."
    "${VENV_PIP}" install "hatchling>=1.25.0"
  fi
  "${VENV_PIP}" install --no-build-isolation -e .
fi

rollback() {
  echo "[deploy] Health check failed! Rolling back to ${PREV_COMMIT}..." >&2
  git reset --hard "${PREV_COMMIT}"
  sudo systemctl restart "${SERVICE_NAME}" || true
  exit 1
}

echo "[deploy] Restarting ${SERVICE_NAME}..."
sudo systemctl restart "${SERVICE_NAME}"

for i in $(seq 1 20); do
  if curl --noproxy '*' -fsS "${HEALTH_URL}" > /tmp/ggmate_health.json 2>/dev/null; then
    echo "[deploy] Health check passed on attempt ${i}:"
    cat /tmp/ggmate_health.json
    echo ""
    rm -f /tmp/ggmate_health.json
    exit 0
  fi
  sleep 1
done

rollback
