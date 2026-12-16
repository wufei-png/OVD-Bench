#!/usr/bin/env bash
# The repository is mounted at /work. Keep large wheel and package caches out of image layers.
set -euo pipefail
export UV_SYSTEM_CERTS=true UV_HTTP_TIMEOUT=600 UV_CACHE_DIR="$PWD/.work/uv-cache"
mkdir -p .work
if ! test -x .work/tools/bin/uv; then
  python3 -m pip install --disable-pip-version-check --target .work/tools uv==0.13.16
fi
key=$(cat requirements.txt excludes.txt Dockerfile | sha256sum | cut -c1-16)
deps="$PWD/.work/deps-$key"
if ! test -f "$deps/.ready"; then
  .work/tools/bin/uv pip install --python "$(command -v python3)" --target "$deps" \
    --index-url https://pypi.org/simple --excludes excludes.txt -r requirements.txt
  touch "$deps/.ready"
fi
export PYTHONPATH="$deps"
exec python3 run.py "$@"
