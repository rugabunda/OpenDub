#!/usr/bin/env bash
# OpenDub Linux launcher — uses .venv (if present) or python3.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -x "$DIR/.venv/bin/python3" ]; then
  exec "$DIR/.venv/bin/python3" "$DIR/opendub.pyw" "$@"
fi
exec python3 "$DIR/opendub.pyw" "$@"
