#!/usr/bin/env bash
# OpenDub Linux launcher — active versioned runtime (portable updates) -> previous -> legacy ->
# .venv (if present) -> python3.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "$DIR/runtime" ]; then
  for ptr in active.txt previous.txt; do
    if [ -f "$DIR/runtime/$ptr" ]; then
      RTID="$(head -n 1 "$DIR/runtime/$ptr" | tr -d '\r\n')"
      if [ -n "$RTID" ] && [ -x "$DIR/runtime/runtimes/$RTID/python/bin/python3" ]; then
        exec "$DIR/runtime/runtimes/$RTID/python/bin/python3" "$DIR/opendub.pyw" "$@"
      fi
      if [ -n "$RTID" ] && [ -x "$DIR/runtime/runtimes/$RTID/python/bin/python" ]; then
        exec "$DIR/runtime/runtimes/$RTID/python/bin/python" "$DIR/opendub.pyw" "$@"
      fi
    fi
  done
  if [ -x "$DIR/runtime/python/bin/python3" ]; then
    exec "$DIR/runtime/python/bin/python3" "$DIR/opendub.pyw" "$@"
  fi
fi
if [ -x "$DIR/.venv/bin/python3" ]; then
  exec "$DIR/.venv/bin/python3" "$DIR/opendub.pyw" "$@"
fi
exec python3 "$DIR/opendub.pyw" "$@"
