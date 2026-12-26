#!/bin/zsh
set -eu
cd "$(dirname "$0")"
ready() {
  curl -fsS --max-time 2 http://127.0.0.1:8018/health >/dev/null 2>&1 &&
  curl -fsS --max-time 2 http://127.0.0.1:5182/ >/dev/null 2>&1
}
if ready; then
  open http://127.0.0.1:5182/
  exit 0
fi
(
  for attempt in {1..90}; do
    if ready; then
      open http://127.0.0.1:5182/
      exit
    fi
    sleep 1
  done
) &
exec .venv/bin/python scripts/run_pilot.py --demo
