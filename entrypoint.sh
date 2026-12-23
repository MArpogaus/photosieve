#!/bin/sh
set -eu
[ "${1:-}" = contract ] || cd "${PHOTOSIEVE_STATE:-/state}"
exec python -P -m photosieve.run "$@"
