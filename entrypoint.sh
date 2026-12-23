#!/bin/sh
set -eu
src=${PHOTOSIEVE_SRC:-/opt/photosieve}
state=${PHOTOSIEVE_STATE:-/state}
if [ "${1:-}" = contract ]; then
	exec python -P -m photosieve.run contract
fi
cd "$state"
if [ ! -f params.yaml ]; then
	echo "photosieve: $state/params.yaml is missing; template: $src/params.yaml" >&2
	exit 2
fi
if [ ! -s export/manifest.tsv ]; then
	echo "photosieve: $state/export/manifest.tsv is missing or empty" >&2
	exit 2
fi
exec python -P -m photosieve.run "$@"
