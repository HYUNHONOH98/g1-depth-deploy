#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p offline
archive=$(mktemp offline/images.tar.gz.XXXXXX)
trap 'rm -f -- "$archive"' EXIT
docker save g1-depth-deploy:php-d435i g1-depth-sim:php-d435i | gzip -1 > "$archive"
chmod 644 "$archive"
mv -- "$archive" offline/images.tar.gz
(cd offline && sha256sum images.tar.gz > images.tar.gz.sha256)
