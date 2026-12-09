#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../offline"

sha256sum -c images.tar.gz.sha256
docker load -i images.tar.gz
