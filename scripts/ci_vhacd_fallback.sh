#!/usr/bin/env bash
# CI helper: materialize third_party/VHACD when the superproject pin is unreachable.
#
# The superproject pins third_party/VHACD at 093505cc9d... which does not exist
# on https://github.com/Unity-Technologies/VHACD.git. Fall back to the upstream
# HEAD commit 854b3d820901804c338365c63f067ad7f1c4b9c0 so fresh CI runners can
# build ContentTools/modules/collision cleanly.
#
# Usage: run from the repository root after checkout.

set -euo pipefail

PIN="093505cc9d"
FALLBACK="854b3d820901804c338365c63f067ad7f1c4b9c0"
UPSTREAM="https://github.com/Unity-Technologies/VHACD.git"

if [ -f "third_party/VHACD/src/VHACD_Lib/public/VHACD.h" ] && [ -f "third_party/VHACD/src/VHACD_Lib/src/VHACD.cpp" ]; then
  echo "VHACD already materialized; nothing to do"
  exit 0
fi

echo "::warning::VHACD pin ${PIN} is unavailable on upstream; falling back to ${FALLBACK}"
rm -rf third_party/VHACD
mkdir -p third_party/VHACD
git -C third_party/VHACD init -q
git -C third_party/VHACD remote add origin "${UPSTREAM}"
git -C third_party/VHACD fetch --depth 1 origin "${FALLBACK}"
git -C third_party/VHACD checkout --detach --force FETCH_HEAD
test -f "third_party/VHACD/src/VHACD_Lib/public/VHACD.h"
test -f "third_party/VHACD/src/VHACD_Lib/src/VHACD.cpp"
echo "VHACD fallback materialized at ${FALLBACK}"
