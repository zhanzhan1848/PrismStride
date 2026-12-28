#!/usr/bin/env bash
# Installs repository-tracked git hooks (.githooks/) for this local clone.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
chmod +x "$ROOT/.githooks/pre-push" \
  "$ROOT/scripts/ci_quality_gates.sh" \
  "$ROOT/scripts/check_cpp_clang_tidy.py" \
  "$ROOT/scripts/check_csharp_editor_guards.py" \
  "$ROOT/scripts/check_cpp_perf_budget.py"

git -C "$ROOT" config core.hooksPath .githooks
echo "Git hooks enabled: core.hooksPath -> .githooks"
echo "Active pre-push hook: $ROOT/.githooks/pre-push"
echo "Tip: bypass in emergencies with SKIP_PRE_PUSH_GATES=1 git push"
