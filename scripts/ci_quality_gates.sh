#!/usr/bin/env bash
# ci_quality_gates.sh — Unified local & CI quality gates:
#   1) C++ redundant-copy & performance anti-pattern ratchet (clang-tidy)
#   2) C++ memory safety (ASan + UBSan; + LSan on Linux)
#   3) C++ native heap leak check (macOS leaks --atExit on RelWithDebInfo)
#   4) C# Avalonia editor anti-leak & GC allocation guards + Roslyn build + GC leak tests
#   5) Headless C++ CPU & peak-RSS microbenchmark report
#
# Usage:
#   ./scripts/ci_quality_gates.sh --diff [base_ref]   # Fast incremental check (pre-push / PR)
#   ./scripts/ci_quality_gates.sh --csharp            # C# guards + Roslyn build + GC leak tests
#   ./scripts/ci_quality_gates.sh --asan              # Build & run isolated ASan+UBSan core suite
#   ./scripts/ci_quality_gates.sh --leaks             # macOS leaks --atExit on isolated RelWithDebInfo
#   ./scripts/ci_quality_gates.sh --perf              # Headless CPU & peak-RSS perf report
#   ./scripts/ci_quality_gates.sh --full              # Full clang-tidy + C# guards + ASan + leaks
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:---diff}"
BASE_REF="${2:-}"

CORE_UNIT_TARGETS=(
  Engine
  HashBenchmark
  TestParticles
  TestEntityIdentityRegistry
  TestNaniteStreamingManager
  StandaloneRHI_Test
  StandaloneRHI_Resource_Test
  StandaloneRHI_Allocator_Test
  StandaloneRHI_GarbageCollector_Test
  StandaloneRHI_AdaptiveMemoryPool_Test
  StandaloneRHI_BatchRenderer_Test
  StandaloneRHI_MultiThreadedCommandGenerator_Test
  TestPhysicsSimulation
  TestPhysicsComponents
  TestPhysicsJoints
  TestPhysicsCharacter
  TestNavigationPath
  TestNavigationRuntime
  TestAudioSpatial
  UnitRHIResourceLedger
  UnitMemoryPressure
  UnitAssetJobLifetime
  UnitP2GeometryPagePool
  UnitP1OnDemandLifecycle
  UnitTransformHierarchy
  UnitSparseParticleVolume
  UnitTestAnimationRuntime
  UnitTestAnimKinematics
  UnitTestIK
  UnitTestUiRuntime
  UnitMetalEncoderTiming
  UnitWorldLightGrid
  UnitVTStreamingQueue
)

step() { printf '\n=== [quality-gates] %s ===\n' "$1" >&2; }

ensure_compile_db() {
  local db_dir="$ROOT/Darwin/DiagCompileDB"
  if [ "$(uname -s)" != "Darwin" ]; then
    db_dir="$ROOT/build-tidy"
  fi
  if [ ! -f "$db_dir/compile_commands.json" ]; then
    step "Configuring isolated CompileDB ($db_dir)"
    local gen_args=()
    command -v ninja >/dev/null 2>&1 && gen_args=(-G Ninja)
    cmake -S "$ROOT" -B "$db_dir" "${gen_args[@]}" \
      -DCMAKE_BUILD_TYPE=Debug \
      -DPRIMAL_ISOLATED_OUTPUTS=ON \
      -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >/dev/null
  fi
  echo "$db_dir"
}

run_clang_tidy_diff() {
  local db_dir
  db_dir="$(ensure_compile_db)"
  step "C++ clang-tidy copy/performance ratchet (diff)"
  if [ -n "$BASE_REF" ]; then
    python3 "$ROOT/scripts/check_cpp_clang_tidy.py" --compile-db "$db_dir" --diff "$BASE_REF"
  else
    python3 "$ROOT/scripts/check_cpp_clang_tidy.py" --compile-db "$db_dir" --diff
  fi
}

run_clang_tidy_full() {
  local db_dir
  db_dir="$(ensure_compile_db)"
  step "C++ clang-tidy copy/performance ratchet (full)"
  python3 "$ROOT/scripts/check_cpp_clang_tidy.py" --compile-db "$db_dir" --full
}

run_csharp_gates() {
  local cfg="${PRIMAL_CSHARP_CONFIG:-DebugEditor}"
  step "C# static editor anti-leak & GC guards"
  if [ "$MODE" = "--diff" ]; then
    if [ -n "$BASE_REF" ]; then
      python3 "$ROOT/scripts/check_csharp_editor_guards.py" --diff "$BASE_REF"
    else
      python3 "$ROOT/scripts/check_csharp_editor_guards.py" --diff
    fi
  else
    python3 "$ROOT/scripts/check_csharp_editor_guards.py" --full
  fi

  if [ "${SKIP_DOTNET_TEST:-0}" != "1" ]; then
    step "C# Roslyn build + GC leak regression tests (${cfg})"
    dotnet build "$ROOT/PrimalEditor_Avalonia.Tests/PrimalEditor_Avalonia.Tests.csproj" \
      -c "$cfg" --nologo -v minimal
    dotnet test "$ROOT/PrimalEditor_Avalonia.Tests/PrimalEditor_Avalonia.Tests.csproj" \
      -c "$cfg" --no-build --filter "FullyQualifiedName~MemoryLeakGuardTests" --nologo
  fi
}

run_asan_suite() {
  local build_dir="$ROOT/Darwin/DiagASan"
  local detect_leaks="0"
  if [ "$(uname -s)" != "Darwin" ]; then
    build_dir="$ROOT/build-asan"
    detect_leaks="1"
  fi
  step "C++ ASan + UBSan (+ LSan=${detect_leaks}) build & run ($build_dir)"
  local gen_args=()
  command -v ninja >/dev/null 2>&1 && gen_args=(-G Ninja)
  if [ ! -f "$build_dir/CMakeCache.txt" ]; then
    cmake -S "$ROOT" -B "$build_dir" "${gen_args[@]}" \
      -DCMAKE_BUILD_TYPE=Debug \
      -DPRIMAL_ISOLATED_OUTPUTS=ON \
      -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
      -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
      -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
      -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined"
  fi
  local jobs
  jobs="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  cmake --build "$build_dir" --parallel "$jobs" --target "${CORE_UNIT_TARGETS[@]}"

  export ASAN_OPTIONS="detect_leaks=${detect_leaks}:halt_on_error=1:symbolize=1"
  export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
  if [ -x /opt/homebrew/opt/llvm/bin/llvm-symbolizer ]; then
    export ASAN_SYMBOLIZER_PATH=/opt/homebrew/opt/llvm/bin/llvm-symbolizer
  elif [ -x /opt/homebrew/Cellar/llvm/20.1.5/bin/llvm-symbolizer ]; then
    export ASAN_SYMBOLIZER_PATH=/opt/homebrew/Cellar/llvm/20.1.5/bin/llvm-symbolizer
  fi

  local failed=0
  local count=0
  for t in "${CORE_UNIT_TARGETS[@]}"; do
    [ "$t" = "Engine" ] && continue
    local bin=""
    for cand in \
      "$build_dir/Tests/UnitTests/$t" \
      "$build_dir/artifacts/Debug/$t" \
      "$build_dir/EngineTest/UnitTests/$t"; do
      if [ -x "$cand" ]; then bin="$cand"; break; fi
    done
    if [ -z "$bin" ]; then
      echo "  [SKIP] $t (binary not found)"
      continue
    fi
    count=$((count + 1))
    if ( cd "$(dirname "$bin")" && "$bin" >/dev/null 2>&1 ); then
      echo "  [PASS] $t"
    else
      echo "  [FAIL] $t — re-running with diagnostics:"
      ( cd "$(dirname "$bin")" && "$bin" ) || true
      failed=$((failed + 1))
    fi
  done
  echo "[asan] Completed $count targets, failures=$failed"
  [ "$failed" -eq 0 ]
}

run_macos_leaks() {
  if [ "$(uname -s)" != "Darwin" ]; then
    echo "[leaks] Non-macOS host — leak detection is covered by Linux LSan in --asan."
    return 0
  fi
  local build_dir="$ROOT/Darwin/DiagProfile"
  step "macOS leaks --atExit check ($build_dir)"
  local gen_args=()
  command -v ninja >/dev/null 2>&1 && gen_args=(-G Ninja)
  if [ ! -f "$build_dir/CMakeCache.txt" ]; then
    cmake -S "$ROOT" -B "$build_dir" "${gen_args[@]}" \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DPRIMAL_ISOLATED_OUTPUTS=ON
  fi
  local jobs
  jobs="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  cmake --build "$build_dir" --parallel "$jobs" --target "${CORE_UNIT_TARGETS[@]}"

  local failed=0
  for t in "${CORE_UNIT_TARGETS[@]}"; do
    [ "$t" = "Engine" ] && continue
    local bin=""
    for cand in "$build_dir/Tests/UnitTests/$t" "$build_dir/artifacts/RelWithDebInfo/$t"; do
      if [ -x "$cand" ]; then bin="$cand"; break; fi
    done
    [ -z "$bin" ] && continue
    local out
    out="$( cd "$(dirname "$bin")" && MallocStackLogging=lite leaks --atExit -- "$bin" 2>&1 || true )"
    if echo "$out" | grep -qE '0 leaks for 0 total leaked bytes'; then
      echo "  [CLEAN] $t"
    elif echo "$out" | grep -qE '[1-9][0-9]* leaks? for'; then
      echo "  [LEAK]  $t"
      echo "$out" | grep -E 'leaks? for|Leak:' | head -n 10
      failed=$((failed + 1))
    else
      echo "  [INFO]  $t (no leaks summary line emitted)"
    fi
  done
  [ "$failed" -eq 0 ]
}

run_perf() {
  local build_dir="$ROOT/Darwin/DiagProfile"
  [ "$(uname -s)" != "Darwin" ] && build_dir="$ROOT/build-perf"
  step "Headless C++ CPU & peak-RSS benchmark ($build_dir)"
  python3 "$ROOT/scripts/check_cpp_perf_budget.py" --build-dir "$build_dir"
}

case "$MODE" in
  --diff)
    run_clang_tidy_diff
    SKIP_DOTNET_TEST="${SKIP_DOTNET_TEST:-1}" run_csharp_gates
    ;;
  --csharp)
    run_csharp_gates
    ;;
  --asan)
    run_asan_suite
    ;;
  --leaks)
    run_macos_leaks
    ;;
  --perf)
    run_perf
    ;;
  --full)
    run_clang_tidy_full
    run_csharp_gates
    run_asan_suite
    run_macos_leaks
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    echo "Usage: $0 [--diff [base_ref]|--csharp|--asan|--leaks|--perf|--full]" >&2
    exit 2
    ;;
esac

printf '\nQUALITY GATES PASSED (%s)\n' "$MODE" >&2
