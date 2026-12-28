#!/usr/bin/env python3
"""C++ redundant-copy & performance ratchet gate powered by clang-tidy.

Modes:
  --diff [BASE_REF]    Scan only modified Engine/ & EngineDLL/ TUs (PR / push / pre-push).
                       Fails if any scanned file introduces warnings above the baseline.
  --full               Scan all Engine/ & EngineDLL/ TUs and enforce full-repo ratchet.
  --update-baseline    Write current --full findings to scripts/baselines/clang_tidy_baseline.json.

Ratchet matching keys by (file, check, message) with multiplicity so unrelated line-number
shifts never cause flaky failures, while any newly introduced redundant copy or bugprone
move immediately fails the gate.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_BASELINE = os.path.join(ROOT, "scripts", "baselines", "clang_tidy_baseline.json")
WARN_RE = re.compile(r"^([^:\n]+):(\d+):(\d+): warning: (.+?) \[([^\]]+)\]$")
SCOPED_PREFIXES = ("Engine/", "EngineDLL/")


def find_clang_tidy(explicit: str | None) -> str:
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("CLANG_TIDY"):
        candidates.append(os.environ["CLANG_TIDY"])
    for name in ("clang-tidy", "clang-tidy-20", "clang-tidy-19", "clang-tidy-18"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    if platform.system() == "Darwin":
        candidates.append("/opt/homebrew/opt/llvm/bin/clang-tidy")
        candidates.extend(sorted(glob.glob("/opt/homebrew/Cellar/llvm/*/bin/clang-tidy"), reverse=True))
        candidates.append("/usr/local/opt/llvm/bin/clang-tidy")
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    sys.exit("ERROR: clang-tidy not found. Set CLANG_TIDY or install llvm (brew install llvm / apt install clang-tidy).")


def find_compile_db(explicit_dir: str | None) -> str:
    candidates = []
    if explicit_dir:
        candidates.append(os.path.join(explicit_dir, "compile_commands.json") if os.path.isdir(explicit_dir) else explicit_dir)
    for rel in (
        "Darwin/DiagCompileDB/compile_commands.json",
        "build-tidy/compile_commands.json",
        "build/compile_commands.json",
        "Darwin/Debug/compile_commands.json",
    ):
        candidates.append(os.path.join(ROOT, rel))
    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    sys.exit(
        "ERROR: compile_commands.json not found. Generate one with:\n"
        "  cmake -S . -B Darwin/DiagCompileDB -G Ninja -DPRIMAL_ISOLATED_OUTPUTS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
    )


def collect_scoped_entries(compile_db_path: str) -> dict[str, dict]:
    with open(compile_db_path, encoding="utf-8") as fh:
        entries = json.load(fh)
    by_rel: dict[str, tuple[dict, bool]] = {}
    for e in entries:
        fp = os.path.normpath(e["file"])
        try:
            rel = os.path.relpath(fp, ROOT).replace("\\", "/")
        except ValueError:
            continue
        if not rel.startswith(SCOPED_PREFIXES) or not rel.endswith(".cpp"):
            continue
        out_path = e.get("output", "").replace("\\", "/")
        is_primary = out_path.startswith("Engine/") or out_path.startswith("EngineDLL/")
        if rel not in by_rel or (is_primary and not by_rel[rel][1]):
            by_rel[rel] = (e, is_primary)
    return {k: v[0] for k, v in sorted(by_rel.items())}


def git_changed_files(base_ref: str | None) -> set[str]:
    changed: set[str] = set()
    cmds = []
    if base_ref:
        cmds.append(["git", "-C", ROOT, "diff", "--name-only", "--diff-filter=ACMR", f"{base_ref}...HEAD"])
        cmds.append(["git", "-C", ROOT, "diff", "--name-only", "--diff-filter=ACMR"])
        cmds.append(["git", "-C", ROOT, "diff", "--cached", "--name-only", "--diff-filter=ACMR"])
    else:
        cmds.append(["git", "-C", ROOT, "diff", "--name-only", "--diff-filter=ACMR", "HEAD"])
        cmds.append(["git", "-C", ROOT, "ls-files", "--others", "--exclude-standard"])
    for cmd in cmds:
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                line = line.strip().replace("\\", "/")
                if line:
                    changed.add(line)
    return changed


def select_diff_targets(
    scoped_entries: dict[str, dict],
    changed_files: set[str],
    max_header_dependents: int,
) -> list[str]:
    selected: set[str] = set()
    changed_headers: list[str] = []
    for rel in sorted(changed_files):
        if not rel.startswith(SCOPED_PREFIXES):
            continue
        if rel in scoped_entries:
            selected.add(rel)
        elif rel.endswith((".h", ".hpp", ".inl")):
            changed_headers.append(rel)

    # For modified headers, also include directly-including Engine/EngineDLL .cpp files (bounded)
    for hdr in changed_headers:
        basename = os.path.basename(hdr)
        # Prefer sibling .cpp first
        stem = os.path.splitext(hdr)[0] + ".cpp"
        if stem in scoped_entries:
            selected.add(stem)
        p = subprocess.run(
            ["git", "-C", ROOT, "grep", "-l", "--fixed-strings", basename, "--", "Engine", "EngineDLL"],
            capture_output=True,
            text=True,
        )
        added = 0
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                rel = line.strip().replace("\\", "/")
                if rel in scoped_entries and rel not in selected:
                    selected.add(rel)
                    added += 1
                    if added >= max_header_dependents:
                        break
    return sorted(selected)


def make_key(w: dict) -> tuple[str, str, str]:
    return (w["file"], w["check"], w["message"])


def load_baseline(path: str) -> Counter:
    if not os.path.isfile(path):
        return Counter()
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    counts: Counter = Counter()
    for item in data.get("entries", []):
        counts[(item["file"], item["check"], item["message"])] = int(item["count"])
    return counts


def save_baseline(path: str, warnings: list[dict], scanned_count: int) -> None:
    counts = Counter(make_key(w) for w in warnings)
    entries = [
        {"file": f, "check": c, "message": m, "count": n}
        for (f, c, m), n in sorted(counts.items())
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "schema_version": 1,
        "description": "Ratchet baseline for C++ clang-tidy copy/performance checks. Only allowed to shrink; never add regressions.",
        "scanned_tus": scanned_count,
        "total_warnings": sum(counts.values()),
        "entries": entries,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="C++ clang-tidy copy & performance ratchet gate")
    ap.add_argument("--compile-db", default=None, help="Path to compile_commands.json or build dir")
    ap.add_argument("--clang-tidy", default=None, help="Explicit path to clang-tidy binary")
    ap.add_argument("--baseline", default=DEFAULT_BASELINE, help="Baseline JSON path")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Scan all Engine/ and EngineDLL/ TUs")
    mode.add_argument("--diff", nargs="?", const="__WORKTREE__", default=None, metavar="BASE_REF",
                      help="Scan only modified TUs (optionally against BASE_REF, e.g. origin/dev)")
    ap.add_argument("--update-baseline", action="store_true", help="Update baseline file (requires --full)")
    ap.add_argument("--jobs", type=int, default=max(1, min(12, os.cpu_count() or 4)), help="Parallel workers")
    ap.add_argument("--max-header-dependents", type=int, default=25, help="Max dependent TUs per changed header in --diff mode")
    ap.add_argument("--strict-zero", action="store_true", help="Ignore baseline and fail on any warning")
    args = ap.parse_args()

    if args.update_baseline and not args.full:
        sys.exit("ERROR: --update-baseline requires --full")

    clang_tidy = find_clang_tidy(args.clang_tidy)
    compile_db = find_compile_db(args.compile_db)
    scoped_entries = collect_scoped_entries(compile_db)
    if not scoped_entries:
        sys.exit(f"ERROR: No Engine/ or EngineDLL/ translation units found in {compile_db}")

    is_diff = args.diff is not None and not args.full
    changed_files: set[str] = set()
    if is_diff:
        base_ref = None if args.diff == "__WORKTREE__" else args.diff
        changed_files = git_changed_files(base_ref)
        targets = select_diff_targets(scoped_entries, changed_files, args.max_header_dependents)
        if not targets:
            print("[clang-tidy] No Engine/ or EngineDLL/ C++ files changed — skipped (PASS).")
            return 0
    else:
        targets = sorted(scoped_entries.keys())

    extra_args: list[str] = []
    if platform.system() == "Darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        extra_args.extend([
            "--extra-arg=-isysroot", f"--extra-arg={sdk}",
            "--extra-arg-before=-isystem", f"--extra-arg-before={sdk}/usr/include/c++/v1",
            "--extra-arg=-DINFINITY=__builtin_inff()",
            '--extra-arg=-DNAN=__builtin_nanf("")',
        ])

    is_gha = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    t0 = time.time()
    print(
        f"[clang-tidy] tool={clang_tidy} mode={'diff' if is_diff else 'full'} "
        f"targets={len(targets)} jobs={args.jobs}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="primal_tidy_db_") as tmpdir:
        dedup_db = os.path.join(tmpdir, "compile_commands.json")
        with open(dedup_db, "w", encoding="utf-8") as fh:
            json.dump([scoped_entries[rel] for rel in targets], fh)

        def run_one(rel: str):
            abs_fp = os.path.join(ROOT, rel)
            cmd = [clang_tidy, "-p", tmpdir, "--config-file", os.path.join(ROOT, ".clang-tidy")] + extra_args + [abs_fp]
            p = subprocess.run(cmd, capture_output=True, text=True)
            warns = []
            parse_errs = 0
            for line in p.stdout.splitlines():
                m = WARN_RE.match(line)
                if m:
                    wfile, wline, wcol, wmsg, wcheck = m.groups()
                    wfile = os.path.normpath(wfile)
                    try:
                        wrel = os.path.relpath(wfile, ROOT).replace("\\", "/")
                    except ValueError:
                        continue
                    if wrel.startswith(SCOPED_PREFIXES):
                        warns.append({
                            "file": wrel,
                            "line": int(wline),
                            "col": int(wcol),
                            "message": wmsg,
                            "check": wcheck,
                        })
                elif ": error:" in line:
                    parse_errs += 1
            return rel, warns, parse_errs

        unique_warns: dict[tuple[str, int, int, str], dict] = {}
        parse_error_files: list[tuple[str, int]] = []
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            for rel, warns, errs in ex.map(run_one, targets):
                done += 1
                if errs > 0:
                    parse_error_files.append((rel, errs))
                for w in warns:
                    unique_warns[(w["file"], w["line"], w["col"], w["check"])] = w
                if done % 50 == 0 or done == len(targets):
                    print(f"  progress: {done}/{len(targets)} ({time.time() - t0:.1f}s)", flush=True)

    warnings = sorted(unique_warns.values(), key=lambda x: (x["file"], x["line"], x["check"]))

    if args.update_baseline:
        save_baseline(args.baseline, warnings, len(targets))
        print(f"[clang-tidy] Updated baseline at {args.baseline}: {len(warnings)} warnings across {len(targets)} TUs.")
        return 0

    baseline = Counter() if args.strict_zero else load_baseline(args.baseline)

    # In --diff mode, only evaluate warnings in files that were actually scanned/changed
    # so untouched headers pulled in transiently don't cause false mismatches unless they have NEW warnings.
    current_counts = Counter(make_key(w) for w in warnings)
    regressions: list[dict] = []
    seen_over: Counter = Counter()
    for w in warnings:
        k = make_key(w)
        allowed = baseline.get(k, 0)
        seen_over[k] += 1
        if seen_over[k] > allowed:
            regressions.append(w)

    print(
        f"[clang-tidy] Finished in {time.time() - t0:.1f}s | "
        f"scanned={len(targets)} parse_err_files={len(parse_error_files)} "
        f"warnings={len(warnings)} regressions={len(regressions)}"
    )

    if parse_error_files:
        print(f"[clang-tidy] WARNING: {len(parse_error_files)} files had parse errors: {parse_error_files[:5]}")

    if regressions:
        print("\n=== NEW C++ COPY / PERFORMANCE REGRESSIONS (exceed baseline) ===")
        for w in regressions:
            msg = f"{w['file']}:{w['line']}:{w['col']}: [{w['check']}] {w['message']}"
            print(f"  FAIL: {msg}")
            if is_gha:
                print(f"::error file={w['file']},line={w['line']},col={w['col']}::[{w['check']}] {w['message']}")
        print(
            "\nFix these redundant copies / move bugs, or if truly intentional, document and update\n"
            "the baseline via: python3 scripts/check_cpp_clang_tidy.py --full --update-baseline"
        )
        return 1

    if not is_diff and not args.strict_zero:
        baseline_total = sum(baseline.values())
        if len(warnings) < baseline_total:
            print(
                f"[clang-tidy] NICE! Total warnings dropped from {baseline_total} -> {len(warnings)}.\n"
                "Consider tightening the ratchet baseline: python3 scripts/check_cpp_clang_tidy.py --full --update-baseline"
            )
    print("[clang-tidy] PASS (0 regressions above baseline).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
