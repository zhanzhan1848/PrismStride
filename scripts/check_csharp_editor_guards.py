#!/usr/bin/env python3
"""Static anti-leak & hot-path GC allocation ratchet gate for PrimalEditor_Avalonia (C#).

Catches high-impact regressions specific to the Avalonia editor:
  1. unfreed-marshal-utf8         : MarshalUtf8() allocated without matching FreeHGlobal in method body
  2. ui-thread-sync-deadlock      : Dispatcher.UIThread.InvokeAsync(...).GetAwaiter().GetResult() / .Wait()
  3. render-alloc-pen-brush       : new Pen(...) or new SolidColorBrush(...) inside Render(DrawingContext ...)
  4. static-event-missing-unsub   : += subscription to known static/singleton events without -= in the file

Uses a ratchet baseline (scripts/baselines/csharp_editor_guards_baseline.json) keyed by
(file, rule, symbol/snippet) so existing debt does not block unrelated PRs, while ANY new
regression fails CI immediately.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EDITOR_DIR = os.path.join(ROOT, "PrimalEditor_Avalonia")
DEFAULT_BASELINE = os.path.join(ROOT, "scripts", "baselines", "csharp_editor_guards_baseline.json")

STATIC_EVENTS = (
    "SceneRuntimeSynchronizer.MaterialSavedOnDisk",
    "ContentWatcher.ContentModified",
    "UiLogger.Entries.CollectionChanged",
    "Application.Current",
)


def strip_comments(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def scan_file(abs_path: str) -> list[dict]:
    rel = os.path.relpath(abs_path, ROOT).replace("\\", "/")
    with open(abs_path, encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    findings: list[dict] = []
    full_text = "".join(lines)

    # Rule 1: unfreed-marshal-utf8
    # Find each MarshalUtf8( call and check if Marshal.FreeHGlobal appears within the enclosing method (~50 lines or next method boundary).
    for i, raw in enumerate(lines, 1):
        code = strip_comments(raw)
        if "MarshalUtf8(" not in code:
            continue
        if re.search(r"\bIntPtr\s+MarshalUtf8\s*\(", code):
            continue  # definition itself
        # Inspect window up to closing method brace (heuristic: next top-level public/private/internal method or +60 lines)
        window = []
        for j in range(i, min(len(lines), i + 65)):
            nxt = strip_comments(lines[j])
            if j > i + 1 and re.match(r"^\s*(public|private|internal|protected)\s+static\s+", nxt):
                break
            window.append(nxt)
        if "FreeHGlobal" not in "\n".join(window):
            snippet = re.sub(r"\s+", " ", code.strip())[:100]
            findings.append({
                "file": rel,
                "line": i,
                "rule": "unfreed-marshal-utf8",
                "snippet": snippet,
                "message": "MarshalUtf8() allocates unmanaged memory via AllocHGlobal without matching Marshal.FreeHGlobal in method.",
            })

    # Rule 2: ui-thread-sync-deadlock (handles multi-line InvokeAsync(...).GetAwaiter().GetResult())
    for i, raw in enumerate(lines, 1):
        code = strip_comments(raw)
        if ".GetAwaiter().GetResult()" not in code and ".Wait(" not in code:
            continue
        lookback = "\n".join(strip_comments(lines[j]) for j in range(max(0, i - 35), i))
        if "Dispatcher.UIThread.InvokeAsync" in lookback:
            snippet = re.sub(r"\s+", " ", code.strip())[:100]
            findings.append({
                "file": rel,
                "line": i,
                "rule": "ui-thread-sync-deadlock",
                "snippet": snippet,
                "message": "Synchronous wait on Dispatcher.UIThread.InvokeAsync deadlocks if already executing on UI thread.",
            })
        elif ".InvokeAsync(" in lookback and rel.startswith("PrimalEditor_Avalonia/Cli/"):
            snippet = re.sub(r"\s+", " ", code.strip())[:100]
            findings.append({
                "file": rel,
                "line": i,
                "rule": "ui-thread-sync-deadlock",
                "snippet": snippet,
                "message": "CLI handler runs on UI thread; blocking on InvokeAsync().GetAwaiter().GetResult() risks UI deadlock.",
            })

    # Rule 3: render-alloc-pen-brush inside Render(DrawingContext ...) or Draw*(DrawingContext ...)
    in_render = False
    brace_depth = 0
    seen_open_brace = False
    for i, raw in enumerate(lines, 1):
        code = strip_comments(raw)
        if not in_render:
            if re.search(r"\b(Render|Draw\w*)\s*\([^)]*\bDrawingContext\b", code):
                in_render = True
                brace_depth = code.count("{") - code.count("}")
                seen_open_brace = "{" in code
                continue
        else:
            brace_depth += code.count("{") - code.count("}")
            if "{" in code:
                seen_open_brace = True
            if re.search(r"\bnew\s+(?:Avalonia\.Media\.)?(Pen|SolidColorBrush)\s*\(", code):
                snippet = re.sub(r"\s+", " ", code.strip())[:100]
                findings.append({
                    "file": rel,
                    "line": i,
                    "rule": "render-alloc-pen-brush",
                    "snippet": snippet,
                    "message": "Per-frame Pen/SolidColorBrush allocation inside DrawingContext Render/Draw path; hoist to static readonly.",
                })
            if seen_open_brace and brace_depth <= 0:
                in_render = False
                seen_open_brace = False

    # Rule 4: static-event-missing-unsub
    for ev in STATIC_EVENTS:
        sub_pat = re.compile(re.escape(ev) + r"\s*\+=")
        unsub_pat = re.compile(re.escape(ev) + r"\s*-=")
        if sub_pat.search(full_text) and not unsub_pat.search(full_text):
            for i, raw in enumerate(lines, 1):
                if sub_pat.search(strip_comments(raw)):
                    findings.append({
                        "file": rel,
                        "line": i,
                        "rule": "static-event-missing-unsub",
                        "snippet": ev,
                        "message": f"Subscribes to long-lived event '{ev}' without matching '-=' unsubscribe in {rel}.",
                    })
                    break

    return findings


def make_key(f: dict) -> tuple[str, str, str]:
    return (f["file"], f["rule"], f["snippet"])


def load_baseline(path: str) -> Counter:
    if not os.path.isfile(path):
        return Counter()
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    counts: Counter = Counter()
    for e in data.get("entries", []):
        counts[(e["file"], e["rule"], e["snippet"])] = int(e["count"])
    return counts


def save_baseline(path: str, findings: list[dict], scanned: int) -> None:
    counts = Counter(make_key(f) for f in findings)
    entries = [
        {"file": fl, "rule": r, "snippet": s, "count": n}
        for (fl, r, s), n in sorted(counts.items())
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "schema_version": 1,
                "description": "Ratchet baseline for C# editor anti-leak & hot-path GC guards. Allowed to shrink only.",
                "scanned_files": scanned,
                "total_findings": sum(counts.values()),
                "entries": entries,
            },
            fh,
            indent=2,
        )
        fh.write("\n")


def git_changed_cs(base_ref: str | None) -> list[str]:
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
                rel = line.strip().replace("\\", "/")
                if rel.startswith("PrimalEditor_Avalonia/") and rel.endswith(".cs"):
                    abs_p = os.path.join(ROOT, rel)
                    if os.path.isfile(abs_p):
                        changed.add(abs_p)
    return sorted(changed)


def main() -> int:
    ap = argparse.ArgumentParser(description="C# Avalonia editor anti-leak & GC guard ratchet")
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Scan all PrimalEditor_Avalonia/**/*.cs files")
    mode.add_argument("--diff", nargs="?", const="__WORKTREE__", default=None, metavar="BASE_REF")
    ap.add_argument("--update-baseline", action="store_true")
    args = ap.parse_args()

    if args.update_baseline and not args.full:
        sys.exit("ERROR: --update-baseline requires --full")

    if args.diff is not None and not args.full:
        base_ref = None if args.diff == "__WORKTREE__" else args.diff
        files = git_changed_cs(base_ref)
        if not files:
            print("[csharp-guards] No PrimalEditor_Avalonia .cs files changed — skipped (PASS).")
            return 0
    else:
        files = sorted(
            p for p in glob.glob(os.path.join(EDITOR_DIR, "**", "*.cs"), recursive=True)
            if "/obj/" not in p.replace("\\", "/") and "/bin/" not in p.replace("\\", "/")
        )

    findings: list[dict] = []
    for f in files:
        findings.extend(scan_file(f))

    if args.update_baseline:
        save_baseline(args.baseline, findings, len(files))
        by_rule = Counter(f["rule"] for f in findings)
        print(f"[csharp-guards] Updated baseline: {len(findings)} findings across {len(files)} files: {dict(by_rule)}")
        return 0

    baseline = load_baseline(args.baseline)
    seen: Counter = Counter()
    regressions: list[dict] = []
    for f in findings:
        k = make_key(f)
        seen[k] += 1
        if seen[k] > baseline.get(k, 0):
            regressions.append(f)

    is_gha = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
    print(f"[csharp-guards] scanned={len(files)} findings={len(findings)} regressions={len(regressions)}")
    if regressions:
        print("\n=== NEW C# EDITOR LEAK / GC / DEADLOCK REGRESSIONS ===")
        for r in regressions:
            print(f"  FAIL: {r['file']}:{r['line']}: [{r['rule']}] {r['message']}")
            if is_gha:
                print(f"::error file={r['file']},line={r['line']}::[{r['rule']}] {r['message']}")
        return 1

    if args.diff is None or args.full:
        base_total = sum(baseline.values())
        if len(findings) < base_total:
            print(f"[csharp-guards] NICE! Findings dropped {base_total} -> {len(findings)}. Run --full --update-baseline to ratchet.")
    print("[csharp-guards] PASS (0 regressions above baseline).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
