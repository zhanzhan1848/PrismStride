"""Verify A0's explicit single-dispatch refusal on runner-local frozen worlds."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata


# Package digest, instance count and cluster references in the Player export.
WORLDS = {
    "bistro": ("5258a0c804ab49c45c63156e66a4ecea97d94863b26e8daa673ab4722016385a", 132, 134925),
    "joined": ("0bbd9f3c4903340113a65583aa29deba951f4ebe5a3adbee5fa3d1db90925e63", 203, 184798),
}
HUD = Path(__file__).resolve().parents[1] / "RuntimeUI/fixtures/hud_s1.pui.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_digest(root):
    files = sorted((unicodedata.normalize("NFC", path.relative_to(root).as_posix()), path)
                   for path in root.rglob("*") if path.is_file())
    manifest = hashlib.sha256()
    for name, path in files:
        manifest.update(f"{sha256(path)}  {name}\n".encode("utf-8"))
    return manifest.hexdigest()


def probe(player, backend, package, hud):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        trace = work / "clock.csv"
        cmd = [player, "--backend", backend, "--world-gi", "--debug", "--offscreen",
               "--fixed", "--dryrun", "1", "--world", package / "project.primalworld",
               "--width", "1920", "--height", "1080", "--record", work / "final",
               "--record-frames", "1", "--clock-trace", trace, "--save-dir", work / "slots"]
        if hud:
            cmd.extend(["--ui-doc", HUD])
        env = dict(os.environ, PRIMAL_TONE_ADAPT="0", PRIMAL_TONE_EV="0", PRIMAL_RENDER_SCALE=".5")
        result = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=90)
        log = result.stdout.decode("utf-8", errors="replace")
        frames = list(csv.DictReader(trace.read_text().splitlines())) if trace.exists() else []
        counts = re.search(r"\[GPUCulling\] refusing out-of-range dispatch clusters=(\d+)/100000 "
                           r"instances=(\d+)/10000\b", log)
        clusters, instances = map(int, counts.groups()) if counts else (None, None)
        _, expected_instances, expected_clusters = WORLDS[package.name]
        validation_errors = len(re.findall(r"\[Vulkan validation\] ERROR:|"
                                           r"\[D3D12:validation\].*severity=(?:ERROR|CORRUPTION)", log))
        backend_ok = f"active RHI backend={backend}" in log
        hud_loaded = "[player] runtime ui loaded:" in log
        rejected = len(frames) == 1 and frames[0].get("render_ok") == "0"
        images = len(list(work.rglob("*.png")))
        confirmed = (result.returncode == 4 and backend_ok and hud_loaded == hud and rejected
                     and not images and not validation_errors and clusters == expected_clusters
                     and instances == expected_instances)
        return dict(scene=package.name, hud=hud, hud_loaded=hud_loaded, backend_ok=backend_ok,
                    exit_code=result.returncode, clusters=clusters, instances=instances,
                    frames=len(frames), render_rejected=rejected, images=images,
                    validation_errors=validation_errors, refusal_confirmed=confirmed)


def check(args, report):
    configured = os.environ.get("PRIMAL_SCENE_SCALE_ROOT")
    if not configured:
        report.update(status="not_tested", reason="missing_PRIMAL_SCENE_SCALE_ROOT")
        if os.environ.get("GITHUB_ACTIONS"):
            print("::warning::A0 large worlds not tested. Runner-local PRIMAL_SCENE_SCALE_ROOT is unset.")
        return 2 if args.required else 0
    root = Path(configured).resolve()
    report["packages"] = {name: package_digest(root / name) for name in WORLDS}
    if any(report["packages"][name] != expected[0] for name, expected in WORLDS.items()):
        report["reason"] = "package_mismatch"
        return 1
    player = args.player.resolve()
    report.update(player_sha256=sha256(player), hud_sha256=sha256(HUD))
    for name in WORLDS:
        for hud in (False, True):
            report["runs"].append(probe(player, args.backend, root / name, hud))
    if not all(row["refusal_confirmed"] for row in report["runs"]):
        report["reason"] = "refusal_unconfirmed"
        return 1
    report["status"] = "refusal_confirmed"
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path)
    parser.add_argument("backend", choices=("metal", "vulkan", "d3d12"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--required", action="store_true", help="Fail if the private root is unset")
    args = parser.parse_args()
    report = dict(backend=args.backend, status="failed", runs=[])
    try:
        rc = check(args, report)
    except (OSError, subprocess.TimeoutExpired, csv.Error, UnicodeError) as error:
        # Exception text may contain private paths or the full Player command.
        report["reason"] = type(error).__name__
        rc = 1
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("A0 large worlds", args.backend, report["status"], report.get("reason", ""))
    raise SystemExit(rc)
