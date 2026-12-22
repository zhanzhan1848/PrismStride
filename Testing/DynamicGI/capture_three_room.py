"""Measure the existing single-bounce Player on a frozen three-room package.

Records 64 consecutive 8x8 linear RGB observations per camera. The target
reference is for a future two-reflection solver; the control here must stay dark.
"""
import argparse
import gzip
import math
import hashlib
import struct
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from Tools.RenderBaseline import run_p1_native as native
from Tools.RenderBaseline.run_p1_player import clean_environment, inspect_diagnostics
from player_bounce_room import capture_environment
from response import samples
import three_room

LAYERS = {"direct": "DeferredLighting/DeferredOutput",
          "indirect": "FusionIndirect/FusionIndirect",
          "composite": "FusionComposite/FusionOutput"}
FRAMES = range(33, 97)


def summarize(values):
    if sorted(values) != list(FRAMES):
        raise ValueError("missing or extra observations in the 64-frame window")
    channels = list(zip(*(row[0] for row in values.values())))
    return dict(mean=list(map(statistics.mean, channels)), sigma=list(map(statistics.pstdev, channels)),
                peak_abs=[max(map(abs, c)) for c in channels])


def verify(name, result, reference):
    layers = result["layers"]
    if name == "panel":
        if layers["direct"]["mean"][0] < 4:
            raise ValueError("spot does not light the panel")
        return
    if max(layers["direct"]["peak_abs"]) > 1e-4:
        raise ValueError("direct light leak at receiver")
    if name == "relay":
        for actual, expected in zip(layers["indirect"]["mean"], reference["fine"]["relay_one"]):
            if abs(actual-expected) > max(.1*expected, .01*reference["fine"]["relay_one"][0]):
                raise ValueError("relay outside the existing one-bounce tolerance")
        return
    # A tolerance relative to the brighter relay would hide the entire two-bounce signal.
    if max(layers["indirect"]["peak_abs"]) > .01*reference["fine"]["target_two"][0]:
        raise ValueError("one-bounce control exceeds 1% of the predicted two-bounce signal")
    if name == "sealed" and max(layers["composite"]["peak_abs"]) != 0:
        raise ValueError("nonzero sealed control composite")


def validate_inputs(path, name, *, warmup=0):
    # Only RWCB exposes the raster GBuffer. A clear pixel is never evidence
    # of a correct black target. Require geometry AND the real spot snapshot.
    seen = set()
    eye, receiver = three_room.CAMERAS[name]
    depth = (1 - .1/math.dist(eye, receiver)) * 1000/999.9
    normal = {"panel": (0,128,128), "relay": (255,128,128)}.get(name, (128,255,128))
    albedo = (2,4,204) if name == "panel" else (128,128,128)
    tables = set()
    manifest = path / "raw-manifest.json"
    stored = {f["path"]: f["object"] for f in json.loads(manifest.read_text())["files"]} if manifest.exists() else {}
    for directory in sorted(path.glob("frame-*")):
        data = json.loads((directory / "capture.json").read_text())
        if data["ordinal"] <= warmup:
            continue
        if not data["complete"] or data["ordinal"] in seen:
            raise ValueError("incomplete or duplicated capture")
        seen.add(data["ordinal"])

        def read(label, code, rect):
            items = [r for r in data["resources"] if r["pass"] + "/" + r["name"] == label]
            if not items:
                raise ValueError("missing " + label)
            blobs = set()
            for r in items:
                source = directory / r["file"]
                raw = (source.read_bytes() if source.exists() else
                       gzip.decompress((path / stored[str(source.relative_to(path))]).read_bytes()))
                region = (r.get("source_x"), r.get("source_y"), r["width"], r["height"])
                if r["status"] != "captured" or r["format"] != code or r["bytes"] != len(raw):
                    raise ValueError("invalid " + label)
                if rect and (region != rect or len(raw) != rect[2]*rect[3]*(8 if code==55 else 4)):
                    raise ValueError("unexpected region for " + label)
                blobs.add(raw)
            if len(blobs) != 1:
                raise ValueError("conflicting observations for " + label)
            return blobs.pop()

        roi = (956,536,8,8)
        for label in LAYERS.values():
            read(label, 55, roi)
        for layer, expected in (("normal",normal), ("albedo",albedo)):
            raw = read("GI.GBuffer/"+layer, 32, roi)
            if any(abs(a-b)>2 for texel in struct.iter_unpack("<4B", raw)
                   for a,b in zip(texel, expected)):
                raise ValueError("wrong receiver " + layer)
        raw = read("GI.GBuffer/depth", 78, roi)
        if any(not abs(d-depth)<.002 for (d,) in struct.iter_unpack("<f",raw)):
            raise ValueError("unexpected receiver depth")
        irr = read("WorldBounceReference/WorldBounceIrradiance",55,(14,8,2,2))
        if any(not .8 < a < 1.2 or not all(map(math.isfinite,(r,g,b)))
               for r,g,b,a in struct.iter_unpack("<4e",irr)):
            raise ValueError("invalid one-bounce estimator coverage")
        table = read("SurfaceCache.WorldLights/table",0,None)
        if len(table)!=128:
            raise ValueError("unexpected world-light snapshot size")
        w = struct.unpack("<4I16f4I8f",table)
        params = (*three_room.SOURCE,0., 1.,1.,1.,100., 0.,0.,1.,three_room.room.C_OUT,three_room.room.C_IN)
        if (w[:4] != (2,1,1,0) or w[21:24] != (2,1,1) or
                not all(math.isclose(x,y,abs_tol=1e-4) for x,y in zip(w[4:17],params))):
            raise ValueError("unexpected photometric spot")
        tables.add(hashlib.sha256(table).hexdigest())
    if seen != set(FRAMES) or len(tables) != 1:
        raise ValueError("incomplete window or varying world lights")
    return dict(world_lights_sha256=tables.pop(), valid_receiver_frames=len(seen))


def capture(args, pose, result):
    path = args.out / pose
    path.mkdir()
    world = args.rooms / f"{pose}-world" / "project.primalworld"
    player = args.player.resolve(strict=True)
    env = capture_environment(path, 256, 64, ",".join(map(str,FRAMES)),
                              ",".join(x.split("/")[0] for x in LAYERS.values())+",GI.GBuffer,WorldBounceReference,SurfaceCache.WorldLights",
                              [x+"@956,536,8,8" for x in (*LAYERS.values(),"GI.GBuffer/albedo","GI.GBuffer/normal","GI.GBuffer/depth")] +
                              ["WorldBounceReference/WorldBounceIrradiance@14,8,2,2"])
    # Only take capture settings from the helper, not unrelated process overrides.
    settings = {k: env[k] for k in ("PRIMAL_RENDER_SCALE","PRIMAL_TONE_ADAPT","PRIMAL_TONE_EV",
        "PRIMAL_VK_WORLD_BOUNCE_SAMPLES","PRIMAL_VK_WORLD_BOUNCE_REUSE","PRIMAL_VK_WORLD_BOUNCE_SPACING",
        "PRIMAL_VK_WORLD_SKY_SAMPLES","LUMEN_COMPARE_DIR","LUMEN_COMPARE_FRAMES","LUMEN_COMPARE_PASSES",
        "LUMEN_COMPARE_TEXTURE_ROIS")}
    settings.update(PRIMAL_SHADER_ROOT=str(args.shader_root.resolve(strict=True)),
                    PRIMAL_GI_VIS_DIVISOR="4", PRIMAL_SC_RADIOSITY_STRIDE="4",
                    PRIMAL_TEST_PLAYER_GRAPH_ENTRY=args.entry)
    if args.backend == "d3d12":
        settings.update(PRIMAL_D3D12_VALIDATION="1", PRIMAL_D3D12_ERROR_LOG="1")
    command = [str(player), "--backend", args.backend, "--world-gi", "--debug", "--offscreen", "--fixed",
               "--world", str(world), "--width","1920","--height","1080","--dryrun","96"]
    result.update(command=command, environment=settings)
    log = path / "player.log"
    with log.open("wb") as stream:
        proc = subprocess.run(command, cwd=ROOT, env=clean_environment() | settings,
                              stdout=stream, stderr=subprocess.STDOUT, timeout=300)
    result.update(log_sha256=native.digest(log), returncode=proc.returncode)
    text = log.read_text(errors="replace")
    diagnostics, errors = inspect_diagnostics(text, args.backend)
    markers = [f"[player] active RHI backend={args.backend}", "[player] dryrun complete: 96 frames",
               "[WorldBounceReference] grid=30x17 cosine_samples=256 "]
    if args.backend == "vulkan":
        markers += ["Initialized with validation layers enabled"]
    errors += ["missing "+marker for marker in markers if marker not in text]
    result.update(diagnostics=diagnostics, errors=errors)
    if proc.returncode or errors:
        raise ValueError("Player diagnostics or configuration failed")
    result.update(validate_inputs(path, pose))
    result["layers"] = {name: summarize(samples(path, resource)) for name,resource in LAYERS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", type=Path, required=True)
    parser.add_argument("--rooms", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shader-root", type=Path, default=ROOT)
    parser.set_defaults(entry="external")
    parser.add_argument("--backend", choices=("vulkan","metal","d3d12"), default="vulkan")
    args = parser.parse_args()
    args.rooms, args.out = args.rooms.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    ref = json.loads((args.rooms / "three-room.json").read_text())
    packages = ref.pop("packages")
    if not packages or ref != json.loads(json.dumps(three_room.reference(three_room.boxes()))) or packages != three_room.validate_packages(args.rooms):
        raise ValueError("reference or package identity mismatch")
    report = dict(phase="P0", scope="one_bounce_only", p5_signed_off=False, entry=args.entry, backend=args.backend,
                  status="failed", sha=native.git("rev-parse","HEAD"), dirty=bool(native.git("status","--porcelain")),
                  binary_sha256=native.digest(args.player), reference_sha256=native.digest(args.rooms/"three-room.json"),
                  samples=256, spacing=64, grid=[30,17], poses={}, actual_traced_rays="unmeasured")
    for name in three_room.CAMERAS:
        result = report["poses"][name] = dict(status="failed")
        try:
            capture(args, name, result)
            verify(name, result, ref)
            result["status"] = "observed"
        except (OSError, KeyError, ValueError, struct.error, StopIteration, subprocess.SubprocessError) as exc:
            result["error"] = str(exc)
        native.write_json(args.out / "report.json", report)
    if all(v["status"] == "observed" for v in report["poses"].values()):
        report["status"] = "observed"
    native.write_json(args.out / "report.json", report)
    return int(report["status"] != "observed")


if __name__ == "__main__":
    raise SystemExit(main())
