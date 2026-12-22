"""P0 one-bounce control and independent two-reflection reference for three rooms.

The only reflective panels are flush with the opaque shell. The spotlight
hits the red panel, which illuminates the relay through portal 1. Portal 2
blocks the entire red panel as seen from the target but exposes the relay.
Room 3 has an additional sealed compartment. All coordinates are metres.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
import tempfile
import uuid
import zlib

if __package__:
    from . import two_room as room
else:
    import two_room as room

SOURCE = (-1.6, 1.5, 1.0)
RED = (-2.85, -.35, .2, 2.8)
RELAY = (.3, 1.7, .2, 2.8)
TILE = (3.15, 3.85, .45, 1.15)
TARGET = (3.5, 0., .8)
SEALED = (7., 0., 0.)
CAMERAS = {
    "panel": ((-1.6, 1.5, -.4), (-1.6, 1.5, 3.)),
    "relay": ((1., 1.5, -.8), (1., 1.5, -3.)),
    "target": ((3.5, 1.25, .5), TARGET),
    "sealed": ((7., 1.25, -.3), SEALED),
}


def boxes():
    # Fill each plane with a patch and four black strips so the side faces
    # are internal. Protruding boxes would introduce extra scattering paths.
    out = [
        ("ceiling", (-3.2, 3, -3), (4.8, 3.12, 3), "black"),
        ("west", (-3.32, 0, -3), (-3.2, 3, 3), "black"),
        ("east", (4.8, 0, -3), (4.92, 3, 3), "black"),
        ("first_left", (-.08, 0, -3), (.08, 3, -2.65), "black"),
        ("first_right", (-.08, 0, 2.4), (.08, 3, 3), "black"),
        ("baffle", (1.92, 0, 0), (2.08, 3, 3), "black"),
    ]
    for name, patch, color, a, b, low, high in (
        ("red_wall", RED, "red", 3., 3.12, 0., 3.),
        ("relay", RELAY, "grey", -3.12, -3., 0., 3.),
        ("target", TILE, "grey", -.12, 0., -3., 3.),
    ):
        def xyz(x, y, z):
            return (x, z, y) if name == "target" else (x, y, z)
        x0, x1, y0, y1 = patch
        strips = [(patch, color), ((-3.2,x0,low,high), "black"), ((x1,4.8,low,high), "black"),
                  ((x0,x1,low,y0), "black"), ((x0,x1,y1,high), "black")]
        for index, ((l,r,u,v), material) in enumerate(strips):
            out.append((name if index == 0 else f"{name}_{index}", xyz(l,u,a), xyz(r,v,b), material))
    for name, lo, hi, color in room.BOXES:
        if name.startswith("control_"):
            out.append((name, (lo[0]+2, *lo[1:]), (hi[0]+2, *hi[1:]), color))
    return out


def check_visibility(scene):
    # The area integral only supports this closed set of rectangles. Corner
    # rays alone miss absent surfaces, recolouring and interior blockers.
    expected = boxes()
    if [(name, tuple(lo), tuple(hi), color) for name, lo, hi, color in scene] != expected:
        raise ValueError("geometry or material differs from the three-room integral")
    if (room.COLORS["black"] != (0, 0, 0) or len(set(room.COLORS["grey"])) != 1 or
            room.COLORS["grey"][0] <= 0 or set(room.COLORS) != {"black", "grey", "red"}):
        raise ValueError("the integral requires black walls and a neutral grey relay and receiver")
    if ({k: v[1] for k, v in CAMERAS.items()} != {
            "panel": (SOURCE[0], SOURCE[1], 3.), "relay": (1., 1.5, -3.),
            "target": TARGET, "sealed": SEALED} or SOURCE[2] != 1.):
        raise ValueError("camera target or spotlight differs from the integral")
    # At a fixed portal x, the intersection's z is a linear interpolation
    # in the endpoint z and monotone in each endpoint x on these disjoint
    # rectangles. Thus the extreme portal crossings occur at corner pairs.
    def ends(rect):
        l,r,b,t = rect
        return itertools.product((l+1e-6,r-1e-6),(b+1e-6,t-1e-6))
    red = [(x,y,3.) for x,y in ends(RED)]
    relay = [(x,y,-3.) for x,y in ends(RELAY)]
    targets = [(x,0.,z) for x,z in ends(TILE)]
    for a,b in itertools.product(red, relay):
        if room.occluded(SOURCE, a, scene) or room.occluded(a, b, scene):
            raise ValueError("red-to-relay path blocked")
    for a,b in itertools.product(red, targets):
        if not room.occluded(a, b, scene):
            raise ValueError("direct view of red wall from target")
    for a,b in itertools.product(relay, targets):
        if room.occluded(a, b, scene):
            raise ValueError("relay-to-target path blocked")
    for a in red + relay:
        if not room.occluded(a, SEALED, scene):
            raise ValueError("control is open")
    for eye, target in CAMERAS.values():
        if room.occluded(eye, target, scene):
            raise ValueError("camera target occluded")
    # At the plane z=3 the outer radius fits strictly inside the red source.
    radius = 2 * math.tan(math.radians(30))
    if not all(lo+radius < c < hi-radius for lo, hi, c in
               [(RED[0], RED[1], SOURCE[0]), (RED[2], RED[3], SOURCE[1])]):
        raise ValueError("spot footprint spills beyond the source")


def radical(i, base):
    val, inv = 0., 1./base
    while i:
        i, d = divmod(i, base)
        val += inv*d
        inv /= base
    return val


def integrate(n, seed):
    # Independent area integral in radiance units. Parallel planes give
    # cos(red)*cos(relay)/distance^2 = 36 / distance^4. The final receiver
    # faces +Y. Three diffuse factors are needed, including the target.
    rng = random.Random(seed)
    shifts = [rng.random() for _ in range(4)]
    def point(rect, u, v):
        l,r,b,t = rect
        return (l+(r-l)*u, b+(t-b)*v)
    def area(rect):
        return (rect[1]-rect[0]) * (rect[3]-rect[2])
    e1 = e2 = 0.
    for i in range(1, n+1):
        u,v,s,t = ((radical(i, base) + shift) % 1. for base,shift in zip((2,3,5,7),shifts))
        x,y = point(RED,u,v)
        a,b = point(RELAY,s,t)
        incident = room.irradiance((x,y,3.), (0.,0.,-1.), True, SOURCE)
        e1 += incident * 36 / ((x-1)**2 + (y-1.5)**2 + 36)**2
        transfer = 36 / ((x-a)**2 + (y-b)**2 + 36)**2
        r2 = (a-TARGET[0])**2 + b*b + (3+TARGET[2])**2
        e2 += incident * transfer * b * (3+TARGET[2]) / (r2*r2)
    red = [room.srgb(v) for v in room.COLORS["red"]]
    grey = room.srgb(room.COLORS["grey"][0])
    return dict(relay_one=[e1/n * area(RED)*c*grey/math.pi**2 for c in red],
                target_two=[e2/n * area(RED)*area(RELAY)*c*grey**2/math.pi**3 for c in red])


def reference(scene, samples=32768):
    check_visibility(scene)
    if samples <= 0:
        raise ValueError("positive sample count required")
    first = integrate(samples, 1848)
    second = integrate(2*samples, 72931)
    if any(not 0 < v < math.inf for run in (first, second) for rgb in run.values() for v in rgb):
        raise ValueError("nonpositive or nonfinite reference channel")
    delta = {key: max(abs(a-b)/b for a,b in zip(first[key], second[key])) for key in first}
    if max(delta.values()) > .025:
        raise ValueError("independent reference did not converge within one quarter of 10%")
    return dict(scope="cpu_diffuse_radiance", samples=[samples,2*samples], seeds=[1848,72931],
                coarse=first, fine=second, relative_change=delta,
                panel_incident_lux=room.irradiance(CAMERAS["panel"][1], (0.,0.,-1.), True, SOURCE),
                direct_zero=["relay","target","sealed"], one_zero=["target","sealed"], two_zero=["sealed"],
                boxes=scene, source=SOURCE, cameras=CAMERAS, flux=room.FLUX, srgb8=room.COLORS)


def _identity(name):
    # Same persistent identities as the two-room Player fixture.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "primal:two-room-player/" + name))


def _runtime_rows(pose, scene):
    # RuntimeSceneExporter v2 emits one ordered block per authored entity.
    yield ("#", "primal-runtime-scene", "v2")
    yield ("scene", '"Rooms"')
    yield ("env", 0., 0., 0., 0., .7, .75, .8, 10., 200., .01, 0., 0., 0., 0., 0.,
           2., 1., 0., 0., 0., 0., 0., 0., 0.)

    def entity(name, position, rotation=(0., 0., 0.), scale=(1., 1., 1.)):
        yield ("entity",)
        yield ("identity", _identity(name))
        yield ("name", f'"{name}"')
        yield ("pos", *map(float, position))
        yield ("rot", *rotation)
        yield ("scl", *map(float, scale))

    eye, target = CAMERAS[pose]
    x, y, z = (t-e for t, e in zip(target, eye))
    yield from entity("camera", eye, (-math.atan2(y, math.hypot(x, z)), math.atan2(x, z), 0.))
    yield ("camera", 0, 60., .1, 1000., 1)
    yield ("end",)
    for name, lo, hi, color in scene:
        center = [(a+b)*.5 for a, b in zip(lo, hi)]
        yield from entity(name, center, scale=[b-a for a, b in zip(lo, hi)])
        yield ("builtin", "box")
        yield ("tex", 0, f'"_assets/{color}.texture"')
        yield ("end",)
    yield from entity("spot", SOURCE)
    yield ("light", 2, room.FLUX, 1., 1., 1., 0., math.radians(20), math.radians(30),
           1, "v2_rad_half", 1, 1)
    yield ("end",)


def _validate_runtime(path, pose, scene):
    # The exporter writes round-trippable Single values. Compare the actual
    # float32 numbers without introducing geometric or photometric tolerances.
    def single(value):
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]

    def matches(token, expected):
        if not isinstance(expected, float):
            return token == str(expected)
        try:
            return ("_" not in token and token.isascii() and single(token) == single(expected))
        except (ValueError, OverflowError):
            return False

    lines = path.read_text(encoding="utf-8").splitlines()
    for number, (line, row) in enumerate(itertools.zip_longest(lines, _runtime_rows(pose, scene)), 1):
        tokens = line.split() if line else []
        if row is None or len(tokens) != len(row) or not all(map(matches, tokens, row)):
            raise ValueError(f"{path}:{number} expected {row}, got {line!r}")


def _validate_texture(path, color):
    # Validate the cooked bytes as well as the filename. Different zlib
    # versions may encode identical TEXR pixels differently.
    raw = path.read_bytes()
    header = struct.Struct("<4sII7I6II")
    if len(raw) < header.size or header.unpack_from(raw) != (
            b"TEXR", 1, 0, 1, 2, 1, 0, 0, 0, 0, 16, 16, 1, 0, 1, 29, len(raw)-header.size):
        raise ValueError(f"invalid sRGB TEXR header in {path}")
    expected = struct.pack("<4I", 16, 16, 64, 1024) + bytes((*room.COLORS[color], 255))*256
    decoder = zlib.decompressobj()
    try:
        data = decoder.decompress(raw[header.size:], len(expected)+1)
    except zlib.error as exc:
        raise ValueError(f"invalid TEXR stream in {path}") from exc
    if data != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError(f"unexpected TEXR pixels or trailing data in {path}")


def validate_packages(directory):
    """Verify the four portable worlds and return their relative file SHA-256s."""
    directory = Path(directory)
    scene = boxes()
    check_visibility(scene)
    if set(directory.glob("*-world")) != {directory / f"{p}-world" for p in CAMERAS}:
        raise ValueError("expected exactly one portable world per three-room camera")
    scene_id = _identity("scene")
    hashes = {}
    for pose in CAMERAS:
        world = directory / f"{pose}-world"
        if world.is_symlink() or any(p.is_symlink() for p in world.rglob("*")):
            raise ValueError(f"non-portable symbolic link in {world}")
        roots = list((world / "data").glob("*"))
        if len(roots) != 1 or not re.fullmatch("[0-9a-f]{64}", roots[0].name):
            raise ValueError(f"expected a single content-addressed bundle in {world}")
        root = roots[0]
        run = root / f"scene-{scene_id}.primalrun"
        manifest = world / "project.primalworld"
        textures = {c: root / "_assets" / f"{c}.texture" for c in room.COLORS}
        if {p for p in world.rglob("*") if p.is_file()} != {manifest, run, *textures.values()}:
            raise ValueError(f"missing or extra files in {world}")
        if manifest.read_text(encoding="utf-8").splitlines() != [
                "# primal-runtime-world v1", f"project {_identity('project')}", f"entry {scene_id}",
                f'scene {scene_id} "data/{root.name}/{run.name}"']:
            raise ValueError(f"wrong entry, scene or bundle path in {manifest}")
        _validate_runtime(run, pose, scene)
        for color, path in textures.items():
            _validate_texture(path, color)
        # RuntimeWorldExporter.BundleHash hashes sorted relative paths and
        # their binary digests, including the exact line endings on each OS.
        bundle = hashlib.sha256()
        for path in sorted([run, *textures.values()], key=lambda p: p.relative_to(root).as_posix()):
            digest = hashlib.sha256(path.read_bytes()).digest()
            bundle.update(path.relative_to(root).as_posix().encode() + b"\0" + digest)
            hashes[path.relative_to(directory).as_posix()] = digest.hex()
        if bundle.hexdigest() != root.name:
            raise ValueError(f"content hash mismatch in {root}")
        hashes[manifest.relative_to(directory).as_posix()] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))


def _runtime_token(value):
    # Match PrimalBuild's short, round-trippable Single literals.
    if not isinstance(value, float):
        return str(value)
    if value.is_integer():
        return str(int(value))
    binary = struct.pack("<f", value)
    rounded, = struct.unpack("<f", binary)
    for digits in range(1, 10):
        token = format(rounded, f".{digits}g")
        if struct.pack("<f", float(token)) == binary:
            return token


def portable_worlds(directory, scene):
    """Build the frozen v2 fixture on runners without the editor or PrimalBuild."""
    from player_bounce_room import make_materials

    scene_id = _identity("scene")
    run = f"scene-{scene_id}.primalrun"
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        make_materials(Path(scratch))
        files = {f"_assets/{f.name}": f.read_bytes() for f in Path(scratch).glob("*.texture")}
    for pose in CAMERAS:
        world = directory / f"{pose}-world"
        rows = (" ".join(map(_runtime_token, row)) for row in _runtime_rows(pose, scene))
        files[run] = ("\n".join(rows) + "\n").encode()
        bundle = hashlib.sha256()
        for name, data in sorted(files.items()):
            bundle.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
        root = world / "data" / bundle.hexdigest()
        (root / "_assets").mkdir(parents=True)
        for name, data in files.items():
            (root / name).write_bytes(data)
        (world / "project.primalworld").write_bytes((
            f"# primal-runtime-world v1\nproject {_identity('project')}\nentry {scene_id}\n"
            f'scene {scene_id} "data/{root.name}/{run}"\n').encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    package = parser.add_mutually_exclusive_group()
    package.add_argument("--exporter", type=Path, help="Existing PrimalBuild executable")
    package.add_argument("--portable", action="store_true", help="Write the four runtime worlds directly")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene = boxes()
    result = reference(scene)
    if args.exporter or args.portable:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        if args.portable:
            portable_worlds(out, scene)
        else:
            from player_bounce_room import export_box_worlds
            export_box_worlds(args.exporter.resolve(strict=True), out, scene, CAMERAS, SOURCE)
        result["packages"] = validate_packages(out)
    (out / "three-room.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["fine"]))


if __name__ == "__main__":
    main()
