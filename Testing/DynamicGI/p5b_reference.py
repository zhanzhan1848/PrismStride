"""Independent area integral for the third diffuse bounce at the relay centre.

Pass the frozen P5A three-room.json and an output path. No GPU inputs.
Red and tile returns are disjoint. A red-only publication targets via_red.
"""
import argparse
import json
import math
from pathlib import Path
import random

import three_room as scene

def point(rect, u, v):
    x0, x1, y0, y1 = rect
    return x0 + (x1 - x0) * u, y0 + (y1 - y0) * v


def area(rect):
    x0, x1, y0, y1 = rect
    return (x1 - x0) * (y1 - y0)


def wall_transfer(x, y, a, b):
    # Parallel walls at z=+3 and z=-3, normal axes -Z and +Z.
    return 36 / ((x - a)**2 + (y - b)**2 + 36)**2


def floor_transfer(x, z, a, b):
    # Tile at y=0, normal +Y. Relay at z=-3, normal +Z.
    return (z + 3) * b / ((x - a)**2 + b*b + (z + 3)**2)**2


def integrate(count, seed):
    rng = random.Random(seed)
    offsets = [(prime, rng.random()) for prime in (2, 3, 5, 7, 11, 13)]
    cx, cy, _ = scene.CAMERAS["relay"][1]
    px, py, _ = scene.CAMERAS["panel"][1]
    red_sum = tile_sum = panel_sum = 0.
    for i in range(1, count + 1):
        u, v, s, t, m, n = ((scene.radical(i, p) + shift) % 1. for p, shift in offsets)
        x, y = point(scene.RED, u, v)
        a, b = point(scene.RELAY, s, t)
        r, q = point(scene.RED, m, n)
        h, z = point(scene.TILE, m, n)
        source = scene.room.irradiance((x, y, 3.), (0., 0., -1.), True, scene.SOURCE)
        common = source * wall_transfer(x, y, a, b)
        panel_sum += common * wall_transfer(px, py, a, b)
        red_sum += common * wall_transfer(r, q, a, b) * wall_transfer(r, q, cx, cy)
        tile_sum += common * floor_transfer(h, z, a, b) * floor_transfer(h, z, cx, cy)
    scale = area(scene.RED) * area(scene.RELAY) / (count * math.pi**4)
    modes = {}
    for mode in ("authored_srgb8", "linear_rgba8"):
        def reflectance(value):
            c = scene.room.srgb(value)
            return c if mode == "authored_srgb8" else round(255*c) / 255

        red = [reflectance(c) for c in scene.room.COLORS["red"]]
        grey = reflectance(scene.room.COLORS["grey"][0])
        # Incident E2 at the red donor. Its albedo is applied only on exit.
        panel = [panel_sum * scale * math.pi**2 * c * grey for c in red]
        via_red = [red_sum * scale * area(scene.RED) * c**2 * grey**2 for c in red]
        via_tile = [tile_sum * scale * area(scene.TILE) * c * grey**3 for c in red]
        total = [x+y for x, y in zip(via_red, via_tile)]
        modes[mode] = dict(red_centre_E2=panel, relay_L3_via_red=via_red,
                           relay_L3_via_tile=via_tile, relay_L3_total=total,
                           relay_E3_via_red=[v * math.pi / grey for v in via_red])
    return modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prior = json.loads(args.reference.read_text())
    # Corner extrema at the two portals certify all three rectangle pairs.
    # The same open segments certify transport in the reverse direction.
    scene.check_visibility(prior["boxes"])
    live = dict(source=scene.SOURCE, cameras=scene.CAMERAS, srgb8=scene.room.COLORS,
                flux=scene.room.FLUX)
    if json.loads(json.dumps(live)) != {k: prior[k] for k in live}:
        raise ValueError("P5A fixture changed")
    counts, seeds = prior["samples"], prior["seeds"]
    if counts[1] != 2 * counts[0] or seeds[0] == seeds[1]:
        raise ValueError("expected independent seeds and doubled count")
    coarse, fine = (integrate(n, seed) for n, seed in zip(counts, seeds))
    delta = {mode: {key: max(abs(a/b - 1) for a, b in zip(coarse[mode][key], rgb))
                    for key, rgb in results.items()} for mode, results in fine.items()}
    if max(max(v.values()) for v in delta.values()) > .025:
        raise ValueError("third-bounce reference has not converged")
    report = dict(scope="CPU centre-point diffuse RGB, E incident irradiance, L outgoing radiance",
                  relay=scene.CAMERAS["relay"][1], red=scene.CAMERAS["panel"][1],
                  samples=counts, seeds=seeds, visibility="P5A rectangle pairs and reciprocal paths",
                  coarse=coarse, fine=fine, max_relative_change=delta)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
