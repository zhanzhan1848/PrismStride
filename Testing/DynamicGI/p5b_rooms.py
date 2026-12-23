"""Write P5B Player worlds with the frozen P5A TEXR bytes and centre target.

python3 Testing/DynamicGI/p5b_rooms.py NEW_DIR [--base P5A_PORTABLE_DIR]
Use --world <name>-world/project.primalworld --world-gi --dryrun N --clock-trace FILE.
Each render has one committed update. Ordinals below start at one.

* motion walks a 64-frame sinusoid (frames 1/65/... revisit the P5A pose).
* onscreen sees the relay above the same receiver. Compare P5A target-world.
* pressure switches from target to onscreen at frame 33, saturating 512 slots.
* events runs 280 frames. Set PRIMAL_P5B_MATERIAL_REBIND=1 for frames 201/241.
  At 41/81, close/reopen the portal. At 121/161, move/restore the spot.
  At 201/241, replace red with black/restore red on the same mesh. This reuses
  the old material binding, without recycling its ID for different contents.
* thin views opposite faces of a shared relay via two mirrored target tiles:
  frames 1..64 red, 65..128 neutral, 129..192 red. Only the camera changes.
* sides looks directly at the same relay cell from opposite sides. Its E1
  is red on frames 1..64, neutral on 65..128, and red again on 129..192.
* propagation looks at the P5A panel for 32 frames, then the relay for 64.
  The relay's isolated E3 uses the panel's previous E2 publication.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import three_room as base


def script(body):
    return f"""local Fixture = {{step=0}}
function Fixture:update()
    self.step = self.step + 1
    local f = self.step
    {body}
    local x,y,z = entity.position()
    print(string.format("P5B_%s step=%d xyz=%.6f,%.6f,%.6f", self.tag, f, x,y,z))
end
return Fixture
"""


MOTION = script("""local dx = .45 * math.sin(2 * math.pi * ((f-1)%64) / 64)
    entity.set_position(3.5+dx, 1.25, .5)
    entity.set_rotation(math.atan(1.25/math.sqrt(dx*dx+.09)), math.atan(-dx/.3), 0)
    if (f-1)%16 ~= 0 then return end
    self.tag = "MOTION" """)
DOOR = script("""if f ~= 1 and f ~= 41 and f ~= 81 then return end
    if f == 41 then
        entity.set_position(2,1.5,0)
        entity.set_scale(.16,3,6)
    elseif f == 81 then
        entity.set_position(2,1.5,1.5)
        entity.set_scale(.16,3,3)
    end
    self.tag = "DOOR" """)
LIGHT = script("""if f ~= 1 and f ~= 121 and f ~= 161 then return end
    if f == 121 then entity.set_position(-1.6,1.5,4) end
    if f == 161 then entity.set_position(-1.6,1.5,1) end
    self.tag = "LIGHT" """)
THIN = script("""if f ~= 1 and f ~= 65 and f ~= 129 then return end
    if f == 65 then
        entity.set_position(3.5,1.25,-3.47)
        entity.set_rotation(math.atan(1.25/.3), math.pi, 0)
    elseif f == 129 then
        entity.set_position(3.5,1.25,3.55)
        entity.set_rotation(math.atan(1.25/.3), 0, 0)
    end
    self.tag = "THIN" """)


# The two relay faces at z=.05 and z=.03 share the same 1/8 m cell.
# Mirror the P5A relay eye and optical axis across z=.04, preserving 2.2 m depth.
SIDES = script("""if f ~= 1 and f ~= 65 and f ~= 129 then return end
    if f == 65 then
        entity.set_position(1,1.5,-2.17)
        entity.set_rotation(0,0,0)
    elseif f == 129 then
        entity.set_position(1,1.5,2.25)
        entity.set_rotation(0,math.pi,0)
    end
    self.tag = "SIDES" """)
# The same target from a wider pose adds over 2,000 receiver keys.
PRESSURE = script("""if f ~= 1 and f ~= 33 then return end
    if f == 33 then
        entity.set_position(4.5,.48,2.32)
        entity.set_rotation(math.atan(.48/math.sqrt(1+1.52*1.52)), math.atan(-1,-1.52), 0)
    end
    self.tag = "PRESSURE" """)
PROPAGATION = script("""if f ~= 1 and f ~= 33 then return end
    if f == 33 then
        entity.set_position(1,1.5,-.8)
        entity.set_rotation(0,math.pi,0)
    end
    self.tag = "PROPAGATION" """)


def thin_rows(scene, pose="target"):
    # Translate the relay front to z=.05, back to z=.03. Both sides use
    # the same single mesh, material, x/y extent and opposite normals.
    paired = []
    for name, lo, hi, color in scene:
        if name.startswith("control_"):
            continue
        front = (*lo[:2], lo[2]+3.05), (*hi[:2], hi[2]+3.05)
        if name.startswith("relay"):
            paired.append((name, (*lo[:2], .03), front[1], color))
        else:
            paired.append((name, *front, color))
            paired.append(("back_"+name, (*lo[:2], .08-front[1][2]), (*hi[:2], .08-front[0][2]),
                           "grey" if color == "red" else color))
    rows = list(base._runtime_rows(pose, paired))
    light = rows[rows.index(("identity", base._identity("spot")))-1:]
    for row in rows:
        if row[0] == "name":
            name = row[1].strip('"')
        if row[0] == "pos" and name in ("camera", "spot"):
            row = (*row[:3], row[3]+3.05)
        yield row
    for row in light:
        yield {"identity": ("identity", base._identity("back_spot")), "name": ("name", '"back_spot"'),
               "pos": ("pos", -1.6, 1.5, -3.97), "rot": ("rot", 0., math.pi, 0.)}.get(row[0], row)


def runtime(rows, scripts, onscreen):
    for row in rows:
        if row[0] == "name":
            name = row[1].strip('"')
        elif row[0] == "end" and name in scripts:
            yield ("script", f'"_assets/{name}.lua"')
        elif onscreen and row[0] in ("pos", "rot") and name == "camera":
            # Eye, receiver and relay centre align in plan. The relay centre
            # is 24 degrees above the optical axis (30 degree half FOV).
            if row[0] == "pos":
                row = ("pos", 4.5, .48, 2.32)
            else:
                row = ("rot", math.atan2(.48, math.hypot(1., 1.52)), math.atan2(-1., -1.52), 0.)
        yield row


def write_world(world, rows, textures, scripts):
    scene = base._identity("scene")
    run = f"scene-{scene}.primalrun"
    files = dict(textures)
    for name, code in scripts.items():
        files[f"_assets/{name}.lua"] = code.encode()
    files[run] = "".join(" ".join(map(base._runtime_token, row))+"\n" for row in rows).encode()
    bundle = hashlib.sha256()
    for name, data in sorted(files.items()):
        bundle.update(name.encode()+b"\0"+hashlib.sha256(data).digest())
    root = world / "data" / bundle.hexdigest()
    (root / "_assets").mkdir(parents=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    (world / "project.primalworld").write_bytes((
        f"# primal-runtime-world v1\nproject {base._identity('project')}\nentry {scene}\n"
        f'scene {scene} "data/{root.name}/{run}"\n').encode())
    return root.name


def generate(out, control=None):
    out.mkdir(parents=True)
    scene = base.boxes()
    if control is None:
        control = out / "control"
        control.mkdir()
        base.portable_worlds(control, scene)
    base.validate_packages(control)
    textures = {"_assets/"+f.name: f.read_bytes() for f in (control/"target-world").glob("data/*/_assets/*.texture")}
    worlds = {}
    for name, scripts in (("motion", {"camera": MOTION}), ("onscreen", {}),
                          ("pressure", {"camera": PRESSURE}),
                          ("events", {"baffle": DOOR, "spot": LIGHT}), ("thin", {"camera": THIN}),
                          ("sides", {"camera": SIDES}), ("propagation", {"camera": PROPAGATION})):
        if name in ("thin", "sides"):
            rows = thin_rows(scene, "relay" if name == "sides" else "target")
        else:
            rows = base._runtime_rows("panel" if name == "propagation" else "target", scene)
        worlds[name] = write_world(out / f"{name}-world", runtime(rows, scripts, name == "onscreen"), textures, scripts)
    # Symmetry preserves all transfer factors. Only the first reflector changes.
    grey = base.room.srgb(base.room.COLORS["grey"][0])
    ratio = [grey/base.room.srgb(c) for c in base.room.COLORS["red"]]
    result = {"bundles": worlds, "thin_neutral_over_red_rgb": ratio}
    (out / "p5b-rooms.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, help="Existing three_room.py --portable output")
    args = parser.parse_args()
    print(json.dumps(generate(args.out, args.base)))
