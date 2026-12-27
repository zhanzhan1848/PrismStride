#!/usr/bin/env python3
"""Exercise the Play capsule against the pinned Sponza triangles and authored boundaries."""

import argparse
from array import array
import ctypes as c
import json
from pathlib import Path
import struct
import sys
import zlib

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_default_play import TextureFlags, read_sponza


class PhysicsSettings(c.Structure):
    _fields_ = [("gravity", c.c_float * 3), ("bodies", c.c_uint32), ("workers", c.c_uint32),
                ("fixed_dt", c.c_float), ("max_steps", c.c_uint32)]


class Body(c.Structure):
    _fields_ = [("shape", c.c_uint32), ("mode", c.c_uint32), ("half", c.c_float * 3),
                ("position", c.c_float * 3), ("rotation", c.c_float * 3), ("mass", c.c_float),
                ("restitution", c.c_float), ("friction", c.c_float), ("layer", c.c_uint32), ("debug", c.c_uint32)]


def check_cooked_sponza(project, reference, groups, entities):
    content = project / "Content/Sponza"
    sources = reference.parent / "models/Sponza"
    enabled = {entity["Name"]: {c["$type"]: c["Data"] for c in entity["Components"]}
               for entity in entities if entity["IsEnabled"]}
    meshes = {f"sponza-{i:02}.mesh" for i, (_, bodies) in enumerate(groups) if bodies}
    assert {p.name for p in content.glob("*.mesh")} == meshes, "Sponza mesh set differs from the source"
    parts = triangles = plants = fabrics = 0
    for i, ((name, diffuse, normal), bodies) in enumerate(groups):
        if not bodies:
            continue
        stem = f"sponza-{i:02}"
        transform = enabled[name]["transform"]
        for key, default in (("Position", 0), ("Rotation", 0), ("Scale", 1)):
            assert all(transform.get(key + axis, default) == default for axis in "XYZ"), (name, transform)
        renderer = enabled[name]["meshRenderer"]
        model = json.loads((content / f"{stem}.model.json").read_text())
        meta = json.loads((content / f"{stem}.model.json.meta").read_text())
        assert renderer["MeshGuid"] == meta["Guid"] and meta["IsValid"], name
        assert model["materials"] == [{"name": name, "diffuse": diffuse, "normal": normal}], name
        assert model["mesh"] == f"{stem}.mesh" and model["submeshes"] == [m for _, m in bodies], name
        # The pinned tangent fixture sets one metadata bit. Compare all other
        # bytes, including every vertex, index, meshlet, card and SDF.
        with (content / model["mesh"]).open("rb") as mesh:
            assert struct.unpack("<IfII", mesh.read(16)) == (1, -1., len(bodies), sum(len(b) for b, _ in bodies)), name
            for body, child in bodies:
                cooked = bytearray(mesh.read(len(body)))
                flag = 16 + len(child["name"].encode("utf-8"))
                assert cooked[flag] == body[flag] | 0x80, (name, child["name"])
                cooked[flag] = body[flag]
                assert cooked == body, (name, child["name"])
                parts += 1
                triangles += child["index_count"] // 3
            assert not mesh.read(1), name

        plant = diffuse in ("Sponza_Thorn_diffuse.png", "VasePlant_diffuse.png")
        if not plant and not name.startswith("sponza:fabric_"):
            continue
        plants += int(plant)
        fabrics += int(not plant)
        material = json.loads((content / f"{stem}.material.json").read_text())
        meta = json.loads((content / f"{stem}.material.json.meta").read_text())
        assert renderer["MaterialGuids"] == [meta["Guid"]] and meta["IsValid"], name
        assert material["Name"] == name and material["RenderState"]["Surface"] == ("AlphaClip" if plant else "Opaque"), name
        graph = json.loads((content / f"{stem}.material.material.graph.json").read_text())
        assert graph["nodes"][0]["type"] == "MaterialOutput", name
        links = {link["to_pin"]: graph["nodes"][link["from_node"]] for link in graph["connections"]
                 if link["to_node"] == 0 and link["from_pin"] == 0}
        if plant:
            assert links.pop(7) == {"type": "ConstantFloat", "params": {"value": 1.0}}, name
        assert set(links) == {4, 5, 6}, (name, links)
        for pin, node in links.items():
            path = content / f"{stem}-{pin}.texture"
            assert node["type"] == "ConstantTexture" and project / node["params"]["asset_path"] == path, path
            data = path.read_bytes()
            magic, version, size = struct.unpack_from("<4sII", data)
            assert (magic, version) == (b"TEXR", 1), path
            w, h, layers, flags, levels, fmt, length = struct.unpack_from("<7I", data, 40 + size)
            assert (layers, levels, fmt, length) == (1, 1, 28, len(data) - 68 - size), path
            assert bool(flags & TextureFlags.AlphaClip) == (plant and pin == 4), path
            assert not flags & TextureFlags.InverseEmissionMask, path
            raw = zlib.decompress(data[68 + size:])
            assert struct.unpack_from("<4I", raw) == (w, h, w * 4, w * h * 4), path
            pixels = raw[16:]
            if pin in (4, 5):
                source = diffuse if pin == 4 else diffuse.replace("_diffuse.png", "_normal.png")
                with Image.open(sources / source) as original:
                    assert original.size == (w, h) and original.convert("RGBA").tobytes() == pixels, path
                if plant and pin == 4:
                    assert min(pixels[3::4]) < 128 <= max(pixels[3::4]), path
            else:
                # Curtain and fabric variants share the weave maps across all three colors.
                finish = diffuse.rsplit("_", 1 if plant else 2)[0]
                with Image.open(sources / f"{finish}_roughness.png") as rough:
                    assert pixels[1::4] == rough.convert("RGB").getchannel(0).tobytes(), path
                if plant:
                    assert not any(pixels[2::4]), path
                else:
                    with Image.open(sources / f"{finish}_metallic.png") as metal:
                        assert pixels[2::4] == metal.convert("RGB").getchannel(0).tobytes(), path
                assert pixels[::4] == pixels[3::4] == b"\xff" * (w * h), path
    assert (len(meshes), parts, triangles, plants, fabrics) == (25, 393, 262267, 2, 6)
    return {"meshes": len(meshes), "parts": parts, "triangles": triangles,
            "plantMaterials": plants, "clothMaterials": fabrics, "verifiedTextures": 3 * (plants + fabrics)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--engine", type=Path)
    mode.add_argument("--assets-only", action="store_true", help="Verify the cooked Sponza project without native physics")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    groups, floor_y, asset_sha = read_sponza(args.source)
    project = json.loads((args.project / "Sponza.primal").read_text())
    scene_id = project["DefaultScene"]
    room_id, = (key for key in project["Scenes"] if key != scene_id)
    courtyard_doc, room_doc = (json.loads((args.project / "Scenes" / f"{key}.scene").read_text())
                               for key in (scene_id, room_id))
    assert courtyard_doc["Name"] == "Sponza" and room_doc["Name"] == "Test Room"
    entities = courtyard_doc["Entities"]
    cooked = check_cooked_sponza(args.project, args.source, groups, entities)
    if args.assets_only:
        result = json.dumps({"assetSha256": asset_sha, "cooked": cooked}, indent=2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
        print(result)
        return
    for source, target, arrival in ((courtyard_doc, room_doc, "Player Init Point"),
                                    (room_doc, courtyard_doc, "Gallery Arrival")):
        pad, = (entity for entity in source["Entities"] for item in entity["Components"]
                if "primal.play-portal" in item["Data"].get("Tags", []))
        parts = {c["$type"]: c["Data"] for c in pad["Components"]}
        assert parts["meshRenderer"]["BuiltinMesh"] == 2 and "collider" not in parts
        landing, = (e for e in target["Entities"] if e["EntityGuid"] == parts["crossSceneReference"]["Target"])
        assert landing["Name"] == arrival
        if source is courtyard_doc:
            gallery_pad = parts["transform"]
        else:
            gallery_arrival = next(c["Data"] for c in landing["Components"] if c["$type"] == "transform")
    solids = {entity["Name"] for entity in entities for component in entity["Components"]
              if "primal.play-mesh-collision" in component["Data"].get("Tags", [])}
    vertices, indices = array("f"), array("I")
    for material, parts in groups:
        if material[0] not in solids:
            continue
        for raw, _ in parts:
            offset = 4 + struct.unpack_from("<I", raw)[0]
            _, _, stride, _, count, index_size, index_count, _ = struct.unpack_from("<7If", raw, offset)
            offset += 32
            base = len(vertices) // 3
            vertices.frombytes(raw[offset:offset + count * 12].tobytes())
            index_start = offset + count * (12 + stride)
            indices.extend(base + value for value in array("H" if index_size == 2 else "I",
                           raw[index_start:index_start + index_count * index_size].tobytes()))
    assert len(solids) >= 10 and len(indices) > 30000

    engine = c.CDLL(str(args.engine.resolve()))
    F, U, H = c.c_float, c.c_uint32, c.c_uint64
    signatures = {
        "PhysicsInitialize": (U, c.POINTER(PhysicsSettings)), "PhysicsShutdown": (None,),
        "PhysicsIsRunning": (U,), "PhysicsBodyCreateMesh": (H, c.POINTER(Body), c.POINTER(F), U, c.POINTER(U), U),
        "PhysicsBodyCreate": (H, c.POINTER(Body)), "PhysicsBodyRemove": (U, H),
        "CreateEntity": (U, F, F, F), "RemoveGameEntity": (None, U),
        "AddEntityCollider": (U, U, U, c.POINTER(F), c.POINTER(F), U, U), "PhysicsEntityBody": (H, U),
        "PhysicsRaycast": (U, c.POINTER(F), c.POINTER(F), F, c.POINTER(F)),
        "PhysicsCharacterSpawnEntity": (U, U, c.POINTER(F)), "PhysicsCharacterRemoveEntity": (None, U),
        "PhysicsCharacterGetEntityState": (U, U, c.POINTER(F)),
        "PhysicsCharacterStepEntity": (U, U, F, F, F, U),
    }
    for name, (result, *params) in signatures.items():
        method = getattr(engine, name)
        method.argtypes, method.restype = params, result

    assert c.sizeof(PhysicsSettings) == 28 and c.sizeof(Body) == 64
    dt = 1 / 60
    assert engine.PhysicsInitialize(c.byref(PhysicsSettings((0, -9.81, 0), 4096, 0, dt, 5)))
    active, bodies = [], []
    states = (F * 8)()

    def state(entity):
        assert engine.PhysicsCharacterGetEntityState(entity, states)
        return {"position": list(states[:3]), "grounded": bool(states[3]), "speed": states[4], "blocked": bool(states[5])}

    def spawn(x, z, expected=1):
        entity = engine.CreateEntity(x, floor_y, z)
        assert entity != 0xFFFFFFFF
        active.append(entity)
        result = engine.PhysicsCharacterSpawnEntity(entity, (F * 8)(x, floor_y, z, 0.29, 1.8, 2.4, 80, 0))
        assert result == expected, (x, floor_y, z, result, expected)
        return entity

    def walk(entity, x, z, frames):
        frames_out = []
        for _ in range(frames):
            assert engine.PhysicsCharacterStepEntity(entity, dt, x, z, 0)
            frames_out.append(state(entity))
        return frames_out

    try:
        # An unloaded scene's exit box must no longer intercept the next scene's cast.
        boundary = engine.CreateEntity(2.8, 1, 5.72)
        assert engine.AddEntityCollider(boundary, 0, (F * 3)(1, 1, .1), (F * 3)(), 0, 0)
        ray = ((F * 3)(2.8, .92, 4.93), (F * 3)(0, 0, 1), 24, (F * 6)())
        assert engine.PhysicsEntityBody(boundary) and engine.PhysicsRaycast(*ray)
        assert abs(ray[3][2] - 5.62) < .001
        engine.RemoveGameEntity(boundary)
        assert not engine.PhysicsEntityBody(boundary) and not engine.PhysicsRaycast(*ray)
        spawn(0, 0, 2)
        bodies.append(engine.PhysicsBodyCreateMesh(c.byref(Body(mode=0, friction=0.2)),
            (F * len(vertices)).from_buffer(vertices), len(vertices) // 3,
            (U * len(indices)).from_buffer(indices), len(indices)))
        for entity in entities:
            components = {item["$type"]: item["Data"] for item in entity["Components"]}
            if "collider" not in components:
                continue
            collider, transform = components["collider"], components["transform"]
            bodies.append(engine.PhysicsBodyCreate(c.byref(Body(mode=0, friction=0.2, layer=collider["Layer"],
                position=tuple(transform.get(f"Position{axis}", 0) for axis in "XYZ"),
                half=tuple(collider[f"Half{axis}"] for axis in "XYZ")))))
        assert len(bodies) == 5 and all(bodies)
        assert not engine.PhysicsIsRunning()

        courtyard = spawn(0, 0)
        origin = state(courtyard)
        assert origin["grounded"] and abs(origin["position"][1] - floor_y) < 0.005
        wall = walk(courtyard, 1, 0, 420)[-1]
        assert 12.1 < wall["position"][0] < 13.1 and wall["grounded"] and wall["blocked"] and wall["speed"] < 0.1, wall

        # From the return anchor, one short strafe reaches the dark gallery pad.
        visitor = spawn(gallery_arrival["PositionX"], gallery_arrival.get("PositionZ", 0))
        portal = walk(visitor, 0, -1, 28)[-1]
        px, py, pz = portal["position"]
        assert portal["grounded"] and not portal["blocked"], portal
        assert abs(px - gallery_pad["PositionX"]) <= gallery_pad["ScaleX"] / 2
        assert abs(pz - gallery_pad["PositionZ"]) <= gallery_pad["ScaleZ"] / 2
        assert abs(py - gallery_pad["PositionY"]) < .02

        column_player = spawn(1.22, 0)
        blocked_column = walk(column_player, 0, 1, 80)[-1]
        assert 1.2 < blocked_column["position"][2] < 1.8 and blocked_column["speed"] < 0.1, blocked_column
        walk(column_player, -1, 0, 32)
        round_column = walk(column_player, 0, 1, 56)[-1]
        assert 3 < round_column["position"][2] < 4.5 and round_column["speed"] > 2, round_column

        door = walk(spawn(-0.65, 0), 0, 1, 220)[-1]
        assert 5.45 < door["position"][2] < 5.65 and door["grounded"] and door["blocked"], door
        step_trace = walk(spawn(2.8, 0), 0, 1, 220)
        raised = max(sample["position"][1] for sample in step_trace)
        assert abs(raised - (floor_y + 0.12)) < 0.025, raised
        assert any(sample["grounded"] and sample["position"][1] > floor_y + 0.09 and sample["speed"] > 1
                   for sample in step_trace), "Character never walked on the visible stone step"
        boundary = step_trace[-1]
        assert 5.2 < boundary["position"][2] < 5.4 and boundary["grounded"] and boundary["blocked"], boundary

        jumper = spawn(0, 0)
        jump_trace = []
        for index in range(100):
            assert engine.PhysicsCharacterStepEntity(jumper, dt, 0, 0, index in (0, 18))
            jump_trace.append(state(jumper))
        peak = max(sample["position"][1] for sample in jump_trace)
        land = next(i for i, sample in enumerate(jump_trace) if i > 10 and sample["grounded"])
        assert 0.8 < peak - floor_y < 1.1 and 45 < land < 60 and all(x["grounded"] for x in jump_trace[land:])
        assert engine.PhysicsCharacterStepEntity(jumper, dt, 0, 0, 1) and not state(jumper)["grounded"]
        spawn(1.50, 2.06, 3)
        spawn(0, 15, 2)
        assert not engine.PhysicsIsRunning()

        summary = {"assetSha256": asset_sha, "cooked": cooked, "triangleCount": len(indices) // 3,
                   "origin": origin, "wall": wall,
                   "column": blocked_column, "aroundColumn": round_column, "closedDoor": door,
                   "exitBoundary": boundary, "portal": portal, "stepHeight": raised - floor_y, "jumpPeakY": peak, "landStep": land + 1}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary), flush=True)
    finally:
        for entity in active:
            engine.PhysicsCharacterRemoveEntity(entity)
            engine.RemoveGameEntity(entity)
        for body in bodies:
            if body:
                engine.PhysicsBodyRemove(body)
        engine.PhysicsShutdown()


if __name__ == "__main__":
    main()
