#!/usr/bin/env python3
"""Cook the default Play content and optionally assemble Sponza with its connected test room."""

import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from uuid import NAMESPACE_URL, uuid5


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "EngineTest"))
from import_texture import Texture, TextureFlags


def pack_string(value):
    text = value.encode("utf-8")
    return struct.pack("<I", len(text)) + text


def sponza_assets():
    return json.loads((ROOT / "asset-manifests/sponza.json").read_text())["assets"]


def read_sponza(path):
    # Split the existing reference at material boundaries while preserving every
    # packed vertex, triangle, meshlet, card and SDF segment.
    data = path.read_bytes()
    expected = next(asset["sha256"] for asset in sponza_assets()
                    if Path(asset["path"]).name == path.name)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Reference Sponza does not match its manifest: {path}")
    offset = 0

    def read(fmt="I"):
        nonlocal offset
        result = struct.unpack_from("<" + fmt, data, offset)
        offset += struct.calcsize("<" + fmt)
        return result[0] if len(result) == 1 else result

    def read_string():
        nonlocal offset
        size = read()
        result = data[offset:offset + size].decode("utf-8")
        offset += size
        return result

    def read_section(magic, header_size, strides):
        nonlocal offset
        if data[offset:offset + 4] != magic:
            raise ValueError(f"Invalid Sponza section at byte {offset}: expected {magic}")
        offset += 4 + header_size
        for stride in strides:
            count = read()
            offset += count * stride

    read_string()
    materials = [tuple(read_string() for _ in range(3)) for _ in range(read())]
    groups = [[] for _ in materials]
    floor = []
    for _ in range(read()):
        read_string()
        for _ in range(read()):
            begin = offset
            mesh_name = read_string()
            lod, material, stride, flags, vertices, index_size, indices, _ = read("7If")
            if lod != 0 or material >= len(groups):
                raise ValueError("Unexpected material or LOD in the reference model")
            if materials[material][0] == "sponza:floor1":
                points = array("f", data[offset:offset + vertices * 12])
                index_offset = offset + vertices * (12 + stride)
                triangles = array("H" if index_size == 2 else "I", data[index_offset:index_offset + indices * index_size])
                for k in range(0, len(triangles), 3):
                    a, b, c = (points[3 * i:3 * i + 3] for i in triangles[k:k + 3])
                    bx, bz = b[0] - a[0], b[2] - a[2]
                    cx, cz = c[0] - a[0], c[2] - a[2]
                    determinant = bx * cz - bz * cx
                    if determinant == 0:
                        continue
                    u = (a[2] * cx - a[0] * cz) / determinant
                    v = (a[0] * bz - a[2] * bx) / determinant
                    if min(u, v) >= 0 and u + v <= 1:
                        floor.append(a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]))
            offset += vertices * (12 + stride) + indices * index_size
            read_section(b"MSHL", 0, (60, 4, 1))
            read_section(b"SDF ", 36, (2, 1, 2))
            if flags & 0x10:
                read_section(b"UVLM", 0, (8,))
            if flags & 0x20:
                if data[offset:offset + 4] == b"CDB2":
                    read_section(b"CDB2", 4, (32, 32))
                else:
                    read_section(b"CDBK", 0, (32, 32))
            metadata = {"name": mesh_name, "lod_id": 0, "lod_index": 0, "mesh_index": len(groups[material]),
                        "material_index": material, "vertex_count": vertices, "index_count": indices}
            groups[material].append((memoryview(data)[begin:offset], metadata))
    if offset != len(data) or not floor:
        raise ValueError("Reference geometry or floor is incomplete")
    return list(zip(materials, groups)), max(floor), expected


def cook_texture(source, output, *, robot_slot=None, robot_mesh=None, alpha_clip=False):
    texture = Texture()
    texture.import_settings.mip_levels = 1
    texture.import_settings.compress = False
    texture.import_settings.prefer_bc7 = False
    # RGBA8_UNORM in the engine's cooked texture readers on all desktop backends.
    texture.format = texture.import_settings.output_format = 28
    if not texture.import_texture(str(source)):
        raise ValueError(f"Cannot import Play texture {source}")
    if alpha_clip:
        texture.flags |= TextureFlags.AlphaClip
    if robot_slot:
        # glTF stores top-origin UVs. Play's vertex shaders sample 1-v, so
        # reverse the TEXR rows once for all three maps, keeping the UVs
        # used to generate the tangent frame and the source GLB intact.
        base = texture.slices[0][0][0]
        raw = base.raw_content
        pitch = base.row_pitch
        raw = bytearray().join(raw[i:i + pitch] for i in range(len(raw) - pitch, -1, -pitch))
        emission = None
        if robot_slot == "albedo":
            # Base color is sRGB in glTF. Give the charcoal joints a cool
            # graphite finish while keeping the highlights on the shell.
            texture.format = texture.import_settings.output_format = 29
            for channel, (black, white) in enumerate(((22, 159), (32, 180), (45, 194))):
                ramp = bytes(min(255, round(black + (white - black) * v / 184)) for v in range(256))
                raw[channel::4] = raw[channel::4].translate(ramp)
            if robot_mesh is not None:
                from PIL import Image
                from robot_play_emission import robot_emission_mask
                mask = robot_emission_mask(robot_mesh, base.width, base.height)
                emission = Image.frombytes("L", (base.width, base.height), bytes(mask)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                # The luminous parts use their own base color. A narrow cyan
                # rim surrounds a paler core, with the rest of the armor untouched.
                for i, value in enumerate(emission.tobytes()):
                    if value:
                        blend = min(1.0, value / 48)
                        color = (12 + 64 * (value / 255) ** 3, 208 + 37 * value / 255, 255)
                        for channel, target in enumerate(color):
                            j = i * 4 + channel
                            raw[j] = round(raw[j] + (target - raw[j]) * blend)
        elif robot_slot == "orm":
            # The near-mirror raw silver has little diffuse response indoors.
            # Retain Meshy's detail under a satin coating and leave AO intact.
            raw[1::4] = raw[1::4].translate(bytes(85 + round(0.58 * v) for v in range(256)))
            raw[2::4] = raw[2::4].translate(bytes(round(0.22 * v) for v in range(256)))
        base.raw_content = raw
        texture.import_settings.mip_levels = 5
        chain = texture.generate_mip_chain(base)
        if emission is not None:
            # Filter coverage separately. RGBA resizing would premultiply
            # away the light cores, which have zero in the inverse mask.
            texture.flags |= TextureFlags.InverseEmissionMask
            for mip in chain:
                coverage = emission.resize((mip.width, mip.height), Image.Resampling.BOX)
                mip.raw_content[3::4] = coverage.tobytes().translate(bytes(reversed(range(256))))
        texture.mip_levels = len(chain)
        texture.slices = [[[level] for level in chain]]
    texture.import_settings.sources = [source.name]
    if not texture.save(output):
        raise ValueError(f"Cannot write Play texture {output}")


def make_project(reference, project, scratch):
    from PIL import Image

    groups, floor_y, source_hash = read_sponza(reference)
    tangent_frame = any(a["id"] == "sponza-tangent" and a["sha256"] == source_hash for a in sponza_assets())
    content = project / "Content" / "Sponza"
    scenes = project / "Scenes"
    content.mkdir(parents=True, exist_ok=True)
    scenes.mkdir(parents=True, exist_ok=True)
    textures = reference.parent / "models" / "Sponza"
    ids = {path.name.lower(): path for path in textures.glob("*.png")}

    def guid(key):
        return str(uuid5(NAMESPACE_URL, f"primal-sponza-play/{key}"))

    def save(asset, data):
        asset.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def component(kind, **values):
        return {"$type": kind, "Data": values}

    def entity(key, name, *components):
        return {"EntityGuid": guid(key), "Name": name, "IsEnabled": True, "Components": components}

    entities = []
    materials = {}
    solid_materials = {"bricks1", "arch1", "ceiling1", "floor1", "column_a1", "column_b1", "column_c1",
                       "details1", "Material__299", "Material__301", "vase1", "vase_round1"}
    for number, ((name, diffuse, normal), bodies) in enumerate(groups):
        if not bodies:
            continue
        stem = f"sponza-{number:02}"
        mesh = content / f"{stem}.mesh"
        # Only the verified tangent source declares independent handedness and
        # tangent Z. The same textures are also used on unrelated room meshes.
        with mesh.open("wb") as out:
            out.write(struct.pack("<IfII", 1, -1.0, len(bodies), sum(len(body) for body, _ in bodies)))
            for body, _ in bodies:
                if not tangent_frame:
                    out.write(body)
                    continue
                flags_at = 16 + struct.unpack_from("<I", body)[0]  # name, LOD, material, stride
                flags = struct.unpack_from("<I", body, flags_at)[0]
                out.write(body[:flags_at])
                out.write(struct.pack("<I", flags | 0x80))
                out.write(body[flags_at + 4:])
        model = mesh.with_suffix(".model.json")
        save(model, {"version": 1, "source": reference.name, "mesh": mesh.name,
                    "materials": [{"name": name, "diffuse": diffuse, "normal": normal}],
                    "submeshes": [metadata for _, metadata in bodies]})
        save(model.with_suffix(".json.meta"), {"MetaVersion": 1, "Guid": guid(stem), "Importer": "UnknownImporter",
                                             "Settings": {}, "IsValid": True})

        material_guids = []
        if diffuse:
            albedo = ids[diffuse.lower()]
            image_stem = albedo.stem.rsplit("_", 1)[0].lower()
            slots = [albedo, ids.get(normal.lower() or image_stem + "_normal.png"), None]
            alpha_clip = image_stem in ("sponza_thorn", "vaseplant")
            # All three colors of each cloth share the same weave.
            if image_stem.startswith(("sponza_curtain_", "sponza_fabric_")):
                finish = image_stem.rsplit("_", 1)[0]
                rough = ids[finish + "_roughness.png"]
                metal = ids[finish + "_metallic.png"]
            else:
                rough = ids.get(image_stem + "_roughness.png")
                metal = ids.get(image_stem + "_metallic.png")
            if rough or metal:
                with Image.open(rough or metal) as image:
                    size = image.size
                roughness = Image.open(rough).convert("RGB").getchannel(0) if rough else Image.new("L", size, 128)
                metallic = Image.open(metal).convert("RGB").getchannel(0) if metal else Image.new("L", size)
                slots[2] = scratch / f"{stem}-orm.png"
                Image.merge("RGB", (Image.new("L", size, 255), roughness.resize(size), metallic.resize(size))).save(slots[2])

            graph = {"nodes": [{"type": "MaterialOutput"}], "connections": []}
            for pin, source in enumerate(slots, 4):
                if source is None:
                    continue
                texture = content / f"{stem}-{pin}.texture"
                cook_texture(source, texture, alpha_clip=alpha_clip and pin == 4)
                graph["connections"].append({"from_node": len(graph["nodes"]), "from_pin": 0, "to_node": 0, "to_pin": pin})
                graph["nodes"].append({"type": "ConstantTexture", "params": {"asset_path": texture.relative_to(project).as_posix()}})
            if alpha_clip:
                # The editor evaluates pin 7 to choose the technique on the mesh owner.
                graph["connections"].append({"from_node": len(graph["nodes"]), "from_pin": 0, "to_node": 0, "to_pin": 7})
                graph["nodes"].append({"type": "ConstantFloat", "params": {"value": 1.0}})
            material = content / f"{stem}.material.json"
            mat_guid = guid(stem + "/material")
            save(material, {"SchemaVersion": 2, "Name": name, "ShaderGuid": "00000000-0000-0000-0000-000000000000",
                            "RenderState": {"Surface": "AlphaClip" if alpha_clip else "Opaque", "CullMode": "Back", "DepthWrite": True, "DepthTest": True},
                            "Parameters": {}, "Textures": {}})
            save(material.with_suffix(".json.meta"), {"MetaVersion": 1, "Guid": mat_guid, "Importer": "MaterialImporter",
                                                    "Settings": {}, "IsValid": True})
            save(material.with_suffix(".material.graph.json"), graph)
            material_guids = [mat_guid]
        materials[name.removeprefix("sponza:")] = material_guids
        components = [component("transform"), component("meshRenderer", MeshGuid=guid(stem),
                      MaterialGuids=material_guids, CastShadow=True, ReceiveShadow=True)]
        if name.removeprefix("sponza:") in solid_materials:
            components.append(component("metadata", Tags=["primal.play-mesh-collision"]))
        entities.append(entity(stem, name, *components))

    # Face the long axis. The high arcade occludes the sun on both sides.
    spawn = component("transform", PositionY=floor_y, RotationY=math.pi / 2)
    sun = component("light", LightType=0, Intensity=8, Photometric=True, ColorR=1, ColorG=.94, ColorB=.83, CastShadow=True)
    fill = component("light", LightType=1, Intensity=1000, Range=9, ColorR=.83, ColorG=.91, ColorB=1,
                     CastShadow=False, Photometric=True)
    for x in (-9, 4, 10):
        entities.append(entity(f"arcade-light-{x}", f"Arcade Light {x}",
            component("transform", PositionX=x, PositionY=3.8),
            component("light", LightType=1, Intensity=1900, Range=9, ColorR=1, ColorG=.93, ColorB=.85,
                      CastShadow=False, Photometric=True)))
    entities.extend([
        entity("spawn", "Player Init Point", spawn,
               component("metadata", Tags=["primal.player-init"])),
        entity("sun", "Sun", component("transform", RotationX=1.4486233), sun),
        entity("courtyard-light", "Courtyard Light", component("transform", PositionX=-2, PositionY=3, PositionZ=-2), fill),
        entity("gallery-step", "Gallery Stone Step",
               component("transform", PositionX=2.8, PositionY=floor_y + 0.06, PositionZ=4.93,
                         ScaleX=2.4, ScaleY=0.12, ScaleZ=1.38),
               component("meshRenderer", BuiltinMesh=2, MaterialGuids=materials["floor1"]),
               component("collider", Shape=0, HalfX=1.2, HalfY=0.06, HalfZ=0.69, Layer=0)),
    ])
    # The exposed gallery edge has one raised stone threshold at X=-1.70..0.41.
    # Keep the doorway walkable up to the outer end of that threshold.
    for key, label, x, z, half_x in (
        ("west", "Gallery West Boundary", -8.0, 5.72, 6.35),
        ("east", "Gallery East Boundary", 6.72, 5.72, 6.37),
        ("door", "Gallery Door Boundary", -0.65, 6.2, 1.08),
    ):
        entities.append(entity(f"gallery-boundary-{key}", label,
            component("transform", PositionX=x, PositionY=1.15, PositionZ=z),
            component("collider", Shape=0, HalfX=half_x, HalfY=1.25, HalfZ=0.10, Layer=0)))
    # Arrivals face the casting wall and stand beside the pad, not inside it.
    entities.append(entity("gallery-arrival", "Gallery Arrival",
        component("transform", PositionX=8, PositionY=floor_y, RotationY=1.57079633)))
    room = [
        entity("room-spawn", "Player Init Point", component("transform", RotationY=1.57079633),
               component("metadata", Tags=["primal.player-init"])),
        entity("room-sun", "Sun", component("transform", RotationX=1.2),
               component("light", LightType=0, Intensity=7.2, Photometric=True, ColorR=1, ColorG=0.96, ColorB=0.87, CastShadow=True)),
        entity("room-light", "Room Lantern", component("transform", PositionX=-1, PositionY=3, PositionZ=1.5),
               component("light", LightType=1, Intensity=3600, Range=8, ColorR=1, ColorG=0.76, ColorB=0.52,
                         Photometric=True, CastShadow=True)),
    ]
    # Open skylight, with the interior wall faces at x=±4 and z=±3 metres.
    for key, label, x, y, z, sx, sy, sz, material in (
        ("floor", "Stone Floor", 0, -0.1, 0, 8.4, 0.2, 6.4, "floor1"),
        ("east", "Casting Wall", 4.1, 2, 0, 0.2, 4, 6, "bricks1"),
        ("west", "Entry Wall", -4.1, 2, 0, 0.2, 4, 6, "bricks1"),
        ("north", "North Wall", 0, 2, 3.1, 8.4, 4, 0.2, "arch1"),
        ("south", "South Wall", 0, 2, -3.1, 8.4, 4, 0.2, "arch1"),
    ):
        room.append(entity(f"room-{key}", label,
            component("transform", PositionX=x, PositionY=y, PositionZ=z, ScaleX=sx, ScaleY=sy, ScaleZ=sz),
            component("meshRenderer", BuiltinMesh=2, MaterialGuids=materials[material]),
            component("collider", Shape=0, HalfX=sx / 2, HalfY=sy / 2, HalfZ=sz / 2, Layer=0)))
    for side, z in (("Left", -1.85), ("Right", 1.85)):
        room.append(entity(f"room-banner-{side}", f"{side} Crimson Banner",
            component("transform", PositionX=3.985, PositionY=2.35, PositionZ=z, ScaleX=0.02, ScaleY=2.8, ScaleZ=0.82),
            component("meshRenderer", BuiltinMesh=2, MaterialGuids=materials["fabric_a1"], CastShadow=False)))

    # The visible pad defines the walk-in footprint. A collider would block the player.
    for source, key, x, y, target, label in (
        (entities, "gallery", 8, floor_y, "room-spawn", "Test Room"),
        (room, "room", 0, 0, "gallery-arrival", "Sponza"),
    ):
        source.append(entity(f"{key}-portal", f"Portal to {label}",
            component("transform", PositionX=x, PositionY=y + 0.006, PositionZ=-1.1, ScaleX=1, ScaleY=0.012, ScaleZ=0.7),
            component("meshRenderer", BuiltinMesh=2, MaterialGuids=materials["fabric_d1"], CastShadow=False),
            component("metadata", Tags=["primal.play-portal"]),
            component("crossSceneReference", Target=guid(target), Label=label)))
        source.append(entity(f"{key}-beacon", "Portal Beacon",
            component("transform", PositionX=x, PositionY=y + 0.4, PositionZ=-1.1),
            component("light", LightType=1, Intensity=36, Range=1.1, ColorR=0.1, ColorG=0.76, ColorB=1,
                      Photometric=True, CastShadow=False)))

    scene, room_id = guid("scene"), guid("test-room")
    save(scenes / f"{scene}.scene", {"SchemaVersion": 2, "$id": scene, "Name": "Sponza", "IsActive": True, "Entities": entities})
    save(scenes / f"{room_id}.scene", {"SchemaVersion": 2, "$id": room_id, "Name": "Test Room", "IsActive": False, "Entities": room})
    save(project / "Sponza.primal", {"SchemaVersion": 2, "ProjectGuid": guid("project"), "Name": "Sponza",
                                     "BuildConfig": "Debug", "DefaultScene": scene, "Scenes": [scene, room_id]})
    print(f"Sponza reference SHA-256 {source_hash}, identity transform, floor Y={floor_y:.6f}, "
          f"{sum(len(bodies) for _, bodies in groups)} original mesh parts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, required=True, help="Verified robot_v1_zoned.glb")
    parser.add_argument("--run", type=Path, required=True, help="Verified meshy_run.glb")
    parser.add_argument("--contenttools", type=Path, required=True, help="Built ContentTools native library")
    parser.add_argument("--output", type=Path, required=True, help="Content/DefaultPlay output directory")
    parser.add_argument("--sponza", "--robot-showcase", type=Path,
                        help="Verified SponzaTangentFrames.model, with its textures beside it")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="primal-default-play-") as temporary:
        scratch = Path(temporary)
        posed = scratch / "robot_v1_play.glb"
        run_source = scratch / "meshy_run.glb"
        shutil.copyfile(args.run, run_source)
        subprocess.run([sys.executable, ROOT / "scripts/robot_play_poses.py", args.robot.resolve(), posed,
                        "--run", run_source], check=True)
        # Keep the standalone run resource for consumers of earlier kits.
        for source, destination, clips in ((posed, args.output, 8), (run_source, scratch, 1)):
            subprocess.run([sys.executable, ROOT / "scripts/robot_asset_verify.py", "--glb", source,
                            "--contenttools", args.contenttools.resolve(), "--min-clips", str(clips),
                            "--require-textures", "--workdir", destination], check=True)
        shutil.copyfile(scratch / "meshy_run.anims", args.output / "meshy_run.anims")
        model = args.output / "robot_v1_play.model.json"
        material = json.loads(model.read_text(encoding="utf-8"))["materials"][0]
        for slot, output in (("diffuse", "albedo"), ("normal", "normal"), ("orm", "orm")):
            cook_texture(scratch / material[slot], args.output / f"{output}.texture",
                         robot_slot=output, robot_mesh=args.robot)
        # The runtime package uses fixed relative names and carries no machine paths.
        model.unlink()
        (args.output / "robot_v1_play.skel.report.json").unlink()
        for default_asset in (ROOT / "PrimalEditor_Avalonia/Assets/DefaultPlay").iterdir():
            if default_asset.is_file():
                shutil.copyfile(default_asset, args.output / default_asset.name)
        if args.sponza:
            make_project(args.sponza.resolve(), args.output.parent.parent, scratch)


if __name__ == "__main__":
    main()
