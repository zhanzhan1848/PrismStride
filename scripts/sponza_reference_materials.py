"""Bake V5 Sponza materials into a generated Play project's main scene only."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import NAMESPACE_URL, uuid5

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "EngineTest"))
from import_texture import Slice, Texture, TextureFlags


def _floor_byte(value):
    # CardSurfaceIdentity.h::ScaleTextureRgb, linear albedo x0.5, alpha unchanged.
    u = value / 255
    linear = (u / 12.92 if u <= .04045 else ((u + .055) / 1.055) ** 2.4) * .5
    encoded = 12.92 * linear if linear <= .0031308 else 1.055 * linear ** (1 / 2.4) - .055
    return int(encoded * 255 + .5)


def _floor_albedo(rgba, *, art):
    # Native mode 7 uses the source bytes. The art preset darkens only RGB.
    if not art:
        return rgba
    return rgba.point([_floor_byte(i) for i in range(256)] * 3 + list(range(256)))


def _texture(path, image, source, *, srgb=False, clip=False):
    texture = Texture()
    texture.width, texture.height = image.size
    texture.import_settings.mip_levels = 1
    texture.import_settings.sources = [source]
    texture.import_settings.prefer_bc7 = texture.import_settings.compress = False
    texture.import_settings.output_format = texture.format = 29 if srgb else 28
    texture.flags = TextureFlags.HasAlpha
    if srgb:
        texture.flags |= TextureFlags.IsSRGB
    if clip:
        texture.flags |= TextureFlags.AlphaClip
    texture.slices = [[[Slice().from_image(image)]]]
    if not texture.save(path):
        raise OSError(f"Could not cook {path}")


def _save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def apply_reference_materials(project: Path, reference: Path, *, art=False):
    """Run after prepare_default_play.make_project. Re-running never scales the floor twice."""
    project = Path(project)
    scene_id = json.loads((project / "Sponza.primal").read_text())["DefaultScene"]
    scene_path = project / "Scenes" / f"{scene_id}.scene"
    scene = json.loads(scene_path.read_text())
    if scene["Name"] != "Sponza":
        raise ValueError("Expected the generated Sponza Play project")
    content = project / "Content" / "Sponza"
    out = content / "DynamicGI"
    out.mkdir(exist_ok=True)
    sources = {p.name.lower(): p for p in (Path(reference).parent / "models/Sponza").glob("*.png")}
    manifest = json.loads((ROOT / "asset-manifests/sponza.json").read_text())["assets"]
    hashes = {Path(a["path"]).name.lower(): a["sha256"] for a in manifest}
    # Match TestVulkanSponzaRenderGraph's explicit fallback layers. Some backends
    # reserve array layer zero for absent maps, others may have a real texture there.
    white, flat, neutral = (out / f"{name}.texture" for name in ("white", "flat", "neutral"))
    for path, rgb in ((white, (255, 255, 255)), (flat, (128, 128, 255)), (neutral, (255, 128, 0))):
        _texture(path, Image.new("RGBA", (1024, 1024), (*rgb, 255)), path.stem, srgb=path == white)

    material_ids = {}
    mesh_materials = {}
    meshes = floor_meshes = cloth_meshes = 0
    for model in sorted(content.glob("sponza-??.model.json")):
        data = json.loads(model.read_text())
        material, = data["materials"]
        stem = model.name.removesuffix(".model.json")
        count = len(data["submeshes"])
        meshes += count
        key = material["diffuse"].lower()
        clip = key in ("sponza_thorn_diffuse.png", "vaseplant_diffuse.png")
        new_id = str(uuid5(NAMESPACE_URL, f"primal-sponza-play/dynamic-gi/{stem}"))
        mesh_id = json.loads((content / f"{stem}.model.json.meta").read_text())["Guid"]
        mesh_materials[mesh_id] = new_id
        if key:
            if key not in sources or hashlib.sha256(sources[key].read_bytes()).hexdigest() != hashes.get(key):
                raise ValueError(f"Unexpected source image for {stem}: {key}")
            original = json.loads((content / f"{stem}.material.json.meta").read_text())["Guid"]
            material_ids[original] = new_id
            albedo, normal, orm = out / f"{stem}-4.texture", content / f"{stem}-5.texture", content / f"{stem}-6.texture"
            with Image.open(sources[key]) as source:
                rgba = source.convert("RGBA")
                if key == "sponza_floor_diffuse.png":
                    floor_meshes += count
                    rgba = _floor_albedo(rgba, art=art)
                _texture(albedo, rgba, sources[key].name, srgb=True, clip=clip)
            # V5 searches per-colour maps. Only Play substitutes a shared weave.
            if key.startswith(("sponza_fabric_", "sponza_curtain_")):
                orm = neutral
                cloth_meshes += count
        else:
            albedo, normal, orm = white, flat, neutral

        graph = {"nodes": [{"type": "MaterialOutput"}], "connections": []}
        for pin, tex in enumerate((albedo, normal, orm), 4):
            if not tex.is_file():
                raise FileNotFoundError(tex)
            graph["connections"].append({"from_node": len(graph["nodes"]), "from_pin": 0, "to_node": 0, "to_pin": pin})
            graph["nodes"].append({"type": "ConstantTexture", "params": {"asset_path": tex.relative_to(project).as_posix()}})
        if clip:
            graph["connections"].append({"from_node": len(graph["nodes"]), "from_pin": 0, "to_node": 0, "to_pin": 7})
            graph["nodes"].append({"type": "ConstantFloat", "params": {"value": 1.0}})
        _save(out / f"{stem}.material.material.graph.json", graph)
        _save(out / f"{stem}.material.json", {
            "SchemaVersion": 2, "Name": material["name"], "ShaderGuid": "00000000-0000-0000-0000-000000000000",
            "RenderState": {"Surface": "AlphaClip" if clip else "Opaque", "CullMode": "Back",
                            "DepthWrite": True, "DepthTest": True}, "Parameters": {}, "Textures": {}})
        _save(out / f"{stem}.material.json.meta", {
            "MetaVersion": 1, "Guid": new_id, "Importer": "MaterialImporter", "Settings": {}, "IsValid": True})

    if (meshes, floor_meshes, cloth_meshes, len(material_ids), len(mesh_materials)) != (393, 2, 18, 24, 25):
        raise ValueError("Unexpected Sponza Play mesh/material layout")
    for entity in scene["Entities"]:
        for component in entity["Components"]:
            if component["$type"] != "meshRenderer":
                continue
            renderer = component["Data"]
            if renderer.get("MeshGuid") in mesh_materials:
                renderer["MaterialGuids"] = [mesh_materials.pop(renderer["MeshGuid"])]
            elif renderer.get("MaterialGuids"):
                renderer["MaterialGuids"] = [material_ids.get(guid, guid) for guid in renderer["MaterialGuids"]]
    if mesh_materials:
        raise ValueError("Missing Sponza mesh renderers in Play scene")
    _save(scene_path, scene)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Generated Sponza Play project directory")
    parser.add_argument("reference", type=Path, help="Source .model next to models/Sponza/")
    parser.add_argument("--art", action="store_true", help="Use the older reference floor albedo")
    args = parser.parse_args()
    apply_reference_materials(args.project, args.reference, art=args.art)
