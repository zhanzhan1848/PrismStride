"""Export a local Sponza gallery world from the cooked Play project."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

CAMERA = {
    "EntityGuid": "8d8804a2-2d5b-45bf-8962-a0e553a58767",
    "Name": "Gallery Test Camera",
    "IsEnabled": True,
    "Components": [
        {"$type": "transform", "Data": {"PositionX": 8, "PositionY": 1.7,
                                        "RotationY": -1.5707964, "RotationX": -.12}},
        {"$type": "camera", "Data": {"NearPlane": .1, "IsMain": True}},
    ],
}


def gallery_scene(project):
    manifest = json.loads(project.read_text(encoding="utf-8"))
    scene_id = manifest["DefaultScene"]
    if scene_id not in manifest["Scenes"]:
        raise ValueError("Default scene is absent from the project manifest")
    scene = json.loads((project.parent / "Scenes" / (scene_id + ".scene")).read_text(encoding="utf-8"))
    if scene["Name"] != "Sponza" or any(
            e["EntityGuid"] == CAMERA["EntityGuid"] or
            any(c["$type"] == "camera" for c in e["Components"]) for e in scene["Entities"]):
        raise ValueError("Expected the original Sponza scene without a camera")
    scene["Entities"].append(CAMERA)
    return scene_id, scene


def stage_file(source, destination):
    # Export reads cooked assets. Link them on the same volume and copy editable
    # metadata so the isolated project cannot modify source documents.
    if Path(source).suffix.lower() in {".mesh", ".texture", ".skel", ".anims"}:
        os.link(source, destination)
    else:
        shutil.copyfile(source, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Cooked Sponza .primal")
    parser.add_argument("--primal-build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New local world directory")
    args = parser.parse_args()
    project = args.project.resolve()
    builder = args.primal_build.resolve()
    output = args.output.resolve()
    if output.exists() or project.parent == output or project.parent in output.parents:
        parser.error("output must be a new directory outside the source project")
    scene_id, scene = gallery_scene(project)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Staging on the output volume allows an atomic publish after export.
    with tempfile.TemporaryDirectory(prefix="gallery-", dir=output.parent) as temp:
        stage = Path(temp) / "project"
        stage.mkdir()
        shutil.copyfile(project, stage / project.name)
        shutil.copytree(project.parent / "Scenes", stage / "Scenes")
        shutil.copytree(project.parent / "Content", stage / "Content", copy_function=stage_file)
        (stage / "Scenes" / (scene_id + ".scene")).write_text(
            json.dumps(scene, indent=2) + "\n", encoding="utf-8")
        env = dict(os.environ, PRIMAL_DEFAULT_PLAY_CONTENT=str(stage / "Content/DefaultPlay"))
        world = Path(temp) / "world"
        subprocess.run([str(builder), str(stage / project.name), "--export-world", str(world)],
                       env=env, check=True)
        if not (world / "project.primalworld").is_file():
            raise RuntimeError("PrimalBuild did not produce a world manifest")
        world.rename(output)


if __name__ == "__main__":
    main()
