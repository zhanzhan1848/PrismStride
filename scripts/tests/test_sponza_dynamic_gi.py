import json
import math
from pathlib import Path
import tempfile
import unittest

from scripts import sponza_dynamic_gi as preset


def entity(name, *kinds):
    return {"Name": name, "Components": [{"$type": k, "Data": {}} for k in kinds]}


def original():
    spawn = entity("Player Init Point", "metadata")
    preset.component(spawn, "metadata")["Tags"] = ["primal.player-init"]
    return {"Name": "Sponza", "Entities": [
        spawn, entity("Sun", "light", "transform"), entity("Portal to Test Room", "meshRenderer"),
        *(entity(name, "light") for name in preset.FILL_LIGHTS)]}


class SponzaPreset(unittest.TestCase):
    def test_sun_transform_and_spawn(self):
        scene = original()
        preset.reference_scene(scene)
        spawn, sun, portal = scene["Entities"]
        self.assertEqual(portal["Name"], "Portal to Test Room")
        self.assertEqual(preset.component(spawn, "metadata")["Tags"], ["primal.player-init", preset.TAG])
        transform = preset.component(sun, "transform")
        rx, ry = transform["RotationX"], transform["RotationY"]
        ray = math.sin(ry) * math.cos(rx), -math.sin(rx), math.cos(ry) * math.cos(rx)
        for value, target in zip(ray, (0.119779, -0.968210, 0.219594)):
            self.assertAlmostEqual(value, target, places=6)
        light = preset.component(sun, "light")
        self.assertEqual([light[k] for k in ("ColorR", "ColorG", "ColorB", "Intensity")], [1, .88, .72, 3])
        self.assertTrue(light["Photometric"] and light["CastShadow"])

    def test_reject_custom_lights(self):
        scene = original()
        scene["Entities"].append(entity("Another light", "light"))
        with self.assertRaises(ValueError):
            preset.reference_scene(scene)
        self.assertEqual(len(scene["Entities"]), 9)

    def test_gi_comparison_has_one_variable(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            (project / "Sponza.primal").write_text('{"DefaultScene":"main"}')
            (project / "Scenes").mkdir()
            scene = original()
            preset.main_scene(project).write_text(json.dumps(scene))
            with self.assertRaises(ValueError):
                preset.play_environment(project, "ssgi")
            preset.reference_scene(scene)
            preset.main_scene(project).write_text(json.dumps(scene))
            a = preset.play_environment(project, "ssgi")
            b = preset.play_environment(project, "bounce")
            self.assertEqual(a.pop("PRIMAL_WORLD_BOUNCE_SAMPLES"), "0")
            self.assertEqual(b.pop("PRIMAL_WORLD_BOUNCE_SAMPLES"), "256")
            self.assertEqual(a, b)
            self.assertEqual(a["PRIMAL_SPONZA_FOLLOW"], "0")
            self.assertEqual(a["PRIMAL_TONE_EV"], "3")
            self.assertEqual(a["PRIMAL_VK_WORLD_BOUNCE_REFERENCE"], "0")
