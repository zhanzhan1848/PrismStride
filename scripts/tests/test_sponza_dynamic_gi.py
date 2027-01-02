import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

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
        self.assertEqual(preset.component(spawn, "metadata")["Tags"], ["primal.player-init", preset.TAG, preset.MODE7_TAG])
        transform = preset.component(sun, "transform")
        rx, ry = transform["RotationX"], transform["RotationY"]
        ray = math.sin(ry) * math.cos(rx), -math.sin(rx), math.cos(ry) * math.cos(rx)
        for value, target in zip(ray, (.5, -.7, .3)):
            self.assertAlmostEqual(value, target / math.sqrt(.83), places=6)
        light = preset.component(sun, "light")
        self.assertEqual([light[k] for k in ("ColorR", "ColorG", "ColorB", "Intensity")], [1, .95, .9, 3])
        self.assertFalse(light["Photometric"])
        self.assertTrue(light["CastShadow"])

    def test_reprepare_legacy_reference(self):
        scene = original()
        preset.reference_scene(scene, art=True)
        spawn, sun, portal = scene["Entities"]
        tags = preset.component(spawn, "metadata")["Tags"]
        self.assertEqual(tags, ["primal.player-init", preset.TAG])
        light = preset.component(sun, "light")
        self.assertEqual([light[k] for k in ("ColorR", "ColorG", "ColorB", "Intensity")], [1, .88, .72, 3])
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            (project / "Sponza.primal").write_text('{"DefaultScene":"main"}')
            (project / "Scenes").mkdir()
            preset.main_scene(project).write_text(json.dumps(scene))
            legacy = preset.play_environment(project, "ssgi")
            self.assertEqual(legacy["PRIMAL_TONE_EV"], "-0.15")
            self.assertEqual(legacy["DDGI_LOWER_ENV_SCALE"], "0.1")
        preset.reference_scene(scene)
        preset.reference_scene(scene)
        self.assertEqual(tags, ["primal.player-init", preset.TAG, preset.MODE7_TAG])
        self.assertEqual(light["ColorG"], .95)
        preset.reference_scene(scene, art=True)
        self.assertEqual(tags, ["primal.player-init", preset.TAG])
        self.assertEqual(scene["Entities"], [spawn, sun, portal])
        scene["Entities"].append(entity("Custom fill", "light"))
        with self.assertRaises(ValueError):
            preset.reference_scene(scene)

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
            self.assertEqual(a["PRIMAL_SPGI_ENABLE"], "0")
            self.assertEqual(preset.play_environment(project, "spgi"), dict(a, PRIMAL_SPGI_ENABLE="1"))
            b = preset.play_environment(project, "bounce")
            legacy = preset.play_environment(project, "ssgi", surface_transport=False)
            self.assertEqual(legacy["DDGI_RAY_SAMPLE"], "8")
            self.assertNotIn("DDGI_MEASURED_GEOMETRY", legacy)
            self.assertEqual(legacy["PRIMAL_DDGI_SURFACE_TRANSPORT"], "0")
            self.assertEqual(b.pop("PRIMAL_DDGI_SURFACE_TRANSPORT"), "0")
            self.assertEqual(b.pop("DDGI_RAY_SAMPLE"), "8")
            self.assertNotIn("DDGI_MEASURED_GEOMETRY", b)
            self.assertEqual(a.pop("DDGI_RAY_SAMPLE"), "7")
            self.assertEqual(a.pop("DDGI_MEASURED_GEOMETRY"), "1")
            self.assertEqual(a.pop("PRIMAL_DDGI_GATHER_BASE_DIV"), "1")
            self.assertEqual(a.pop("PRIMAL_DDGI_TEMPORAL_ALPHA"), "0.025")
            self.assertEqual(a.pop("PRIMAL_DDGI_DEPTH_UPSAMPLE"), "1")
            self.assertEqual(a["PRIMAL_SC_PARALLEL_POSE_PACK"], "1")
            self.assertEqual(a["PRIMAL_VK_RETAIN_RECORDING"], "1")
            self.assertEqual(a.pop("PRIMAL_DDGI_SURFACE_TRANSPORT"), "1")
            self.assertEqual(a.pop("PRIMAL_WORLD_BOUNCE_SAMPLES"), "0")
            self.assertEqual(b.pop("PRIMAL_WORLD_BOUNCE_SAMPLES"), "256")
            self.assertEqual(a, b)
            self.assertEqual(a["PRIMAL_PLAY_CAMERA_FOLLOW"], "0")
            self.assertEqual(a["PRIMAL_PLAY_CAMERA_TAG"], preset.TAG)
            self.assertEqual(a["PRIMAL_PLAY_CAMERA_POSE"], "-12.5,1.7,-0.7,14,-102,0")
            self.assertEqual(a["PRIMAL_TONE_EV"], "0")
            self.assertEqual(a["PRIMAL_TONE_ADAPT"], "1")
            self.assertEqual(a["PRIMAL_NANITE_STATIC_HZB"], "auto")
            self.assertEqual(a["PRIMAL_SC_REUSE_PROBE_VISIBILITY"], "1")
            self.assertEqual(a["PRIMAL_SC_EXACT_CARD_CHANGES"], "1")
            self.assertEqual(a["DDGI_LOWER_ENV_SCALE"], "1")
            self.assertEqual(a["PRIMAL_GI_SKY_INTENSITY"], "2")
            self.assertEqual(a["PRIMAL_VK_WORLD_SKY_SAMPLES"], "0")
            self.assertEqual(a["PRIMAL_SC_REMAP_PROJECTIONS"], "1")
            self.assertTrue(a["PRIMAL_HDR_NO_VERTICAL_FLIP_PATH"].endswith("/DynamicGI/sunset.hdr"))
            for feature in ("MIXED_STATIC", "ORDERED_63", "SKINNED_63", "EARLY_MIXED", "BATCH_OPAQUE"):
                self.assertEqual(a["PRIMAL_NANITE_" + feature], "1")
            self.assertEqual(preset.play_environment(project, "ssgi", follow=True),
                             dict(preset.play_environment(project, "ssgi"), PRIMAL_PLAY_CAMERA_FOLLOW="1"))
            self.assertEqual(a["PRIMAL_VK_WORLD_BOUNCE_REFERENCE"], "0")

            sun, = [e for e in scene["Entities"] if e["Name"] == "Sun"]
            preset.component(sun, "light")["Photometric"] = True
            preset.main_scene(project).write_text(json.dumps(scene))
            with self.assertRaisesRegex(ValueError, "Obsolete solar units"):
                preset.play_environment(project, "ssgi")

    def test_run_keeps_geometry_opt_out_but_isolates_sky(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            (project / "Sponza.primal").write_text('{"DefaultScene":"main"}')
            (project / "Scenes").mkdir()
            scene = original()
            preset.reference_scene(scene)
            preset.main_scene(project).write_text(json.dumps(scene))
            inherited = dict(PRIMAL_GI_SKY_INTENSITY="0", DDGI_LEGACY_CONSUMERS="1", PRIMAL_VK_WORLD_SKY_SAMPLES="32",
                             PRIMAL_SC_EXACT_CARD_CHANGES="0", PRIMAL_SC_REUSE_PROBE_VISIBILITY="0",
                             PRIMAL_SC_REMAP_PROJECTIONS="0", PRIMAL_NANITE_EARLY_MIXED="0",
                             PRIMAL_NANITE_BATCH_OPAQUE="0", PRIMAL_SPGI_ENABLE="1", SSGI_FORCE="1",
                             GI_ISOLATE="ddgi", PRIMAL_SPGI_SKIP="gather", PRIMAL_TONE_KEY="2",
                             SPGI_OFF="1", SSGI_OFF="1", SPGI_SILENCE="1", DDGI_SILENCE="1",
                             PRIMAL_SPGI_SPACING="24", SCREEN_PROBE_RAYS="32",
                             SPGI_DDGI_VISIBILITY="0", SPONZA_REFERENCE="1",
                             PRIMAL_SC_TILE_SKY_OVERRIDE="1,1,1", PRIMAL_NANITE_STATIC_HZB="0",
                             DDGI_RAY_SAMPLE="7", DDGI_MEASURED_GEOMETRY="1", DDGI_PATH_DEBUG="1",
                             PRIMAL_DDGI_GEOMETRY_VISIBILITY="1", PRIMAL_DDGI_GEOMETRY_QUERY_KERNEL="1")
            with mock.patch.dict(os.environ, inherited, clear=True), \
                    mock.patch("sys.argv", ["preset", "run", str(project), "--", "play"]), \
                    mock.patch.object(preset.subprocess, "run") as launch:
                preset.main()
            env = launch.call_args.kwargs["env"]
            self.assertEqual(env["PRIMAL_GI_SKY_INTENSITY"], "2")
            self.assertEqual(env["PRIMAL_VK_WORLD_SKY_SAMPLES"], "0")
            self.assertEqual(env["DDGI_RAY_SAMPLE"], "7")
            self.assertEqual(env["DDGI_MEASURED_GEOMETRY"], "1")
            self.assertEqual(env["PRIMAL_DDGI_SURFACE_TRANSPORT"], "1")
            self.assertEqual(env["PRIMAL_SPGI_ENABLE"], "0")
            self.assertEqual(env["PRIMAL_SPGI_SPACING"], "24")
            self.assertEqual(env["SCREEN_PROBE_RAYS"], "32")
            for key in ("SPGI_OFF", "SSGI_OFF", "SPGI_SILENCE", "DDGI_SILENCE",
                        "PRIMAL_SC_TILE_SKY_OVERRIDE", "DDGI_LEGACY_CONSUMERS", "SSGI_FORCE", "GI_ISOLATE",
                        "SPONZA_REFERENCE", "PRIMAL_SPGI_SKIP", "PRIMAL_TONE_KEY", "SPGI_DDGI_VISIBILITY",
                        "DDGI_PATH_DEBUG", "PRIMAL_DDGI_GEOMETRY_VISIBILITY", "PRIMAL_DDGI_GEOMETRY_QUERY_KERNEL"):
                self.assertNotIn(key, env)
            self.assertEqual(env["PRIMAL_NANITE_STATIC_HZB"], "0")
            self.assertEqual(env["PRIMAL_SC_EXACT_CARD_CHANGES"], "0")
            self.assertEqual(env["PRIMAL_SC_REMAP_PROJECTIONS"], "0")
            self.assertEqual(env["PRIMAL_NANITE_EARLY_MIXED"], "0")
            self.assertEqual(env["PRIMAL_NANITE_BATCH_OPAQUE"], "0")
            self.assertEqual(env["PRIMAL_SC_REUSE_PROBE_VISIBILITY"], "0")
            self.assertEqual(env["PRIMAL_NANITE_MIXED_STATIC"], "1")
            self.assertEqual(env["PRIMAL_NANITE_ORDERED_63"], "1")

            with mock.patch.dict(os.environ, dict(inherited, PRIMAL_DDGI_SURFACE_TRANSPORT="0"), clear=True), \
                    mock.patch("sys.argv", ["preset", "run", str(project), "--", "play"]), \
                    mock.patch.object(preset.subprocess, "run") as launch:
                preset.main()
            rollback = launch.call_args.kwargs["env"]
            self.assertEqual(rollback["PRIMAL_DDGI_SURFACE_TRANSPORT"], "0")
            self.assertEqual(rollback["DDGI_RAY_SAMPLE"], "8")
            self.assertNotIn("DDGI_MEASURED_GEOMETRY", rollback)
            self.assertNotIn("PRIMAL_DDGI_GEOMETRY_VISIBILITY", rollback)
            self.assertEqual(rollback["PRIMAL_NANITE_STATIC_HZB"], "0")

            with mock.patch.dict(os.environ, dict(inherited, PRIMAL_DDGI_SURFACE_TRANSPORT="0"), clear=True), \
                    mock.patch("sys.argv", ["preset", "run", "--gi", "spgi", str(project), "--", "play"]), \
                    mock.patch.object(preset.subprocess, "run") as launch:
                preset.main()
            self.assertEqual(launch.call_args.kwargs["env"], dict(env, PRIMAL_SPGI_ENABLE="1"))

            for name in ("ssgi", "ssgi-edge", "spgi-near"):
                inherited.update(PRIMAL_SPONZA_DYNAMIC_GI="1", PRIMAL_VK_WORLD_ALBEDO_MIPS="1", PRIMAL_TAA_RESOLVE_JITTER="1",
                                 PRIMAL_SSGI_HISTORY_DEPTH="1", PRIMAL_SSGI_EDGE_TRACE="1",
                                 PRIMAL_SPGI_ZERO_HIT_GEOMETRY="2", PRIMAL_DDGI_FIT_SPACING="2", PRIMAL_DDGI_SYNC_DEPTH_HISTORY="1",
                                 PRIMAL_DDGI_SCENE_FIT="1", PRIMAL_DDGI_PLACEMENT_SDF="stale")
                with mock.patch.dict(os.environ, inherited, clear=True), \
                        mock.patch.object(preset, "placement_field", return_value=Path("verified.cache")), \
                        mock.patch("sys.argv", ["preset", "run", "--gi", name, str(project), "--", "play"]), \
                        mock.patch.object(preset.subprocess, "run") as launch:
                    preset.main()
                actual = launch.call_args.kwargs["env"]
                self.assertFalse(any(key.startswith("PRIMAL_SPONZA_") for key in actual))
                for key in ("PRIMAL_VK_WORLD_ALBEDO_MIPS", "PRIMAL_TAA_RESOLVE_JITTER", "PRIMAL_DDGI_SYNC_DEPTH_HISTORY"):
                    self.assertEqual(actual.get(key), None if name == "ssgi" else "1")
                for key in ("PRIMAL_SSGI_HISTORY_DEPTH", "PRIMAL_SSGI_EDGE_TRACE"):
                    self.assertEqual(actual.get(key), "1" if name == "ssgi-edge" else None)
                self.assertEqual(actual.get("PRIMAL_SPGI_ZERO_HIT_GEOMETRY"), "2" if name == "spgi-near" else None)

                self.assertNotIn("PRIMAL_DDGI_FIT_SPACING", actual)
                self.assertEqual(actual.get("PRIMAL_DDGI_SCENE_FIT"), None if name == "ssgi" else "1")
                self.assertEqual(actual.get("PRIMAL_DDGI_PLACEMENT_SDF"),
                                 None if name == "ssgi" else "verified.cache")

            with mock.patch("sys.argv", ["preset", "run", "--gi", "ssgi-edge", "--assets",
                                        str(project), str(project), "--", "play"]), mock.patch.object(
                                            preset.subprocess, "run") as launch:
                preset.main()
            self.assertEqual(launch.call_args.kwargs["env"]["PRIMAL_DDGI_PLACEMENT_SDF"], "1")

    def test_mismatched_placement_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "Missing mode 7"):
                preset.placement_field(root)
            (root / "Sponza_global_sdf.v3.cache").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "Unexpected mode 7"):
                preset.placement_field(root)
