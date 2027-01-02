"""Vulkan Player albedo mip variants must preserve coverage and material bindings."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.sponza_dynamic_gi import refinement_options

# The shader generator is also a stand-alone script with sibling imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import build_player_world_shaders as player
finally:
    sys.path.pop(0)


def fragments():
    base = player.player_fragment()
    shaded = player.shaded_fragment(base)
    for surface in (False, True):
        plain = player.surface_fragment(base) if surface else base
        raster = player.surface_fragment(shaded) if surface else shaded
        yield surface, "Full", plain
        yield surface, "Shaded", raster
        yield surface, "Opaque", player.opaque_fragment(raster, surface)


class RefinementOptions(unittest.TestCase):
    def test_both_refinements_enable_world_mips(self):
        for gi in ("spgi", "ssgi"):
            self.assertEqual(refinement_options(gi, "1")["PRIMAL_VK_WORLD_ALBEDO_MIPS"], "1")


class WorldAlbedoMips(unittest.TestCase):
    def test_gradients_and_protected_materials(self):
        for surface, variant, source in fragments():
            with self.subTest(surface=surface, variant=variant):
                result = player.world_albedo_mips(source, surface)
                self.assertEqual(result.count("textureSampleGrad("), 1)
                self.assertIn("textureSampleGrad(albedo_textures", result)
                self.assertIn("albedo_dx * mat.uv_scale, albedo_dy * mat.uv_scale", result)
                self.assertIn("(mat.flags & 6u) != 0u", result)
                if surface:
                    self.assertIn("record != 0u && (material_data[record] & 2u) != 0u", result)
                for derivative in ("dpdx(in.uv)", "dpdy(in.uv)"):
                    self.assertLess(result.index(derivative), result.index("let scaled_uv = fract("))
                    if "discard;" in source:
                        self.assertLess(result.index(derivative), result.index("discard;"))
                self.assertEqual(result.count("discard;"), source.count("discard;"))
                self.assertEqual(result[result.index("    let base_color ="):],
                                 source[source.index("    let base_color ="):])

    @unittest.skipUnless(all(shutil.which(t) for t in ("naga", "spirv-val", "spirv-dis")),
                         "requires Naga and Vulkan shader tools")
    def test_compiled_variants_keep_bindings_and_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def compile_shader(text):
                wgsl, spv = root / "draw.wgsl", root / "draw.spv"
                wgsl.write_text(text)
                subprocess.run(["naga", wgsl, spv], check=True)
                subprocess.run(["spirv-val", "--target-env", "vulkan1.1", spv], check=True)
                return subprocess.check_output(["spirv-dis", spv], text=True)

            for surface, variant, source in fragments():
                with self.subTest(surface=surface, variant=variant):
                    old = compile_shader(source)
                    new = compile_shader(player.world_albedo_mips(source, surface))
                    self.assertEqual(new.count(" Grad "), 1)
                    self.assertEqual(new.count("OpKill"), old.count("OpKill"))
                    for field in ("Binding", "Location", "DescriptorSet"):
                        self.assertEqual(sorted(re.findall(rf" {field} (\d+)", new)),
                                         sorted(re.findall(rf" {field} (\d+)", old)))
