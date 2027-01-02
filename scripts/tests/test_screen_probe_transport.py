"""Exercise both Vulkan SPGI shader sets using the Player's actual build script."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from scripts.sponza_dynamic_gi import refinement_options

from scripts.build_surface_transport_spv import SOURCE, build_surface_transport


TOOLS = ("glslangValidator", "spirv-val", "spirv-dis")


class RefinementOptions(unittest.TestCase):
    def test_owner_lookup_is_spgi_only(self):
        self.assertEqual(refinement_options("spgi", "1")["PRIMAL_SPGI_ZERO_HIT_GEOMETRY"], "2")
        self.assertNotIn("PRIMAL_SPGI_ZERO_HIT_GEOMETRY", refinement_options("ssgi", "1"))


@unittest.skipUnless(all(shutil.which(tool) for tool in TOOLS), "requires Vulkan shader tools")
class ScreenProbeTransport(unittest.TestCase):
    def interface(self, path, entry, group):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.1", path], check=True)
        text = subprocess.check_output(["spirv-dis", "--raw-id", path], text=True)
        self.assertIn(f' "{entry}"', text)
        self.assertIn(f" LocalSize {group}", text)
        sets = dict(re.findall(r"OpDecorate (%\d+) DescriptorSet (\d+)", text))
        bindings = re.findall(r"OpDecorate (%\d+) Binding (\d+)", text)
        self.assertTrue(bindings)
        return sorted((sets[var], slot) for var, slot in bindings)

    def test_measured_passes_reuse_existing_descriptor_slots(self):
        kernels = (
            ("Gather", "gather", "8 8 1"),
            ("Denoise", "denoise", "8 8 1"),
            ("Temporal", "temporal", "64 1 1"),
            ("TraceHZB", "trace_hzb", "64 1 1"),
            ("TraceFinalize", "trace_finalize", "64 1 1"),
        )
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            build_surface_transport(out)
            # The jitter delta uses the old two padding words. The CPU upload
            # and all backend matrix offsets remain the same.
            taa = out / "TAA_transport.comp.spv"
            self.interface(taa, "taa_main", "8 8 1")
            layout = subprocess.check_output(["spirv-dis", taa], text=True)
            self.assertIn('OpMemberName %TAAGlobals 3 "historyJitterUV"', layout)
            for index, offset in enumerate((0, 16, 20, 24, 32, 96)):
                self.assertIn(f"OpMemberDecorate %TAAGlobals {index} Offset {offset}", layout)
            for suffix, method, group in kernels:
                name, entry = "ScreenProbe" + suffix, "screen_probe_" + method
                with self.subTest(kernel=name):
                    original = out / f"{name}.comp.spv"
                    variant = out / f"{name}_transport.comp.spv"
                    subprocess.run([
                        "glslangValidator", "--quiet", "-V", "--source-entrypoint", "main",
                        "-e", entry, f"-D{entry}=main", SOURCE / f"{name}.comp", "-o", original,
                    ], check=True)
                    self.assertNotEqual(original.read_bytes(), variant.read_bytes())
                    self.assertEqual(self.interface(original, entry, group),
                                     self.interface(variant, entry, group))
