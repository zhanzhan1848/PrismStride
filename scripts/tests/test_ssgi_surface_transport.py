"""Check the optional SSGI kernels against the Player's actual shader package."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from scripts.sponza_dynamic_gi import refinement_options

from scripts.build_surface_transport_spv import build_surface_transport


class RefinementOptions(unittest.TestCase):
    def test_history_and_edge_are_ssgi_only(self):
        for key in ("PRIMAL_SSGI_HISTORY_DEPTH", "PRIMAL_SSGI_EDGE_TRACE"):
            self.assertEqual(refinement_options("ssgi", "1")[key], "1")
            self.assertNotIn(key, refinement_options("spgi", "1"))


@unittest.skipUnless(all(shutil.which(t) for t in ("glslangValidator", "spirv-val", "spirv-dis")),
                     "requires Vulkan shader tools")
class SSGISurfaceTransport(unittest.TestCase):
    def test_edge_and_history_interfaces(self):
        trace = ("gbuffer_normal", "gbuffer_depth", "hzb_texture", "prev_frame_color",
                 "ssgi_output", "gd", "traceParams")
        spatial = ("ssgi_input", "gbuffer_depth", "ssgi_output", "params")
        temporal = ("ssgi_spatial", "ssgi_history", "velocity_buffer", "gbuffer_depth",
                    "ssgi_output", "params")
        kernels = {
            "SSGITrace_transport": ("trace", trace),
            "SSGIFilter_transport": ("filter", spatial),
            "SSGIFilter_edge": ("filter", spatial + ("gbuffer_normal", "gd", "traceParams",
                                                       "hzb_texture", "prev_frame_color")),
            "SSGITemporal_transport": ("temporal", temporal),
            "SSGITemporal_history": ("temporal", temporal + ("previous_depth", "raster")),
        }
        with tempfile.TemporaryDirectory() as folder:
            build_surface_transport(Path(folder))
            for name, (entry, expected) in kernels.items():
                with self.subTest(kernel=name):
                    path = Path(folder) / f"{name}.comp.spv"
                    subprocess.run(["spirv-val", "--target-env", "vulkan1.1", path], check=True)
                    text = subprocess.check_output(["spirv-dis", path], text=True)
                    self.assertIn(f' "ssgi_{entry}"', text)
                    self.assertIn(" LocalSize 16 8 1" if entry == "filter" else " LocalSize 8 8 1", text)
                    sets = dict(re.findall(r"OpDecorate %(\w+) DescriptorSet (\d+)", text))
                    slots = re.findall(r"OpDecorate %(\w+) Binding (\d+)", text)
                    self.assertEqual(sorted((int(sets[var]), int(slot), var) for var, slot in slots),
                                     [(0, i, var) for i, var in enumerate(expected)])
                    # The same global buffer is bound to trace, edge and history.
                    # History only consumes previous VP and current inverse VP.
                    if "gd" in expected or "raster" in expected:
                        block = "GlobalShaderData" if "gd" in expected else "RasterTransforms"
                        for index in range(6):
                            self.assertIn(f"OpMemberDecorate %{block} {index} Offset {64*index}", text)
                            self.assertIn(f"OpMemberDecorate %{block} {index} MatrixStride 16", text)
