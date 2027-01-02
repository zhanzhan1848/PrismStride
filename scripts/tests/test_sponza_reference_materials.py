import hashlib
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib


@unittest.skipUnless(importlib.util.find_spec("PIL"), "Play texture cook requires Pillow")
class ReferenceMaterials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import sponza_reference_materials
        cls.cook = sponza_reference_materials

    def test_floor_matches_card_surface_identity(self):
        # All 256 byte results of CardSurfaceIdentity.h::ScaleTextureRgb(..., 0.5f).
        lookup = bytes(self.cook._floor_byte(i) for i in range(256))
        self.assertEqual(hashlib.sha256(lookup).hexdigest(),
                         "f0a330a1ce9bab9525a361f9b6a1ca89134f34f748c31a5300152f111a193dc6")

    def test_native_floor_preserves_rgb_and_alpha(self):
        from PIL import Image
        source = Image.new("RGBA", (1, 1), (255, 140, 0, 53))
        self.assertEqual(self.cook._floor_albedo(source, art=False).getpixel((0, 0)), (255, 140, 0, 53))
        self.assertEqual(self.cook._floor_albedo(source, art=True).getpixel((0, 0)),
                         (self.cook._floor_byte(255), self.cook._floor_byte(140), 0, 53))

    def test_play_texture_format_and_cutout(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.texture"
            for rgb, clip, fmt, flags in [(True, True, 29, 0x142), (True, False, 29, 0x42),
                                          (False, False, 28, 0x02)]:
                sample = bytes((255, 128, 0, 17))
                image = Image.frombytes("RGBA", (4, 4), sample * 16)
                self.cook._texture(path, image, "source.png", srgb=rgb, clip=clip)
                data = path.read_bytes()
                self.assertEqual(data[:4], b"TEXR")
                info = 12 + struct.unpack_from("<I", data, 8)[0] + 28
                self.assertEqual(struct.unpack_from("<6I", data, info), (4, 4, 1, flags, 1, fmt))
                self.assertEqual(zlib.decompress(data[info + 28:])[16:], sample * 16)


if __name__ == "__main__":
    unittest.main()
