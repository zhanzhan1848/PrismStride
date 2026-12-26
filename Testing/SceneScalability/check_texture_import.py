"""Check macOS TEXR mip-zero ownership and explicit two-channel normal import."""
import argparse
from pathlib import Path
from struct import pack, unpack_from
import subprocess
import tempfile
import zlib


def dds(code, block, width=16, height=16):
    payload = block * (((width + 3) // 4) * ((height + 3) // 4))
    header = pack("<7I44x", 124, 0x81007, height, width, len(payload), 0, 1)
    pixel_format = pack("<II4s20x", 32, 4, code)
    return b"DDS " + header + pixel_format + pack("<I16x", 0x1000) + payload


def check_texels(path, expected, normal=False, dimension=1, shape=(16, 16, 1)):
    data = path.read_bytes()
    if data[:4] != b"TEXR":
        raise ValueError(f"{path.name} missing TEXR header")
    offset = 40 + unpack_from("<I", data, 8)[0]
    w, h, layers, flags, levels, fmt, size = unpack_from("<7I", data, offset)
    if (w, h, levels) != shape or (layers, fmt) != (1, 70):  # MTLPixelFormatRGBA8Unorm
        raise ValueError(f"{path.name} invalid RGBA8 layout {w}x{h}, levels={levels}, format={fmt}")
    if unpack_from("<I", data, offset - 24)[0] != dimension or bool(flags & 32) != (dimension == 2):
        raise ValueError(f"{path.name} wrong texture dimension")
    if bool(flags & 8) != normal:
        raise ValueError(f"{path.name} wrong normal-map flag")
    raw = zlib.decompress(data[offset + 28:offset + 28 + size])
    for level in range(levels):
        mw, mh, pitch, length = unpack_from("<4I", raw)
        if (mw, mh) != (w, h) or pitch < 4 * w or length != pitch * h:
            raise ValueError(f"{path.name} invalid layout at mip {level}")
        for y in range(h):
            pos = 16 + y * pitch
            if raw[pos:pos + w * 4] != bytes(expected) * w:
                raise ValueError(f"{path.name} expected {expected} at mip {level}, row {y}")
        raw = raw[16 + length:]
        w, h = max(1, w // 2), max(1, h // 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "green.dds"
        # BC3 selects alpha0 and RGB565 color0 at every texel.
        green = pack("<BB6xHHI", 255, 0, 0x07E0, 0, 0)
        for dimension in (1, 2):  # 2D and a one-slice volume
            for mips in (0, 1, 2):
                # 3x2 exercises padded rows followed by a tightly packed 1x1.
                shape = (3, 2, 2) if mips == 2 else (16, 16, 1)
                source.write_bytes(dds(b"DXT5", green, *shape[:2]))
                out = source.with_name(f"dim{dimension}-mips{mips}.texture")
                subprocess.run([args.engine.resolve(), "import-texture", "--in", source,
                                "--out", out, "--format", "rgba8", "--compress", "0",
                                "--dimension", str(dimension), "--alpha-threshold", "0",
                                "--mips", str(mips)], check=True, stdout=subprocess.DEVNULL)
                check_texels(out, (0, 255, 0, 255), dimension=dimension, shape=shape)
        source = Path(folder) / "channels.dds"
        source.write_bytes(dds(b"ATI2", pack("<B7xB7x", 204, 128)))
        # x=0.6, y close to zero. Only a normal map reconstructs z=0.8.
        for mode, z in (("bc5", 0), ("bc5-normal", 229)):
            out = source.with_name(mode + ".texture")
            subprocess.run([args.engine.resolve(), "import-texture", "--in", source,
                            "--out", out, "--format", mode, "--compress", "0"],
                           check=True, stdout=subprocess.DEVNULL)
            check_texels(out, (204, 128, z, 255), normal=mode == "bc5-normal")
    print("BC3 2D/volume, padded mips and BC5 data/normal passed")


if __name__ == "__main__":
    main()
