"""Freeze the arch albedo subset of TestSponzaVT's GPU feedback for native P6 replay."""
import argparse
import csv
from pathlib import Path


def freeze(source):
    poses = []
    arch = None
    with source.open(newline="") as stream:
        for row in csv.reader(stream):
            if row[0] == "vt" and row[2:] == ["8", str(0xff5d6a73)]:
                arch = int(row[1])
            if row[0] != "frame":
                continue
            if arch is None or int(row[1]) != len(poses):
                raise ValueError("Missing Arch VT registration or discontinuous feedback")
            mask = 0
            for k in map(int, row[8:]):
                if k >> 28 != arch:
                    continue
                mip = k >> 24 & 15
                x, y = k & 4095, k >> 12 & 4095
                side = 8 >> mip
                if max(x, y) >= side:
                    raise ValueError("Feedback outside Arch mip pyramid")
                mask |= 1 << ((0, 64, 80, 84)[mip] + y * side + x)
            poses.append(f"{row[2]} {mask & 0xffffffff:08x} {mask >> 32 & 0xffffffff:08x} {mask >> 64:08x}")
    if len(poses) != 240:
        raise ValueError("Expected eight complete Sponza views")
    return "\n".join(poses) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(freeze(args.capture), encoding="ascii")
