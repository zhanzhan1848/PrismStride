"""Check PDG1 wire layout, stable MSHL reconstruction and invalid input handling."""
import csv
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def create(count, stride, triangles=1):
    nv = count * 3 * triangles
    # The vertex stream and conventional index buffer are in increasing order.
    # MSHL reverses triangle order and each triangle uses a local permutation.
    xyz = b''.join(struct.pack('<3f', i // 3 * 2 + int(i % 3 == 1), i % 3 == 2, 0)
                   for i in range(nv))
    attrs = struct.pack('<I2H', 0x02000000, 32768, 32768) + bytes(stride - 8)
    ib = struct.pack(f'<{nv}H', *range(nv))
    local_count = 3 * triangles
    mshl = b''.join(struct.pack('<4I44x', i, i, local_count, triangles)
                    for i in range(0, nv, local_count))
    vertices = struct.pack(f'<{nv}I', *reversed(range(nv)))
    local = bytes(k + j for k in range(0, local_count, 3) for j in (2, 1, 0)) * count
    header = struct.pack('<4I', 1, 0, 1, 36 + len(xyz) + stride * nv + len(ib) + 16 +
                         len(mshl) + len(vertices) + len(local))
    part = struct.pack('<9I', 0, 0, 3, stride, 3, nv, 2, nv, 0)
    mesh = (header + part + xyz + attrs * nv + ib + b'MSHL' + struct.pack('<I', count) +
            mshl + struct.pack('<I', nv) + vertices + struct.pack('<I', nv) + local)
    key = 14695981039346656037
    for value in xyz + struct.pack('<I', stride) + attrs * nv + vertices + local:
        key = (key ^ value) * 1099511628211 % 2**64
    return mesh, key


def run(root):
    for count, stride, size in ((1, 20, 1), (2, 24, 1), (3, 24, 21), (5, 24, 21), (320, 24, 1)):
        mesh, key = create(count, stride, size)
        path = root / f'source{count}.mesh'
        path.write_bytes(mesh)
        output = root / f'out{count}'
        subprocess.run([sys.argv[1], output, path], check=True)
        with (output / 'manifest.csv').open() as manifest:
            row, = csv.DictReader(manifest)
        assert row['sidecar'] == f'{key:016x}.pdag'
        file = output / row['sidecar']
        data = file.read_bytes()
        subprocess.run([sys.argv[2], output, path], check=True)
        header = struct.unpack_from('<10IQ', data)
        magic, version, nv, n, nodes, groups, clusters, v, t, levels, digest = header
        assert (magic, version, nv, n, digest) == (0x31474450, 1, 3 * count * size, count, key)
        assert min(nodes, groups, levels) >= 1
        table = 48 + nodes * 192 + groups * 32
        indices = table + 80 * clusters
        triangles = indices + 4 * v
        assert len(data) == triangles + t
        leaves = {}
        for i in range(clusters):
            vo, to, _, nt, _, ref, rank, flags = struct.unpack_from('<8I', data, table + 80 * i)
            if ref != 0xffffffff:
                assert rank == 0xffffffff and not flags & 1
                continue
            assert flags & 1 and rank not in leaves
            leaves[rank] = [struct.unpack_from('<I', data, indices + 4 * (vo + local))[0]
                            for local in data[triangles + to:triangles + to + 3 * nt]]
        assert sorted(leaves) == list(range(0, count, 3))
        sequence = [v for k in sorted(leaves) for v in leaves[k]]
        assert sequence == [3 * i + j for i in reversed(range(count * size)) for j in range(3)]

    # A UV-only or normal-only edit invalidates the old parent hierarchy
    # even if positions, conventional indices and MSHL data are identical.
    for label, offset in (('normal', 4), ('uv', stride - 8)):
        changed = bytearray(mesh)
        struct.pack_into('<I', changed, 52 + 12 * nv + offset, 0x3f000000)
        modified = root / f'{label}.mesh'
        modified.write_bytes(changed)
        subprocess.run([sys.argv[2], output, '--expect=101', path, modified, path], check=True)
        recooked = root / label
        subprocess.run([sys.argv[1], recooked, modified], check=True)
        subprocess.run([sys.argv[2], recooked, '--expect=010', path, modified, path], check=True)

    # Corrupt the large fixture one field at a time. The production loader
    # must reject every file without publishing partial geometry.
    assert nodes > 1 and levels > 1
    group_table = 48 + nodes * 192
    parent = next(table + 80 * i for i in range(clusters)
                  if struct.unpack_from('<I', data, table + 80 * i + 20)[0] != 0xffffffff)
    for offset, value in (
            (0, 0), (4, 2), (16, 0xffffffff), (24, count + 1), (36, 33), (40, 0),
            (48 + 44, 0), (48 + 44, 0x80000000), (48 + 44, 0xffffffff),
            (group_table + 16, 0x7fc00000), (group_table + 24, 1),
            (table + 8, 193), (table + 12, 65), (table + 24, 1),
            (parent + 20, groups), (indices, nv), (triangles, 0xffffffff)):
        bad = bytearray(data)
        struct.pack_into('<I', bad, offset, value)
        file.write_bytes(bad)
        assert subprocess.run([sys.argv[2], output, path]).returncode == 1, (offset, value)
    for bad in (data + bytes(1), data[:-1]):
        file.write_bytes(bad)
        assert subprocess.run([sys.argv[2], output, path]).returncode == 1

    # In a single scan of the same directory, a missing sidecar and a
    # truncated sidecar must each affect only their own geometry. Exercise
    # both failure orders so each follows a previously published success.
    for n in (1, 2):
        valid, = (root / f'out{n}').glob('*.pdag')
        (output / valid.name).write_bytes(valid.read_bytes())
    for order in ((1, 3, 320, 2), (2, 320, 3, 1)):
        subprocess.run([sys.argv[2], output, '--expect=1001',
                        *(root / f'source{n}.mesh' for n in order)], check=True)

    for index, invalid in enumerate((mesh[:-1], mesh[:-1] + b'\xff', mesh[:8] + b'\x02' + mesh[9:])):
        path.write_bytes(invalid)
        output = root / f'bad{index}'
        result = subprocess.run([sys.argv[1], output, path])
        assert result.returncode == 1 and not list(output.glob('*.pdag'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Sidecar verification requires assertions')
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
