"""Compile the Nanite culling module for Vulkan, including Player variants."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def implicit_workgroup_layout(module):
    # Naga 30 emits ArrayStride on the Stage 6 shared array. Vulkan forbids
    # this without WorkgroupMemoryExplicitLayoutKHR (VUID 10684). Match by
    # Workgroup pointer target, never by stride or compiler-assigned ID.
    words = struct.unpack(f'<{len(module) // 4}I', module)
    if len(words) < 5 or words[0] != 0x07230203:
        raise ValueError('Invalid SPIR-V header')
    workgroup_types = set()
    strides = {}
    i = 5
    while i < len(words):
        size, op = divmod(words[i], 65536)
        if not size or i + size > len(words):
            raise ValueError('Invalid SPIR-V instruction')
        if op == 32 and words[i + 2] == 4:  # OpTypePointer Workgroup
            workgroup_types.add(words[i + 3])
        if op == 71 and words[i + 2] == 6:  # OpDecorate ArrayStride
            strides[words[i + 1]] = (i * 4, (i + size) * 4)
        i += size
    for start, end in sorted((strides[t] for t in workgroup_types & strides.keys()), reverse=True):
        module = module[:start] + module[end:]
    return module


def compile_culling(compiler, source, output):
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        module = Path(directory) / output.name
        subprocess.run([compiler, source, module], check=True)
        module.write_bytes(implicit_workgroup_layout(module.read_bytes()))
        module.replace(output)


if __name__ == '__main__':
    compile_culling(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
