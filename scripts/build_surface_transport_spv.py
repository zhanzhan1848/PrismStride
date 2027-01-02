"""Build the Vulkan measured-surface lighting variants used by Player and RG."""
from pathlib import Path
import subprocess

SOURCE = Path(__file__).resolve().parents[1] / 'Engine/Graphics/Vulkan/shaders/Lumen'


def build_surface_transport(out, compiler='glslangValidator'):
    measured = 'DDGI_MEASURED_GEOMETRY=1'
    transport = 'PRIMAL_SURFACE_TRANSPORT=1'
    variants = (
        ('DDGITraceSDF', 'ddgi_trace_sdf', 'measured_geometry', [measured]),
        ('DDGITraceSDF', 'ddgi_trace_sdf', 'transport', [measured, transport]),
        ('DDGITraceFinalize', 'ddgi_trace_finalize', 'transport', [measured, transport]),
        ('DDGITraceFinalize', 'ddgi_trace_finalize', 'transport_pathdbg', [measured, transport, 'DDGI_PATH_DEBUG']),
        ('SurfaceCacheLightEval', 'surface_cache_light_eval', 'world_transport',
         [transport, 'PRIMAL_WORLD_SHADOW_ATLAS', 'PRIMAL_WORLD_SHADOW_MAP']),
        ('DDGIGIGather', 'ddgi_gi_gather', 'transport', [transport]),
        ('ScreenProbeDenoise', 'screen_probe_denoise', 'transport', [transport]),
        ('ScreenProbeGather', 'screen_probe_gather', 'transport', [transport]),
        ('ScreenProbeTemporal', 'screen_probe_temporal', 'transport', [transport]),
        ('ScreenProbeTraceFinalize', 'screen_probe_trace_finalize', 'transport', [transport]),
        ('ScreenProbeTraceHZB', 'screen_probe_trace_hzb', 'transport', [transport]),
        ('SSGITrace', 'ssgi_trace', 'transport', [transport]),
        ('SSGIFilter', 'ssgi_filter', 'transport', [transport]),
        ('SSGIFilter', 'ssgi_filter', 'edge', [transport, 'PRIMAL_SSGI_EDGE=1']),
        ('SSGIHalfResDenoise', 'ssgi_halfres_denoise', 'transport', [transport]),
        ('SSGITemporal', 'ssgi_temporal', 'transport', [transport]),
        ('SSGITemporal', 'ssgi_temporal', 'history', [transport, 'PRIMAL_SSGI_HISTORY=1']),
        ('TAA', 'taa_main', 'transport', [transport]),
    )
    subprocess.run([compiler, '--quiet', '-V', '--source-entrypoint', 'main', '-e', 'fusion_indirect',
                    '-Dfusion_indirect=main', '-D' + transport, SOURCE / 'FusionIndirect.frag',
                    '-o', out / 'FusionIndirect_transport.frag.spv'], check=True)
    for name, entry, suffix, defines in variants:
        subprocess.run([compiler, '--quiet', '-V', '--source-entrypoint', 'main', '-e', entry,
                        '-D' + entry + '=main', *('-D' + d for d in defines),
                        SOURCE / (name + '.comp'), '-o', out / f'{name}_{suffix}.comp.spv'], check=True)


if __name__ == '__main__':
    build_surface_transport(SOURCE)
