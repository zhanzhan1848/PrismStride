"""Check material, alpha cutout, light and membership changes in one World GI scene."""
import argparse
import ctypes as c
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

from check_receivers import Frame
from moving_geometry import load_engine, vec

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'Testing/SceneScalability'))
from check_draw_capture import require
from check_material_normals import quad
from check_player_window import clear_capture_env, fixture_env, rgba


SIZE = (256, 192)
NONE = 0xffffffff
COLORS = {'red': (224, 0, 0), 'blue': (0, 0, 224), 'green': (0, 224, 0), 'hole': (224, 0, 0)}
# Restore the sun one 16-frame jitter cycle after switching off the point light.
STEPS = (('red', 'blue', 'red-again', 'alpha-127-hole', 'alpha-128-solid', 'point-off', 'sun-dim')
         + ('hold',) * 14 + ('sun-restore', 'insert-box', 'remove-box', 'reinsert-panel'))


def render(args):
    engine = load_engine(args.engine)
    u32, u64 = c.c_uint32, c.c_uint64
    signatures = {
        'PlayerImportCookedMesh': (u64, c.c_char_p, u32),
        'SetEntityLightIntensity': (u32, u32, c.c_float),
        'PipelineBeginWorldMaterials': (u32, u32, u32, u32),
        'PipelineImportEditorRgba8': (u64, c.c_void_p, u32, u32, u32, u32, u32, u32),
        'PipelineReleaseCookedTexture': (u32, u64),
        'PipelineAssignMeshTextureBatch': (u32, c.POINTER(u32), c.POINTER(u64), u32),
        'GetMaterialAlbedoTexture': (u64, u32),
    }
    for name, (result, *params) in signatures.items():
        fn = getattr(engine, name)
        fn.restype, fn.argtypes = result, params

    platform = {'metal': 3, 'vulkan': 2}[args.backend]
    require(engine.InitializeEngine(platform, 1) and engine.GetEngineRHIPlatform() == platform,
            f'Could not initialize {args.backend}')
    require(engine.InitializeAssetSystem(), 'Asset system initialization failed')
    engine.SetPipelineViewportSize(*SIZE)
    require(engine.CreateVulkanWorldGIPipeline(engine.GetEngineDeviceHandle()), 'World GI setup failed')
    engine.PipelineSetEditorMode(0)
    engine.PipelineApplyModePreset(3)
    engine.PipelineClearEnvironmentMap()
    require(engine.PipelineBeginWorldMaterials(len(COLORS), 0, 0), 'Material setup failed')

    eye = engine.CreateEntity(0, 0, -5)
    engine.SetEntityTransform(eye, None, vec(0, math.pi, 0), None)
    aspect = SIZE[0] / SIZE[1]
    require(engine.AddEntityCamera(eye, 0, math.radians(52), aspect, .1, 80, vec(0, 1, 0)), 'Camera setup failed')
    camera = engine.CreateCamera(eye, 52 / 180, aspect, .1, 80)
    target = engine.CreateRenderTarget(*SIZE, 1)
    require(camera != NONE and target, 'Invalid camera or render target')
    sun = engine.CreateEntity(0, 0, -4)
    point = engine.CreateEntity(0, 0, -2.5)
    require(engine.AddEntityLightV2(sun, 0, 8, vec(1, 1, 1), 10, 0, 0, 1, 1, 1), 'Sun setup failed')
    require(engine.AddEntityLightV2(point, 1, 850, vec(1, 1, 1), 12, 0, 0, 1, 0, 1), 'Point light setup failed')

    # Strip the authored SMAT footer so the texture assignment controls the panel.
    path = args.out / 'panel.mesh'
    data = quad(1)
    footer_size, = struct.unpack_from('<I', data, -4)
    path.write_bytes(data[:-footer_size])
    mesh = engine.PlayerImportCookedMesh(os.fsencode(path), 30000)
    box = engine.ProceduralMeshCreate(3, vec(1, 1, 1), 3)
    require(mesh != NONE and box != NONE, 'Mesh import failed')
    textures = {}
    for label, rgb in COLORS.items():
        # Only the central square crosses the 0.5 alpha cutoff. The rim stays solid.
        raw = struct.pack('<4I', 16, 16, 64, 1024) + b''.join(
            bytes((*rgb, 127 if label == 'hole' and 4 <= x < 12 and 4 <= y < 12 else 128))
            for y in range(16) for x in range(16))
        textures[label] = engine.PipelineImportEditorRgba8(raw, len(raw), 16, 16, 28, 0x102, 0)
    require(len(set(textures.values()) | {NONE}) == len(COLORS) + 1, 'Expected four distinct textures')

    def assign(entity, label):
        tid = textures[label]
        ids = (u64 * 3)(tid, NONE, NONE)
        count = engine.PipelineAssignMeshTextureBatch(c.byref(u32(entity)), ids, 1)
        require(count == 1 and engine.GetMaterialAlbedoTexture(entity) == tid, f'Failed to bind {label}')

    def register(asset, z, scale, label):
        entity = engine.PipelineRegisterMeshEntity(asset, None, 0)
        require(entity < NONE, f'Failed to register {label} mesh')
        engine.SetEntityTransform(entity, vec(0, 0, z), vec(0, 0, 0), vec(*scale))
        assign(entity, label)
        return entity

    panel = register(mesh, 0, (2, 2, 1), 'red')
    wall = register(mesh, 1.5, (5, 4, 1), 'green')
    changes = {'blue': 'blue', 'red-again': 'red', 'alpha-127-hole': 'hole', 'alpha-128-solid': 'red'}
    lights = {'point-off': (point, 0), 'sun-dim': (sun, 1), 'sun-restore': (sun, 8)}
    for i, step in enumerate(STEPS, 1):
        print('[surface-frame]', step, file=sys.stderr, flush=True)
        if step in changes:
            assign(panel, changes[step])
        elif step in lights:
            require(engine.SetEntityLightIntensity(*lights[step]), f'Failed to apply {step}')
        elif step == 'insert-box':
            occluder = register(box, -1, (1, 1, .4), 'blue')
        elif step == 'remove-box':
            engine.PipelineUnregisterMeshEntity(occluder)
        elif step == 'reinsert-panel':
            engine.PipelineUnregisterMeshEntity(panel)
            panel = register(mesh, 0, (2, 2, 1), 'red')
        engine.PipelineTick(1 / 60)
        require(engine.PipelineRenderFrameForSceneCamera(target, camera, NONE, eye), f'Render failed at {step}')
        engine.FlushGPU()
        require(engine.SaveRenderTargetAsPng(target, os.fsencode(args.out / f'{i:02}.png')), f'PNG failed at {step}')
    print('[surface-frame] done', file=sys.stderr, flush=True)

    for entity in (panel, wall):
        engine.PipelineUnregisterMeshEntity(entity)
    for light in (point, sun):
        engine.RemoveEntityLight(light)
        engine.DestroyEntity(light)
    engine.RemoveCamera(camera)
    engine.DestroyEntity(eye)
    engine.DestroyRenderTarget(target)
    engine.DestroyStandardRenderPipeline()
    for tid in textures.values():
        require(engine.PipelineReleaseCookedTexture(tid), 'Texture release failed')
    engine.PlayerReleaseMeshAsset(box)
    engine.PlayerReleaseMeshAsset(mesh)
    engine.ShutdownAssetSystem()
    engine.ShutdownEngine()


def check(out):
    log = (out / 'engine.log').read_text(errors='replace')
    chunks = log.split('[surface-frame]')[1:-1]
    require(len(chunks) == len(STEPS) and 'VUID-' not in log and 'MTLCommandBufferError' not in log,
            'Incomplete run or GPU error, see engine.log')
    frames, instances = {}, []
    for i, (step, text) in enumerate(zip(STEPS, chunks), 1):
        frame = Frame(out / 'draw', i)
        require(json.loads((frame.directory / 'capture.json').read_text())['completion_checked'],
                f'Unchecked GPU completion at frame {i}')
        pixels = rgba(out / f'{i:02}.png', SIZE)
        audit, = [json.loads(v) for v in re.findall(r'\[CPU_STALL_AUDIT\] (\{[^\n]+\})', text)]
        require(audit['frame_complete'] and audit['submit_ok'], f'Incomplete submission at frame {i}')
        geometry = re.findall(r'\[SC_GEOMETRY_FIRST\] .*?instances=(\d+)', text)
        if step in ('point-off', 'sun-dim', 'hold', 'sun-restore'):
            built = any(r['name'] == 'render.scene_bvh_build' for r in audit['records'])
            require(not built and not geometry, f'Geometry rebuilt on light-only frame {i}')
            if step == 'hold':
                continue
            uploads = re.findall(r'\[SC_BVH_UPLOAD\] .*?blas=(\d+) triangles=(\d+)', text)
            require(not any(int(b) or int(t) for b, t in uploads), f'Static BVH uploaded at {step}')
        if step in ('insert-box', 'remove-box', 'reinsert-panel'):
            require(geometry, f'Missing geometry update at {step}')
            instances.append(int(geometry[-1]))

        # The internal render grid is twice the PNG resolution.
        expected = {'alpha-127-hole': 'green', 'blue': 'blue', 'insert-box': 'blue'}.get(step, 'red')
        for x, label in ((256, expected), (352, 'blue' if step == 'blue' else 'red')):
            rgb = frame.read('GI.GBuffer', 'albedo', '<4B', (x, 192))[:3]
            if frame.resources['GI.GBuffer', 'albedo']['format'] == 32:
                rgb = rgb[::-1]
            require(rgb == COLORS[label], f'{step} at x={x}: expected {label}, got {rgb}')
        offset = 4 * (96 * SIZE[0] + 128)
        rgb = pixels[offset:offset + 3]
        require(rgb.index(max(rgb)) == COLORS[expected].index(224), f'Wrong final color at {step}')
        frames[step] = frame

    def sample(step, stage, resource, fmt):
        return frames[step].read(stage, resource, fmt, (256, 192))

    def surface(step):
        depth, = sample(step, 'GI.GBuffer', 'depth', '<f')
        packed, = sample(step, 'Nanite.Visibility', 'packed', '<I')
        return depth, packed >> 8

    mask = ('red-again', 'alpha-127-hole', 'alpha-128-solid')
    before, hole, restored = map(surface, mask)
    require(before == restored and hole[0] > before[0] and hole[1] != before[1], 'Cutout visibility failed')
    for j, extent in enumerate((12, 30, 90, 270)):
        xs = (1024, 1024 + round(1.35 * 1024 / extent))
        solid, cut, restored = [[frames[s].read('WorldSunDepth', f'Cascade{j}', '<f', (x, 1024))[0]
                                 for x in xs] for s in mask]
        require(0 < solid[0] < cut[0] < 1 and solid == restored and abs(solid[1] - cut[1]) < 1e-5,
                f'Cutout shadow failed in cascade {j}')

    lit, off, dim, restored = [sample(s, 'DeferredLighting', 'DeferredOutput', '<4e')[:3]
                               for s in ('alpha-128-solid', 'point-off', 'sun-dim', 'sun-restore')]
    require(lit[0] > off[0] > dim[0] and off == restored, 'Light response or same-phase restoration failed')
    require(instances == [3, 2, 2], f'Unexpected instance counts {instances}')
    box, panel, reordered = map(surface, ('insert-box', 'remove-box', 'reinsert-panel'))
    require(box[0] < panel[0] == reordered[0] and panel[1] != reordered[1], 'Stale depth or cluster after reorder')


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True)
    binary = args.engine.resolve().parent
    rois = [f'WorldSunDepth/Cascade{j}@1024,1024,128,1' for j in range(4)]
    rois.extend(f'{name}@256,192,97,1' for name in ('GI.GBuffer/albedo', 'GI.GBuffer/depth',
                                                    'DeferredLighting/DeferredOutput', 'Nanite.Visibility/packed'))
    env = fixture_env(False)
    clear_capture_env(env)
    env.update(DYLD_LIBRARY_PATH=str(binary), PRIMAL_REPO_ROOT=str(REPO),
               PRIMAL_SHADER_ROOT=str(REPO if args.backend == 'metal' else binary),
               PRIMAL_LIGHT_SHADOW_PAGES='1', PRIMAL_RENDER_SCALE='1', PRIMAL_WORLD_TEXTURE_MASKS='1',
               PRIMAL_CPU_STALL_AUDIT='1', PRIMAL_SC_GEOMETRY_CACHE_DIR=str(out / 'cache'),
               PRIMAL_SC_PATCH_TRANSFORMS='1', PRIMAL_SC_SPARSE_UPLOAD='1', PRIMAL_SC_REFIT_TLAS='1',
               PRIMAL_SC_RETAIN_STATIC_SURFACES='1', PRIMAL_SC_INCLUDE_FALLBACK_CARDS='1',
               LUMEN_COMPARE_CULL_STAGES='1', LUMEN_COMPARE_DIR=str(out / 'draw'),
               LUMEN_COMPARE_FRAMES=','.join(map(str, range(1, len(STEPS) + 1))),
               LUMEN_COMPARE_PASSES='GI.GBuffer,WorldSunDepth,DeferredLighting,Nanite.Visibility',
               LUMEN_COMPARE_TEXTURE_ROIS=';'.join(rois))
    with (out / 'engine.log').open('wb') as log:
        subprocess.run([sys.executable, '-B', *sys.argv, '--render'], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=180)
    check(out)
    print(args.backend, 'material, cutout, light and membership changes passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--backend', choices=('metal', 'vulkan'), required=True)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    parser.add_argument('--render', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O to keep PNG validation enabled')
    if args.render:
        render(args)
    else:
        run(args)
