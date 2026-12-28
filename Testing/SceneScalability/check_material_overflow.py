"""A rejected model update must preserve ECS and the rendered albedo of both parts."""
import argparse
import ctypes as c
import gzip
import math
import os
from pathlib import Path
from struct import pack, unpack_from
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DynamicGI'))
from check_receivers import Frame
from moving_geometry import load_engine, vec
from player_world_lights import rgba


NONE = 0xffffffff
SIZE = (256, 256)
RED = (224, 0, 0)


def check(args):
    args.out.mkdir(parents=True)
    os.environ.update(PRIMAL_WORLD_TEXTURE_MASKS='0', PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0',
                      PRIMAL_RENDER_SCALE='1', PRIMAL_SC_GEOMETRY_CACHE_DIR=str(args.out / 'cache'),
                      LUMEN_COMPARE_DIR=str(args.out / 'draw'), LUMEN_COMPARE_FRAMES='1,2,3',
                      LUMEN_COMPARE_PASSES='GI.GBuffer', LUMEN_COMPARE_TEXTURE_ROIS='GI.GBuffer/albedo@194,256,125,1')
    engine = load_engine(args.engine)
    u32, u64 = c.c_uint32, c.c_uint64
    signatures = {
        'PlayerImportCookedMesh': (u64, c.c_char_p, u32),
        'RemoveEntityMaterial': (None, u32), 'HasEntityMaterial': (u32, u32),
        'GetEntityIdWithMaterial': (u32, u32), 'GetEntityCountWithMaterial': (u32,),
        'PipelineBeginWorldMaterials': (u32, u32, u32, u32),
        'PipelineImportEditorRgba8': (u64, c.c_void_p, u32, u32, u32, u32, u32, u32),
        'PipelineReleaseCookedTexture': (u32, u64),
        'PipelineAssignMeshTextureBatch': (u32, c.POINTER(u32), c.POINTER(u64), u32),
        'GetMaterialAlbedoTexture': (u64, u32), 'GetMaterialNormalTexture': (u64, u32),
        'GetMaterialOrmTexture': (u64, u32),
    }
    for name, (result, *params) in signatures.items():
        fn = getattr(engine, name)
        fn.restype, fn.argtypes = result, params

    platform = {'metal': 3, 'vulkan': 2}[args.backend]
    assert engine.InitializeEngine(platform, 1) and engine.GetEngineRHIPlatform() == platform
    assert engine.InitializeAssetSystem()
    engine.SetPipelineViewportSize(*SIZE)
    assert engine.CreateVulkanWorldGIPipeline(engine.GetEngineDeviceHandle())
    engine.PipelineSetEditorMode(0)
    engine.PipelineApplyModePreset(3)
    engine.PipelineClearEnvironmentMap()
    assert engine.PipelineBeginWorldMaterials(1, 0, 0)
    # Reject an impossible replacement before injecting proxies. The one-layer plan must survive.
    assert not engine.PipelineBeginWorldMaterials(0xffffffff, 0, 0)

    eye = engine.CreateEntity(0, 0, -5)
    engine.SetEntityTransform(eye, None, vec(0, math.pi, 0), None)
    aspect = SIZE[0] / SIZE[1]
    assert engine.AddEntityCamera(eye, 0, math.pi / 3, aspect, .05, 50, vec(0, 1, 0))
    camera = engine.CreateCamera(eye, 1 / 3, aspect, .05, 50)
    target = engine.CreateRenderTarget(*SIZE, 1)
    assert camera != NONE and target
    light = engine.CreateEntity(0, 0, -2.5)
    assert engine.AddEntityLightV2(light, 1, 1000, vec(1, 1, 1), 12, 0, 0, 1, 0, 1)

    # Retain both panel primitives but remove their authored emissive materials.
    raw = gzip.decompress((Path(__file__).with_name('fixtures') / 'panel.mesh.gz').read_bytes())
    magic, size = unpack_from('<4sI', raw, len(raw) - 8)
    assert magic == b'SMAT'
    path = args.out / 'panel.mesh'
    path.write_bytes(raw[:-size])
    mesh = engine.PlayerImportCookedMesh(os.fsencode(path), 30000)
    assert mesh != NONE

    def parts():
        return {engine.GetEntityIdWithMaterial(i) for i in range(engine.GetEntityCountWithMaterial())}

    before = parts()
    entity = engine.PipelineRegisterMeshEntity(mesh, None, 0)
    assert entity < NONE
    child, = parts() - before - {entity}

    def texture(rgb):
        data = pack('<4I', 16, 16, 64, 1024) + bytes((*rgb, 255)) * 256
        return engine.PipelineImportEditorRgba8(data, len(data), 16, 16, 28, 0, 0)

    def assign(albedo):
        ids = (u64 * 3)(albedo, NONE, NONE)
        count = engine.PipelineAssignMeshTextureBatch(c.byref(u32(entity)), ids, 1)
        bound = (engine.GetMaterialAlbedoTexture(entity), engine.GetMaterialNormalTexture(entity),
                 engine.GetMaterialOrmTexture(entity))
        print(f'requested={albedo} accepted={count} bound={bound}', flush=True)
        return count, bound

    red, blue = texture(RED), texture((0, 0, 224))
    assert len({red, blue, NONE}) == 3

    def capture(n):
        engine.PipelineTick(1 / 60)
        assert engine.PipelineRenderFrameForSceneCamera(target, camera, NONE, eye)
        engine.FlushGPU()
        assert engine.SaveRenderTargetAsPng(target, os.fsencode(args.out / f'{n}.png'))

    previous = (red, NONE, NONE)
    assert assign(red) == (1, previous)
    capture(1)
    assert assign(blue) == (0, previous)  # Layer plan exhausted.
    capture(2)
    assert assign(red + (1 << 32)) == (0, previous)  # Truncating to 32 bits would alias red.
    assert assign(NONE - 1) == (0, previous)  # No such content ID.
    assert assign(NONE) == (1, (NONE, NONE, NONE))
    assert assign(red) == (1, previous)
    # A legal clear must not reach the owner if its second primitive cannot accept it.
    engine.RemoveEntityMaterial(child)
    assert not engine.HasEntityMaterial(child)
    assert assign(NONE) == (0, previous)
    capture(3)

    engine.PipelineUnregisterMeshEntity(entity)
    engine.RemoveEntityLight(light)
    engine.RemoveCamera(camera)
    engine.DestroyEntity(eye)
    engine.DestroyEntity(light)
    engine.DestroyRenderTarget(target)
    engine.DestroyStandardRenderPipeline()
    for tid in (red, blue):
        assert engine.PipelineReleaseCookedTexture(tid)
    engine.PlayerReleaseMeshAsset(mesh)
    engine.ShutdownAssetSystem()
    engine.ShutdownEngine()

    for n in (1, 2, 3):
        frame = Frame(args.out / 'draw', n)
        item = frame.resources['GI.GBuffer', 'albedo']
        assert item['format'] in (32, 36)
        pixels = rgba(args.out / f'{n}.png', SIZE)
        for x in (97, 159):
            rgb = frame.read('GI.GBuffer', 'albedo', '<4B', (2*x, 256))[:3]
            if item['format'] == 32:
                rgb = rgb[::-1]
            offset = 4 * (128 * SIZE[0] + x)
            r, g, b = pixels[offset:offset + 3]
            print(f'frame={n} x={x} albedo={rgb} final={(r, g, b)}')
            assert rgb == RED and r > 80 and r > max(g, b) + 25


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--backend', choices=['metal', 'vulkan'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    check(args)
