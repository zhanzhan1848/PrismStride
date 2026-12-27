"""A4 fixed-motion fixture. Run each mode in its own process and save stderr for SC_BVH_UPLOAD."""
import argparse
import ctypes as c
import math
import os
from pathlib import Path


def load_engine(path):
    engine = c.CDLL(str(path.resolve()))
    u32, u64, f32 = c.c_uint32, c.c_uint64, c.c_float
    vec = c.POINTER(f32)
    signatures = {
        'InitializeEngine': (u32, u32, u32), 'ShutdownEngine': (None,),
        'GetEngineRHIPlatform': (u32,), 'GetEngineDeviceHandle': (u64,),
        'InitializeAssetSystem': (u32,), 'ShutdownAssetSystem': (None,),
        'SetPipelineViewportSize': (None, u32, u32), 'CreateVulkanWorldGIPipeline': (u32, u64),
        'PipelineSetEditorMode': (None, u32), 'PipelineApplyModePreset': (None, u32),
        'PipelineClearEnvironmentMap': (None,), 'DestroyStandardRenderPipeline': (None,),
        'CreateEntity': (u32, f32, f32, f32), 'DestroyEntity': (None, u32),
        'SetEntityTransform': (None, u32, vec, vec, vec),
        'AddEntityCamera': (u32, u32, u32, f32, f32, f32, f32, vec),
        'CreateCamera': (u32, u32, f32, f32, f32, f32), 'RemoveCamera': (None, u32),
        'CreateRenderTarget': (u64, u32, u32, u32), 'DestroyRenderTarget': (None, u64),
        'ProceduralMeshCreate': (u64, u32, vec, u32), 'PlayerReleaseMeshAsset': (None, u64),
        'PipelineRegisterMeshEntity': (u64, u64, c.c_void_p, u32), 'PipelineUnregisterMeshEntity': (None, u64),
        'AddEntityLightV2': (u32, u32, u32, f32, vec, f32, f32, f32, u32, u32, u32),
        'RemoveEntityLight': (None, u32), 'PipelineTick': (None, f32),
        'PipelineRenderFrameForSceneCamera': (u32, u64, u32, u32, u32),
        'SaveRenderTargetAsPng': (c.c_int, u64, c.c_char_p), 'FlushGPU': (None,),
    }
    for name, (result, *args) in signatures.items():
        fn = getattr(engine, name)
        fn.restype, fn.argtypes = result, args
    return engine


def vec(x, y, z):
    return (c.c_float * 3)(x, y, z)


def position(index, frame):
    x = .65 * math.sin((frame - 4) * .128)
    if not index:
        return vec(x, 1.06, 0)
    # Omit the centre cell occupied by the tall marker.
    cell = index - 1 if index <= 55 else index
    return vec((cell % 10 - 5) * .77 + x, .38, (cell // 10 - 5) * .76)


def render(args):
    args.out.mkdir(parents=True)
    os.environ.update(PRIMAL_CPU_STALL_AUDIT='1', PRIMAL_TONE_EV='0', PRIMAL_TONE_ADAPT='0',
                      PRIMAL_RENDER_SCALE='1', PRIMAL_SC_GEOMETRY_CACHE_DIR=str(args.out.resolve() / 'cache'))
    engine = load_engine(args.engine)
    platform = {'metal': 3, 'vulkan': 2}[args.backend]
    invalid = 0xffffffff
    width, height = 240, 144
    assert engine.InitializeEngine(platform, 1) and engine.GetEngineRHIPlatform() == platform
    assert engine.InitializeAssetSystem()
    engine.SetPipelineViewportSize(width, height)
    assert engine.CreateVulkanWorldGIPipeline(engine.GetEngineDeviceHandle())
    engine.PipelineSetEditorMode(0)
    engine.PipelineApplyModePreset(3)
    engine.PipelineClearEnvironmentMap()
    eye = engine.CreateEntity(0, 4.7, 8.5)
    engine.SetEntityTransform(eye, None, vec(-.45, 0, 0), None)
    assert engine.AddEntityCamera(eye, 0, math.pi / 3, width / height, .05, 500, vec(0, 1, 0))
    camera = engine.CreateCamera(eye, 60 / 180, width / height, .05, 500)
    target = engine.CreateRenderTarget(width, height, 1)
    assert camera != invalid and target
    light = engine.CreateEntity(-3.7, 4, 1.8)
    assert engine.AddEntityLightV2(light, 1, 650, vec(1, .78, .54), 12, 0, 0, 1, 0, 1)
    box = engine.ProceduralMeshCreate(3, vec(1, 1, 1), 3)
    assert box != invalid
    handles = []

    def add(point, scale):
        handle = engine.PipelineRegisterMeshEntity(box, None, 0)
        assert handle < invalid
        engine.SetEntityTransform(handle, point, vec(0, 0, 0), scale)
        handles.append(handle)
        return handle

    add(vec(0, -.08, 0), vec(14, .16, 10))
    add(vec(0, 1.5, -4.85), vec(14, 3, .15))
    # Increase the static population behind the eye at fixed world bounds.
    for i in range(args.static - 2):
        add(vec(-6 + i % 17 * .75, .18, 11 + i // 17 * 10 / ((args.static - 3) // 17)), vec(.16, .36, .16))
    moving = [add(position(i, 0), vec(.29, .76, .29) if i else vec(.48, 2.12, .48)) for i in range(args.moving)]
    assert len(set(handles)) == args.static + args.moving
    # Keep readback outside the default timing interval (9 through 40).
    # Other lengths observe consecutive frames, e.g. tail capture and reuse.
    samples = (5, 41) if args.frames == 42 else (args.frames - 2, args.frames - 1)
    for frame in range(args.frames):
        for i, entity in enumerate(moving):
            engine.SetEntityTransform(entity, position(i, frame), None, None)
        engine.PipelineTick(1 / 60)
        assert engine.PipelineRenderFrameForSceneCamera(target, camera, invalid, eye), frame
        if frame in samples:
            engine.FlushGPU()
            assert engine.SaveRenderTargetAsPng(target, os.fsencode(args.out / f'{frame}.png'))
    for entity in reversed(handles):
        engine.PipelineUnregisterMeshEntity(entity)
    engine.RemoveEntityLight(light)
    engine.RemoveCamera(camera)
    engine.DestroyEntity(eye)
    engine.DestroyEntity(light)
    engine.DestroyRenderTarget(target)
    engine.DestroyStandardRenderPipeline()
    engine.PlayerReleaseMeshAsset(box)
    engine.ShutdownAssetSystem()
    engine.ShutdownEngine()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--backend', choices=['metal', 'vulkan'], required=True)
    parser.add_argument('--static', type=int, choices=[32, 128, 512], required=True)
    parser.add_argument('--moving', type=int, choices=[1, 10, 100], required=True)
    parser.add_argument('--frames', type=int, default=42,
                        help='Render at least two frames. Non-default runs save the last two images.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error('--frames must be at least 2')
    render(args)
