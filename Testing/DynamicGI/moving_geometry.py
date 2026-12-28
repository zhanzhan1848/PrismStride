"""A4 fixed-motion fixture. Run each mode in its own process and save stderr for SC_BVH_UPLOAD."""
import argparse
import ctypes as c
import json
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


def render(args, paired_motion=(), *, sky_steps=None, capture_frames=None):
    """Paired motion specifies camera X and two local box positions.

    Sky-only intensity changes and explicit capture frames use one-based ordinals.
    """
    origin = paired_motion[0][0] if paired_motion else 0

    def place(i, frame):
        if paired_motion:
            return vec(origin + paired_motion[frame][i + 1], 1.06, 0)
        return position(i, frame)

    args.out.mkdir(parents=True)
    os.environ.update(PRIMAL_CPU_STALL_AUDIT='1', PRIMAL_TONE_EV='0', PRIMAL_TONE_ADAPT='0',
                      PRIMAL_RENDER_SCALE='.5' if args.resize else '1',
                      PRIMAL_SC_GEOMETRY_CACHE_DIR=str(args.out.resolve() / 'cache'))
    if args.resize:
        os.environ.update(LUMEN_COMPARE_DIR=str(args.out.resolve() / 'draw'),
                          LUMEN_COMPARE_FRAMES='2,3,4,5,6', LUMEN_COMPARE_PASSES='Nanite.HZB,TAAPass.Inputs')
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
    if sky_steps:
        engine.UpdateSceneEnvironment.argtypes = [c.POINTER(c.c_float)]
        engine.UpdateSceneEnvironment.restype = c.c_uint32
        environment = (c.c_float * 24)(.05, .05, .05, sky_steps[1], .7, .75, .8, 10, 200, .01,
                                        0, 0, .2, .4, 0, 2, 1)
        assert engine.UpdateSceneEnvironment(environment)
    engine.PipelineClearEnvironmentMap()
    eye = engine.CreateEntity(origin, 4.7, 8.5)
    engine.SetEntityTransform(eye, None, vec(-.45, 0, 0), None)
    assert engine.AddEntityCamera(eye, 0, math.pi / 3, width / height, .05, 500, vec(0, 1, 0))
    camera = engine.CreateCamera(eye, 60 / 180, width / height, .05, 500)
    target = engine.CreateRenderTarget(width, height, 1)
    assert camera != invalid and target
    light = engine.CreateEntity(origin - 3.7, 4, 1.8)
    assert engine.AddEntityLightV2(light, 1, 0 if sky_steps else 650, vec(1, .78, .54), 12, 0, 0, 1, 0, 1)
    box = engine.ProceduralMeshCreate(3, vec(1, 1, 1), 3)
    assert box != invalid
    handles = []

    def add(point, scale):
        handle = engine.PipelineRegisterMeshEntity(box, None, 0)
        assert handle < invalid
        engine.SetEntityTransform(handle, point, vec(0, 0, 0), scale)
        handles.append(handle)
        return handle

    add(vec(origin, -.08, 0), vec(14, .16, 10))
    add(vec(origin, 1.5, -4.85), vec(14, 3, .15))
    # Increase the static population behind the eye at fixed world bounds.
    for i in range(args.static - 2):
        add(vec(origin - 6 + i % 17 * .75, .18, 11 + i // 17 * 10 / ((args.static - 3) // 17)), vec(.16, .36, .16))
    moving = [add(place(i, 0), vec(.48, 2.12, .48) if not i or paired_motion else vec(.29, .76, .29))
              for i in range(args.moving)]
    assert len(set(handles)) == args.static + args.moving
    # Keep readback outside the default timing interval (9 through 40).
    # Other lengths observe consecutive frames, e.g. tail capture and reuse.
    if capture_frames is None:
        capture_frames = (6, 42) if args.frames == 42 else (args.frames - 1, args.frames)
        if args.resize or paired_motion:
            capture_frames = range(1, args.frames + 1)
    for frame in range(args.frames):
        if args.resize and frame in (2, 4):
            width, height = (160, 96) if frame == 2 else (240, 144)
            engine.DestroyRenderTarget(target)
            target = engine.CreateRenderTarget(width, height, 1)
            assert target
            engine.SetPipelineViewportSize(width, height)
        if paired_motion and frame and paired_motion[frame][0] != paired_motion[frame - 1][0]:
            engine.SetEntityTransform(eye, vec(paired_motion[frame][0], 4.7, 8.5), None, None)
        for i, entity in enumerate(moving):
            engine.SetEntityTransform(entity, place(i, frame), None, None)
        if sky_steps and frame and frame + 1 in sky_steps:
            environment[3] = sky_steps[frame + 1]
            assert engine.UpdateSceneEnvironment(environment)
        engine.PipelineTick(1 / 60)
        assert engine.PipelineRenderFrameForSceneCamera(target, camera, invalid, eye), frame
        if frame + 1 in capture_frames:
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
    if args.resize:
        # A correct final blit alone can hide an old depth pyramid.
        for n in range(2, 7):
            directory = args.out / 'draw' / f'frame-{n}'
            capture = json.loads((directory / 'capture.json').read_text())
            assert capture['complete'] and capture['completion_checked']
            mip = next(r for r in capture['resources'] if r['pass'] == 'Nanite.HZB' and r['name'] == 'mip-0')
            taa = json.loads((directory / 'taa-inputs.json').read_text())
            expected = (160, 96) if n in (3, 4) else (240, 144)
            assert (mip['width'], mip['height']) == (taa['width'], taa['height']) == expected, n
            assert taa['history_valid'] == taa['depth_valid'] == (n % 2 == 0), n


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--backend', choices=['metal', 'vulkan'], required=True)
    parser.add_argument('--static', type=int, choices=[32, 128, 512], required=True)
    parser.add_argument('--moving', type=int, choices=[1, 10, 100], required=True)
    parser.add_argument('--frames', type=int, default=42,
                        help='Render at least two frames. Non-default runs save the last two images.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resize', action='store_true',
                        help='Run six frames at 240x144, 160x96, 240x144 and check depth and TAA after each switch.')
    args = parser.parse_args()
    if args.resize:
        args.frames = 6
    if args.frames < 2:
        parser.error('--frames must be at least 2')
    render(args)
