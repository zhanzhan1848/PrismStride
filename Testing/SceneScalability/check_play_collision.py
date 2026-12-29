"""Compare independent Play collision proxies with full triangles across an offline bake and a fresh load."""
import argparse
import ctypes as c
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter_ns

TESTING = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TESTING / 'DynamicGI'), str(TESTING / 'CharacterAnimation')]
from moving_geometry import load_engine, vec
from e2e_sponza_locomotion import PhysicsSettings

# A 4 cm partition wall and a 24 cm step occupy different 16 m cells.
# Camera and character use separate wall proxies. Trace from both sides so
# accidentally including both walls is observable whichever one is nearer.
RAYS = {
    'wall_front': ((3, 1, 2.3), (1, 0, 0), (.98, 1.48)),
    'wall_back': ((5.5, 1, 2.3), (-1, 0, 0), (1.48, .98)),
    'step_top': ((20.3, 1, 2.3), (0, -1, 0), (.76, .76)),
    'step_riser': ((18, .12, 2.3), (1, 0, 0), (1.25, 1.25)),
}
LIMIT = 3.


def run_phase(args):
    engine = load_engine(args.engine)
    u32, f32 = c.c_uint32, c.c_float
    ids, point = c.POINTER(u32), c.POINTER(f32)
    for name, (result, *params) in {
        'PhysicsInitialize': (u32, c.POINTER(PhysicsSettings)), 'PhysicsShutdown': (None,),
        'PhysicsRaycast': (u32, point, point, f32, point), 'PhysicsBodyRemove': (u32, c.c_uint64),
        'PipelineBakePlayCollision': (u32, ids, u32, ids, u32),
        'PipelineSetPlayCameraCollision': (u32, ids, u32),
        'PipelineTracePlayCameraCollision': (f32, point, point, f32),
        'PipelineCreatePlayMeshBody': (c.c_uint64, ids, u32),
    }.items():
        fn = getattr(engine, name)
        fn.restype, fn.argtypes = result, params
    api = {'metal': 3, 'vulkan': 2}[args.backend]
    assert engine.InitializeEngine(api, 1) and engine.GetEngineRHIPlatform() == api
    assert engine.InitializeAssetSystem()
    engine.SetPipelineViewportSize(240, 144)
    assert engine.CreateVulkanWorldGIPipeline(engine.GetEngineDeviceHandle())
    engine.PipelineSetEditorMode(0)
    assert engine.PhysicsInitialize(c.byref(PhysicsSettings((0, -9.81, 0), 256, 0, 1/60, 5)))
    box = engine.ProceduralMeshCreate(3, vec(1, 1, 1), 3)
    assert box != 0xffffffff
    entities = []

    def obstacle(x, width, height):
        # The proxy replaces two adjacent boxes with identical exterior planes.
        pieces = [(1.5, 1), (2.5, 1)] if args.phase == 'reference' else [(2, 2)]
        result = []
        for z, depth in pieces:
            entity = engine.PipelineRegisterMeshEntity(box, None, 0)
            assert entity != 0xffffffff
            engine.SetEntityTransform(entity, vec(x, height / 2, z), vec(0, 0, 0), vec(width, height, depth))
            entities.append(entity)
            result.append(entity)
        return result

    step = obstacle(20, 1.5, .24)
    actor = step + obstacle(4, -.04, 2)
    camera = step + obstacle(4.5, -.04, 2)
    a, b = (u32 * len(actor))(*actor), (u32 * len(camera))(*camera)
    start = perf_counter_ns()
    if args.phase == 'bake':
        assert engine.PipelineBakePlayCollision(a, len(a), b, len(b))
    else:
        assert engine.PipelineSetPlayCameraCollision(b, len(b))
        body = engine.PipelineCreatePlayMeshBody(a, len(a))
        assert body
    elapsed = (perf_counter_ns() - start) / 1e6
    distances = {}
    for name, (origin, direction, expected) in RAYS.items():
        hit = (f32 * 6)()
        ray = vec(*origin), vec(*direction), LIMIT
        physical = engine.PhysicsRaycast(*ray, hit)
        camera_distance = engine.PipelineTracePlayCameraCollision(*ray)
        if args.phase == 'bake':
            assert not physical and camera_distance == LIMIT, ('published during bake', name)
            continue
        assert physical, ('miss', name)
        pair = math.dist(origin, hit[:3]), camera_distance
        assert all(abs(x-y) < 1e-4 for x, y in zip(pair, expected)), (name, pair, expected)
        distances[name] = pair
    if args.phase != 'bake':
        assert engine.PhysicsBodyRemove(body) and engine.PipelineSetPlayCameraCollision(None, 0)
    engine.PhysicsShutdown()
    for entity in reversed(entities):
        engine.PipelineUnregisterMeshEntity(entity)
    engine.DestroyStandardRenderPipeline()
    engine.PlayerReleaseMeshAsset(box)
    engine.ShutdownAssetSystem()
    engine.ShutdownEngine()
    report = dict(prepare_ms=elapsed, character_meshes=len(a), camera_meshes=len(b), distances_m=distances)
    (args.out / f'{args.phase}.json').write_text(json.dumps(report, indent=2))


def compare(args):
    args.out.mkdir(parents=True)
    results = {}
    for phase in ('reference', 'bake', 'hot'):
        mode = '0' if phase == 'reference' else '1'
        env = dict(os.environ, PRIMAL_PLAY_COLLISION_CACHE=mode, PRIMAL_PLAY_COLLISION_PARTITIONS=mode,
                   PRIMAL_PLAY_SHAPE_CACHE_DIR=str(args.out / 'shapes'),
                   PRIMAL_SC_GEOMETRY_CACHE_DIR=str(args.out / 'geometry'))
        path = args.out / f'{phase}.log'
        with path.open('wb') as log:
            subprocess.run([sys.executable, '-B', __file__, *sys.argv[1:], '--phase', phase], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
        text = path.read_text(errors='replace')
        assert 'validation] ERROR:' not in text and 'MTLCommandBufferError' not in text, path
        if phase != 'reference':
            counts = re.findall(r'\[PlayCollision\] partitions=(\d+) restored=(\d+) built=(\d+) bake=(\d+)', text)
            assert counts == [('2', '0', '2', '1') if phase == 'bake' else ('2', '2', '0', '0')], path
            hits = re.findall(r'\[PlayCollision\] camera cached=(true|false|0|1)', text)
            assert [x in ('1', 'true') for x in hits] == [phase == 'hot'], path
        results[phase] = json.loads((args.out / f'{phase}.json').read_text())
    reference, hot = (results[phase]['distances_m'] for phase in ('reference', 'hot'))
    peak = max(abs(x-y) for name in RAYS for x, y in zip(reference[name], hot[name]))
    assert peak < 1e-4, peak
    report = dict(backend=args.backend, order=['character', 'camera'], max_proxy_error_m=peak, phases=results)
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2))
    print(args.backend, 'two hot partitions, no triangle rebuild, max proxy error (m)', peak)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('requires assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--backend', choices=['metal', 'vulkan'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=['reference', 'bake', 'hot'], help=argparse.SUPPRESS)
    options = parser.parse_args()
    options.out = options.out.resolve()
    (run_phase if options.phase else compare)(options)
