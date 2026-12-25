"""Export authored two-room scenes with PrimalBuild and measure the normal Vulkan Player."""
import argparse
import json
import math
import os
import statistics
import struct
import subprocess
import uuid
import zlib
from pathlib import Path

from player_world_lights import rgba
from response import samples
from two_room import BOXES, COLORS, FLUX, SOURCE, RECEIVERS, reference


CAMERAS = {'onscreen': ((2.,1.,-1.6), RECEIVERS['corner']),
           'offscreen': ((1.,1.,-.251), RECEIVERS['corner']),
           'sealed': ((5.,.8,-.8), RECEIVERS['sealed']),
           'panel': ((-1.5,1.5,-1.3), (-1.5,1.5,1.9))}


def save(path, data):
    path.write_text(json.dumps(data, indent=2)+'\n')


def guid(name):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, 'primal:two-room-player/' + name))


def component(kind, **data):
    return {'$type': kind, 'Data': {'IsEnabled': True, **data}}


def entity(name, *components):
    return dict(EntityGuid=guid(name), Name=name, IsEnabled=True, Components=components)


def transform(pos, scale=(1.,1.,1.), rotation=(0.,0.,0.)):
    values = {}
    for prefix, triple in [('Position',pos), ('Scale',scale), ('Rotation',rotation)]:
        values.update((prefix+k,v) for k,v in zip('XYZ',triple))
    return component('transform', **values)


def make_materials(directory):
    for material,rgb in COLORS.items():
        # The cooked source is an sRGB 16x16 TEXR. Texture sampling decodes it
        # when the normal material importer resamples to its linear GPU array.
        tile = struct.pack('<4I',16,16,64,1024) + bytes((*rgb,255))*256
        data = zlib.compress(tile)
        desc = struct.pack('<4sII7I6II',b'TEXR',1,0,1,2,1,0,0,0,0,16,16,1,0,1,29,len(data))
        (directory / (material+'.texture')).write_bytes(desc+data)
        save(directory / (material+'.material.json'), dict(SchemaVersion=2,Name=material,Textures={}))
        save(directory / (material+'.material.json.meta'),dict(MetaVersion=1,Guid=guid(material),Importer='material',Settings={}))
        save(directory / (material+'.material.material.graph.json'),
             dict(nodes=[{'type':'ConstantTexture','params':{'asset_path':material+'.texture'}},
                         {'type':'MaterialOutput'}],
                  connections=[dict(from_node=0,from_pin=0,to_node=1,to_pin=4)]))


def prepare(exporter, directory, door_script=None):
    project = directory/'input'
    materials = project/'Content/Materials'
    materials.mkdir(parents=True)
    (project/'Scenes').mkdir()
    make_materials(materials)
    boxes = [b for b in BOXES if b[0]!='door']
    walls = [entity(name,transform(tuple((a+b)*.5 for a,b in zip(lo,hi)),tuple(b-a for a,b in zip(lo,hi))),
                    component('meshRenderer',BuiltinMesh=2, MaterialGuids=[guid(color)]))
             for name,lo,hi,color in boxes]
    poses = CAMERAS.items()
    if door_script is not None:
        scripts = project/'Content/Scripts'
        scripts.mkdir()
        (scripts/'door.lua').write_text(door_script, encoding='utf-8')
        save(scripts/'door.lua.meta',dict(MetaVersion=1,Guid=guid('door.lua'),Importer='UnknownImporter',Settings={}))
        name, lo, hi, color = next(box for box in BOXES if box[0] == 'door')
        center = [(a+b)*.5 for a,b in zip(lo,hi)]
        center[1] += 3
        walls.append(entity(name, transform(center, tuple(b-a for a,b in zip(lo,hi))),
                            component('meshRenderer', BuiltinMesh=2, MaterialGuids=[guid(color)]),
                            component('scriptLua', ScriptAssetGuid=guid('door.lua'), ScriptName='door.lua')))
        poses = [('offscreen', CAMERAS['offscreen'])]
    spot = entity('spot',transform(SOURCE),component('light',LightType=2,ColorR=1.,ColorG=1.,ColorB=1.,
                  Intensity=FLUX,Range=0.,UmbraAngle=math.radians(20),PenumbraAngle=math.radians(30),
                  CastShadow=True,Photometric=True))
    scene_id = guid('scene')
    save(project/'Rooms.primal',dict(SchemaVersion=2,ProjectGuid=guid('project'),Name='Rooms',
         BuildConfig='Debug',DefaultScene=scene_id,Scenes=[scene_id]))
    for pose,(eye,target) in poses:
        d = [v-w for v,w in zip(target,eye)]
        angles = (-math.atan2(d[1],math.hypot(d[0],d[2])),math.atan2(d[0],d[2]),0.)
        camera = entity('camera',transform(eye,rotation=angles),component('camera',ProjectionType=0,
                         FieldOfView=60, NearPlane=.1, FarPlane=1000., IsMain=True))
        save(project/'Scenes'/f'{scene_id}.scene',{'SchemaVersion':2,'$id':scene_id,'Name':'Rooms',
             'Environment':dict(MainCameraEntityGuid=guid('camera'),SkyboxEnabled=False,
                                AmbientR=0.,AmbientG=0.,AmbientB=0.,AmbientIntensity=0.,SkyR=0.,SkyG=0.,SkyB=0.),
             'Entities':[camera, *walls, spot]})
        portable = directory/(pose+'-world')
        with (directory/(pose+'-export.log')).open('w') as log:
            subprocess.run([exporter,project/'Rooms.primal','--export-world',portable],stdout=log,
                           stderr=subprocess.STDOUT,check=True,timeout=120)
        scene, = portable.glob('data/*/*.primalrun')
        rows=scene.read_text().splitlines()
        if rows.count('builtin box')!=len(walls) or sum(v.startswith('tex 0 ') for v in rows)!=len(walls):
            raise ValueError(f'Export failed to retain all {len(walls)} textured boxes in {scene}')
        if door_script is not None:
            script, = [row.split('"')[1] for row in rows if row.startswith('script "')]
            if Path(script).is_absolute() or (scene.parent/script).read_text(encoding='utf-8') != door_script:
                raise ValueError(f'Export failed to package the door script in {scene}')
    project.rename(directory/'disconnected-source')
    save(directory/'reference.json',reference(boxes,96,True))


def capture_environment(output, samples_per_receiver, receiver_spacing, frames, passes, rois):
    env=dict(os.environ, PRIMAL_RENDER_SCALE='.5',PRIMAL_TONE_ADAPT='0',PRIMAL_TONE_EV='0',
             PRIMAL_VK_WORLD_BOUNCE_SAMPLES=str(samples_per_receiver),PRIMAL_VK_WORLD_BOUNCE_REUSE='1',
             PRIMAL_VK_WORLD_BOUNCE_SPACING=str(receiver_spacing),
             PRIMAL_VK_WORLD_SKY_SAMPLES='0',LUMEN_COMPARE_DIR=str(output),
             LUMEN_COMPARE_FRAMES=frames, LUMEN_COMPARE_PASSES=passes,LUMEN_COMPARE_TEXTURE_ROIS=';'.join(rois))
    env.pop('PRIMAL_LIGHTING_DEBUG',None)
    env.pop('PRIMAL_VK_WORLD_BOUNCE_REFERENCE',None)
    return env


def capture(player, directory, pose, run_name, samples_per_receiver=128, receiver_spacing=16, backend='vulkan'):
    world = directory/(pose+'-world')/'project.primalworld'
    output = directory / (pose + '-' + run_name)
    output.mkdir(parents=True)
    # This test reads lighting, not geometry. The window test captures full
    # GBuffer attachments, including D3D12 depth which disallows a cropped copy.
    passes='DeferredLighting,FusionIndirect,WorldBounceReference,SurfaceCache.WorldLights,SurfaceCache.Policy'
    columns = (1920 + receiver_spacing - 1) // receiver_spacing
    rows = (1080 + receiver_spacing - 1) // receiver_spacing
    rois=['DeferredLighting/DeferredOutput@956,536,8,8','FusionIndirect/FusionIndirect@956,536,8,8',
          f'WorldBounceReference/WorldBounceIrradiance@{(columns-1)//2},{(rows-1)//2},2,2']
    env = capture_environment(output, samples_per_receiver, receiver_spacing, '32,40', passes, rois)
    log_path = output/'player.log'
    try:
        with log_path.open('w') as log:
            subprocess.run([player,'--backend',backend,'--world-gi','--debug','--offscreen','--fixed',
                            '--world',world,'--width','1920','--height','1080','--record',output/'final',
                            '--record-frames','2','--record-every','39'],env=env,stdout=log,stderr=subprocess.STDOUT,
                           timeout=180,check=True)
        log=log_path.read_text(errors='replace')
        if backend == 'vulkan' and ('validation layers enabled' not in log or '[Vulkan validation] ERROR:' in log):
            raise ValueError(f'Expected clean Vulkan validation at {log_path}')
        if backend != 'vulkan' and f'[player] active RHI backend={backend}' not in log:
            raise ValueError(f'Expected {backend} backend at {log_path}')
        if f'[WorldBounceReference] grid={columns}x{rows} cosine_samples={samples_per_receiver} ' not in log:
            raise ValueError(f'Unexpected one-bounce grid or ray budget at {log_path}')
    except Exception:
        if log_path.exists():
            lines = log_path.read_text(errors='replace').splitlines()
            interesting = [ln for ln in lines if 'ERROR' in ln or 'Validation' in ln or 'failed' in ln or '[player]' in ln]
            for ln in (interesting[-12:] or lines[-12:]):
                print(f'[{pose}] {ln}', flush=True)
        raise
    return output


def read_pixels(directory):
    result = {}
    for label, resource in [('direct', 'DeferredLighting/DeferredOutput'),
                            ('indirect', 'FusionIndirect/FusionIndirect')]:
        rows = samples(directory, resource)
        if sorted(rows) != [32, 40]:
            raise ValueError(f'Missing settled frames in {directory}')
        result[label] = [statistics.mean(channel) for channel in zip(*(rgb for rgb, _ in rows.values()))]
    pixels = rgba(directory / 'final/frame_0001.png', (1920, 1080))
    center = 4 * (540 * 1920 + 960)
    result['final_rgba8'] = list(pixels[center:center + 4])
    result['bright_red_pixels'] = sum(r > 128 and r > 4 * g and r > 4 * b
                                     for r, g, b in zip(pixels[0::4], pixels[1::4], pixels[2::4]))
    return result


def verify(results, ref):
    if not results['onscreen']['bright_red_pixels'] or results['offscreen']['bright_red_pixels']:
        summary = {k: {m: v[m] for m in ('direct', 'indirect', 'final_rgba8', 'bright_red_pixels')}
                   for k, v in results.items()}
        raise ValueError(f'The two views did not bracket visibility of the illuminated panel: {summary}')
    panel = results['panel']
    if panel['direct'][0] < 4 or panel['final_rgba8'][0] < 120:
        raise ValueError(f'Red wall did not receive the spot: {panel}')
    for pose in ('onscreen', 'offscreen', 'sealed'):
        if max(map(abs, results[pose]['direct'])) > 1e-4:
            raise ValueError(f'Direct illumination leaked into {pose}: {results[pose]}')
        expected = ref['sealed' if pose == 'sealed' else 'corner']
        for actual, target in zip(results[pose]['indirect'], expected):
            if abs(actual - target) > max(.1 * target, .01 * ref['corner'][0]):
                raise ValueError(f'{pose} indirect {results[pose]["indirect"]} outside CPU reference {expected}')
        r, g, b, _ = results[pose]['final_rgba8']
        if pose == 'sealed' and max(r, g, b) > 1:
            raise ValueError(f'Sealed room has visible light: {results[pose]}')
        if pose != 'sealed' and r <= max(1, 2 * g, 2 * b):
            raise ValueError(f'Missing red bounce in normal composite: {results[pose]}')
    if abs(results['onscreen']['indirect'][0] - results['offscreen']['indirect'][0]) > .05 * ref['corner'][0]:
        raise ValueError('Direct view of the wall changed the receive-point bounce')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--exporter', type=Path, help='Build four portable packages in a new directory')
    parser.add_argument('--player', type=Path, help='Run and verify all four packages')
    parser.add_argument('--run-name', default='native')
    parser.add_argument('--backend', choices=('vulkan', 'metal', 'd3d12'), default='vulkan')
    parser.add_argument('--bounce-samples', type=int, choices=(64,128,256,512), default=128)
    parser.add_argument('--spacing', type=int, choices=(16,32,48,64), default=16)
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.exporter:
        prepare(args.exporter.resolve(), root)
    if args.player:
        results = {}
        for pose in CAMERAS:
            output = capture(args.player.resolve(), root, pose, args.run_name, args.bounce_samples, args.spacing, args.backend)
            results[pose] = read_pixels(output)
            save(output / 'measurements.json', results[pose])
        reference_values = json.loads((root / 'reference.json').read_text())
        save(root / (args.run_name + '-measurements.json'), dict(measured=results, reference=reference_values))
        verify(results, reference_values)
        print(json.dumps(results, indent=2))
