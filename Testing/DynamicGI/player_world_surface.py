"""Cook a half-emitting panel and inspect the normal Vulkan Player's material output."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import struct
import zlib
import uuid

from player_world_lights import rgba
from surface_material import half_texture
from two_room import write_geometry


def check_albedo_upload(player, root, backend='vulkan'):
    colors = {}
    for name, color in (('red', (255, 20, 20, 255)), ('blue', (20, 20, 255, 255))):
        # Imported TEXR stores each subresource stride in the compressed payload.
        tile = struct.pack('<4I', 16, 16, 64, 1024) + bytes(color) * 256
        compressed = zlib.compress(tile)
        header = struct.pack('<4sII7I6II', b'TEXR', 1, 0, 1, 2, 1, 0, 0, 0, 0,
                             16, 16, 1, 0, 1, 28, len(compressed))
        (root / (name + '.texture')).write_bytes(header + compressed)
        scene = root / (name + '.primalrun')
        # The visible object is registered after the atlas would be full if
        # each mesh reserved its own layer for these two immutable textures.
        hidden = ''.join(f'entity\nname "Shared {i}"\npos {30+i} 0 0\nbuiltin box\n'
                         f'tex 0 "{name}.texture"\nend\n' for i in range(17))
        scene.write_text(f'''# primal-runtime-scene v2
entity
name "Camera"
pos 0 0 -5
camera 0 52 0.1 80 1
end
{hidden}entity
name "Textured box"
builtin box
tex 0 "{name}.texture"
end
entity
name "Lamp"
pos 0 0 -2.5
light 1 1000 1 1 1 8 0 0 1 v2_rad_half 0 1
end
''')
        log = root / (name + '.log')
        with log.open('w') as output:
            subprocess.run([player, '--backend', backend, '--debug', '--world-gi', '--offscreen',
                            '--scene', scene, '--fixed', '--width', '128', '--height', '96',
                            '--record', root/name, '--record-frames', '2', '--record-every', '4'],
                           env=dict(os.environ, PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0'),
                           stdout=output, stderr=subprocess.STDOUT, check=True, timeout=120)
        message = log.read_text(errors='replace')
        if backend == 'vulkan':
            if ('validation layers enabled' not in message or '[Vulkan validation] ERROR:' in message or
                    'material slots exhausted' in message):
                raise ValueError('Texture upload failed validation: ' + str(log))
        else:
            if f'[player] active RHI backend={backend}' not in message or 'material slots exhausted' in message:
                raise ValueError(f'{backend} texture upload failed: ' + str(log))
        pixels = rgba(root/name/'frame_0001.png')
        center = 4 * (48 * 128 + 64)
        colors[name] = list(pixels[center:center+3])
    red, blue = colors['red'], colors['blue']
    if red[0] <= red[2] + 20 or blue[2] <= blue[0] + 20:
        raise ValueError(f'Unexpected albedo at fixed receiver: {colors}')
    return colors


def write_panel_project(project):
    assets = project / 'Content/Panel'
    def save(path, value):
        path.write_text(json.dumps(value,indent=2))
    def guid(name):
        return str(uuid.uuid5(uuid.NAMESPACE_URL,'primal:world-surface/'+name))
    def entity(name, components):
        return dict(EntityGuid=guid(name),Name=name,IsEnabled=True,Components=components)
    def component(kind, **data):
        return {'$type':kind,'Data':dict(IsEnabled=True,**data)}
    scene_id=guid('scene')
    (project/'Scenes').mkdir(exist_ok=True)
    save(project/'Panel.primal',dict(SchemaVersion=2,ProjectGuid=guid('project'),Name='Panel',
         BuildConfig='Debug',DefaultScene=scene_id,Scenes=[scene_id]))
    save(assets/'panel.model.json',{})
    save(assets/'panel.model.json.meta',dict(MetaVersion=1,Guid=guid('mesh'),Importer='model',Settings={}))
    save(project/'Scenes'/f'{scene_id}.scene',{'SchemaVersion':2,'$id':scene_id,'Name':'Panel',
         'Environment':{'MainCameraEntityGuid':guid('camera')},'Entities':[
             entity('camera',[component('transform',PositionZ=-5),
                             component('camera',ProjectionType=0,FieldOfView=52,NearZ=.1,FarZ=80,IsMain=True)]),
             entity('panel',[component('transform'),component('meshRenderer',MeshGuid=guid('mesh'))])]})


def write_panel_geometry(assets):
    assets.mkdir(parents=True, exist_ok=True)
    asset_file = assets / 'rooms.gltf'
    # One model entity, two LOD0 primitives, two independent material records.
    # Both cook with their normal lower-detail chains.
    write_geometry(assets, [('left', (-1.35,-.65,-.05), (-.15,.65,.05), 'red'),
                            ('right', (.15,-.65,-.05), (1.35,.65,.05), 'black')], 'red')
    pair = json.loads(asset_file.read_text())
    pair['extensionsUsed'] = ['KHR_materials_emissive_strength']
    for material, color in ((pair['materials'][0], [1,0,0]), (pair['materials'][2], [0,0,1])):
        material.update(emissiveFactor=color, doubleSided=True,
                        extensions={'KHR_materials_emissive_strength': {'emissiveStrength':8}})
    asset_file.write_text(json.dumps(pair))


def cook_panel_pair(cooker, project, log_path):
    assets = project / 'Content/Panel'
    write_panel_geometry(assets)
    with log_path.open('w') as log:
        subprocess.run([cooker,'--pipeline','rooms.gltf','panel.mesh','--no-lod','--no-remesh','--gi-data'],
                       cwd=assets,stdout=log,stderr=subprocess.STDOUT,check=True)
    write_panel_project(project)
    return project / 'Panel.primal'


def run(player, cooker, exporter, root, backend='vulkan'):
    project = root / 'source-project'
    assets = project / 'Content/Panel'
    assets.mkdir(parents=True, exist_ok=True)
    write_geometry(assets, [('panel', (-1.5,-1,-.05), (1.5,1,.05), 'black')], 'red')
    asset_file = assets / 'rooms.gltf'
    doc = json.loads(asset_file.read_text())
    half_texture(assets / 'emission.png', (0,0,0,255), (255,255,255,255))
    doc['images'].append({'uri':'emission.png'})
    doc['textures'].append({'source':len(doc['images'])-1})
    doc['extensionsUsed'] = ['KHR_materials_emissive_strength']
    doc['materials'][2].update(emissiveTexture={'index':len(doc['textures'])-1},
        alphaMode='MASK', alphaCutoff=.5, doubleSided=True, emissiveFactor=[1,.5,.25],
        extensions={'KHR_materials_emissive_strength':{'emissiveStrength':8}})
    asset_file.write_text(json.dumps(doc))
    with (root/'cook.log').open('w') as log:
        subprocess.run([cooker,'--pipeline','rooms.gltf','panel.mesh','--no-lod','--no-remesh','--gi-data'],
                       cwd=assets,stdout=log,stderr=subprocess.STDOUT,check=True)
    write_panel_project(project)
    packages={}
    for side in ('original','reversed'):
        if side == 'reversed':
            half_texture(assets / 'emission.png', (255,255,255,255), (0,0,0,255))
        portable=root/side
        with (root/(side+'-export.log')).open('w') as log:
            subprocess.run([exporter,project/'Panel.primal','--export-world',portable],stdout=log,stderr=subprocess.STDOUT,
                           check=True,timeout=120)
        scene,=portable.glob('data/*/*.primalrun')
        bundle=scene.parent
        mesh_name=next(row.split('"')[1] for row in scene.read_text().splitlines() if row.startswith('mesh '))
        if not (bundle/mesh_name).is_file() or len(list((bundle/'_assets/world-surfaces').glob('*.png'))) < 2:
            raise ValueError('Portable world lacks the cooked mesh, emission image or alpha-mask dependency')
        packages[side]=portable/'project.primalworld'
    cook_panel_pair(cooker, project, root/'parts-cook.log')
    with (root/'parts-export.log').open('w') as log:
        subprocess.run([exporter,project/'Panel.primal','--export-world',root/'parts'],
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    # Move the entire source away before launch so a source or working-directory fallback fails.
    project.rename(root/'unavailable-source')
    report={}
    for side,world in packages.items():
        for mode in ('world_emission','final'):
            env = dict(os.environ, PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0')
            if mode != 'final':
                env['PRIMAL_LIGHTING_DEBUG'] = mode
            else:
                env.pop('PRIMAL_LIGHTING_DEBUG', None)
            run_name=side+'-'+mode
            log_path=root/(run_name+'.log')
            with log_path.open('w') as log:
                subprocess.run([player,'--backend',backend,'--world-gi','--debug','--offscreen','--world',world,
                                '--width','128','--height','96','--fixed','--record',root/run_name,
                                '--record-frames','2','--record-every','4'],env=env,stdout=log,stderr=subprocess.STDOUT,
                               check=True,timeout=120)
            log=log_path.read_text(errors='replace')
            expected_shader = 'shader=GPUDrivenDraw' if backend == 'metal' else 'shader=GPUDrivenDrawWorldSurface.frag'
            if backend == 'vulkan':
                if (expected_shader not in log or 'validation layers enabled' not in log or
                    '[Vulkan validation] ERROR:' in log):
                    raise ValueError('Expected the product surface material pipeline and a clean capture: '+str(log_path))
            else:
                if expected_shader not in log or f'[player] active RHI backend={backend}' not in log:
                    raise ValueError(f'Expected the {backend} surface material pipeline: '+str(log_path))
            pixels=rgba(root/run_name/'frame_0001.png')
            # The panel's front face maps U vertically. Both samples lie well inside it.
            colors=[]
            for y in (38,58):
                i=4*(128*y+64)
                colors.append(list(pixels[i:i+3]))
            report[run_name]=dict(top=colors[0],bottom=colors[1])
    for mode in ('world_emission','final'):
        original,reversed_=report['original-'+mode],report['reversed-'+mode]
        # Each pixel must change when only the texture halves exchange places.
        delta_top=original['top'][0]-reversed_['top'][0]
        delta_bottom=original['bottom'][0]-reversed_['bottom'][0]
        report[mode]=dict(red_delta=[delta_top,delta_bottom],passed=delta_top*delta_bottom<0 and
                          min(abs(delta_top),abs(delta_bottom))>20)
    with (root/'parts.log').open('w') as log:
        subprocess.run([player, '--backend', backend, '--debug', '--world-gi', '--fixed', '--offscreen',
                        '--world', root/'parts/project.primalworld', '--width', '128', '--height', '96',
                        '--record', root/'parts-final', '--record-frames', '2', '--record-every', '4'],
                       env=dict(os.environ, PRIMAL_TONE_ADAPT='0', PRIMAL_TONE_EV='0'),
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    partlog = (root/'parts.log').read_text(errors='replace')
    if backend == 'vulkan' and ('validation layers enabled' not in partlog or '[Vulkan validation] ERROR:' in partlog):
        raise ValueError('Multi-material Player validation failed: ' + str(root/'parts.log'))
    if backend != 'vulkan' and f'[player] active RHI backend={backend}' not in partlog:
        raise ValueError(f'Multi-material {backend} backend failed: ' + str(root/'parts.log'))
    texels = rgba(root/'parts-final/frame_0001.png')
    def sample(x):
        offset = 4 * (48 * 128 + x)
        return list(texels[offset:offset+3])
    pair_colors = [sample(49), sample(79)]
    report['model_parts'] = pair_colors
    left, right = pair_colors
    if (left[0] <= left[2] + 30 or right[2] <= right[0] + 30 or
        '[SnapshotRebind] instances=2 ' not in partlog):
        raise ValueError(f'Expected independent red and blue model primitives: {pair_colors}')
    report['imported_albedo'] = check_albedo_upload(player, root, backend)
    (root/'surface-result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    return all(report[mode]['passed'] for mode in ('world_emission','final'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('player','cooker','exporter','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--backend', choices=('vulkan', 'metal', 'd3d12'), default='vulkan')
    args=p.parse_args()
    raise SystemExit(0 if run(args.player.resolve(),args.cooker.resolve(),args.exporter.resolve(),args.output.resolve(),args.backend) else 1)
