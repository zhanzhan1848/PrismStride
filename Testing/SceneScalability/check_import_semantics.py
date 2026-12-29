"""T10. Cook matching FBX and glTF panels and check each against authored values.

Pass an output directory to retain two clean Panel.primal projects and the
negative fixtures. Without it, CTest uses a private temporary directory.
"""
import argparse
import base64
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'DynamicGI'))
from player_world_surface import write_panel_project
from surface_material import half_texture


# Author's manifest in metres. Neither the source generators nor the native
# importer read these values. The two files have different native units/axes.
AUTHOR = dict(
    counts=dict(fixtures=1, lights=2, emissiveSurfaces=1),
    environment=dict(ambient=[.03, .04, .05]),
    metersPerUnit=dict(fbx=.01, gltf=1),
    transforms=dict(RigTranslationX=.25, PanelsTranslationX=-.25, PanelsScaleX=-1., LampPosition=[1.,1.,-2.]),
    parts=[dict(firstTriangle=0, triangleCount=2, slot=0),
           dict(firstTriangle=2, triangleCount=2, slot=1)],
    textures=dict(Paint=dict(diffuse=['paint.png','sRGB','RGBA'], normal=['tilt.png','linear','XYZ'],
                             orm=['packed.png','linear','RGB']),
                  Glow=dict(diffuse=['cutout.png','sRGB','RGBA'], emission=['emission.png','sRGB','RGB'])),
    materials=[
        dict(slot=0, name='Paint', baseColor=[.25,.5,.75], normalConvention='DirectX',
             emission=[0,0,0], masked=False, twoSided=False),
        dict(slot=1, name='Glow', baseColor=[1,1,1], normalConvention='OpenGL',
             emission=[1,.5,.25], strength=4, opacity=.75, cutoff=.4, masked=True, twoSided=True)],
    lights=dict(Lamp=dict(type='point', intensity=40, unit='cd', color=[1,.75,.5], range=8),
                Sun=dict(type='directional', intensity=2, unit='lx', color=[.5,.75,1], direction=[0.,0.,-1.])),
    exceptions=[['missing_texture','Panels',0,'missing.png'],
                ['specular_not_orm','Panels',0,'gloss.png'],
                ['unknown_light_unit','Lamp',-1,'']])


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def make_gltf(assets, negative):
    blob, views, accessors = bytearray(), [], []

    def accessor(kind, values, **bounds):
        fmt = 'H' if kind == 'SCALAR' else 'f'
        data = struct.pack('<' + fmt * len(values), *values)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)
        accessors.append(dict(bufferView=len(views)-1, type=kind, componentType=5123 if fmt=='H' else 5126,
                              count=6 if kind=='SCALAR' else 4, **bounds))
        return len(accessors)-1

    indices = accessor('SCALAR', [0,1,2,0,2,3])
    primitives = []
    for slot, (left,right) in enumerate(((-2,-.2),(.2,2))):
        pos = accessor('VEC3', [left,-.8,0, right,-.8,0, right,.8,0, left,.8,0],
                       min=[left,-.8,0], max=[right,.8,0])
        uv = accessor('VEC2', [1,0,0,0,0,1,1,1] if slot else [0,0,1,0,1,1,0,1])
        primitives.append(dict(attributes=dict(POSITION=pos,TEXCOORD_0=uv), indices=indices, material=slot))
    (assets / 'pair.bin').write_bytes(blob)
    images = ['missing.png' if negative else 'paint.png', 'tilt.png',
              'gloss.png' if negative else 'packed.png', 'cutout.png', 'emission.png']
    paint = dict(name='Paint', extras=dict(PrismNormalConvention='DirectX'), normalTexture=dict(index=1),
                 pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),baseColorFactor=[.25,.5,.75,1]))
    point = dict(type='point', intensity=40, color=[1,.75,.5], range=8)
    extensions = ['KHR_lights_punctual', 'KHR_materials_emissive_strength']
    if negative:
        point['extras'] = dict(PrismLightUnit='unknown')
        paint['extensions'] = dict(KHR_materials_specular=dict(specularColorTexture=dict(index=2)))
        extensions.append('KHR_materials_specular')
    else:
        paint['pbrMetallicRoughness']['metallicRoughnessTexture'] = dict(index=2)
        paint['occlusionTexture'] = dict(index=2)
    glow = dict(name='Glow', pbrMetallicRoughness=dict(baseColorTexture=dict(index=3),baseColorFactor=[1,1,1,.75]),
                alphaMode='MASK', alphaCutoff=.4, doubleSided=True, emissiveFactor=[1,.5,.25],
                emissiveTexture=dict(index=4), extensions=dict(KHR_materials_emissive_strength=dict(emissiveStrength=4)))
    lights = [point, dict(type='directional', intensity=2, color=[.5,.75,1])]
    nodes = [dict(name='Rig', translation=[.25,0,0], children=[1]),
             dict(name='Panels', mesh=0, translation=[-.25,0,0], scale=[-1,1,1], extras=dict(PrismFixture=True)),
             dict(name='Lamp', translation=[1,1,-2], extensions=dict(KHR_lights_punctual=dict(light=0))),
             dict(name='Sun', extensions=dict(KHR_lights_punctual=dict(light=1)))]
    save(assets/'panel.gltf', dict(asset=dict(version='2.0'), scene=0, nodes=nodes,
        scenes=[dict(nodes=[0,2,3],extras=dict(PrismAmbient=[.03,.04,.05]))],
        extensionsUsed=extensions, extensions=dict(KHR_lights_punctual=dict(lights=lights)),
        meshes=[dict(name='Pair',primitives=primitives)], materials=[paint,glow],
        images=[dict(uri=name) for name in images], textures=[dict(source=i) for i in range(len(images))],
        buffers=[dict(byteLength=len(blob),uri='pair.bin')], bufferViews=views, accessors=accessors))


def fixture(root, fmt, negative, generator):
    assets = root/'Content/Panel'
    assets.mkdir(parents=True)
    if not negative:
        write_panel_project(root)
        # The model import does not instantiate scene lights. Give the reusable
        # Editor project the authored point light, separate from panel emission.
        path, = (root/'Scenes').glob('*.scene')
        scene = json.loads(path.read_text())
        scene['Entities'].append(dict(EntityGuid='552bc0e2-fabe-4b0a-9580-c5a7029928b2',Name='Lamp',IsEnabled=True,
            Components=[{'$type':'transform','Data':dict(IsEnabled=True,PositionX=1,PositionY=1,PositionZ=-2)},
                        {'$type':'light','Data':dict(IsEnabled=True,LightType=1,Intensity=40,Range=8,
                                                    ColorR=1,ColorG=.75,ColorB=.5,Photometric=True)}]))
        save(path,scene)
    for name, color in [('paint',(25,165,245,255)),('tilt',(160,185,235,255)),('packed',(230,112,30,255)),
                        ('emission',(255,200,150,255)),('gloss',(50,120,190,255))]:
        half_texture(assets/(name+'.png'),color,color)
    half_texture(assets/'cutout.png',(255,75,10,255),(255,75,10,0))
    source = assets/f'panel.{fmt}'
    if fmt == 'fbx':
        subprocess.run([generator,'--write-material-fixture',source,'negative' if negative else 'clean'],check=True)
    else:
        make_gltf(assets, negative)
    return source


def expect(value, reference, field):
    if isinstance(reference, dict):
        for k,v in reference.items():
            expect(value[k], v, f'{field}.{k}')
        return
    if isinstance(reference, list) and len(value) == len(reference):
        for i,v in enumerate(reference):
            expect(value[i], v, f'{field}[{i}]')
        return
    if isinstance(reference, float):
        if math.isclose(value, reference, abs_tol=1e-5):
            return
    elif value == reference:
        return
    raise ValueError(f'{field} expected {reference!r}, got {value!r}')


def gltf_material_key(name):
    """Legacy cooked glTF keys are MurmurHash3 x86-32 of the UTF-8 source name."""
    mask = 0xffffffff
    def rotate(value, bits):
        return ((value << bits) | (value >> (32 - bits))) & mask

    data, key = name.encode('utf-8'), 123
    for offset in range(0, len(data), 4):
        chunk = data[offset:offset+4]
        word = int.from_bytes(chunk, 'little') * 0xcc9e2d51 & mask
        key ^= rotate(word, 15) * 0x1b873593 & mask
        if len(chunk) == 4:
            key = (rotate(key, 13) * 5 + 0xe6546b64) & mask
    key ^= len(data)
    key = (key ^ (key >> 16)) * 0x85ebca6b & mask
    key = (key ^ (key >> 13)) * 0xc2b2ae35 & mask
    return key ^ (key >> 16)


def verify(source, negative):
    data = json.loads(source.with_suffix('.model.json').read_text(encoding='utf-8'))
    scene = data['scene']
    fmt = source.suffix[1:]
    expect(scene, dict(version=1, smatVersion=2, format=fmt, metersPerUnit=AUTHOR['metersPerUnit'][fmt],
                       environment=AUTHOR['environment'], counts=AUTHOR['counts'], manualRepairs=[]), 'scene')
    nodes = scene['nodes']
    names = [n['name'] for n in nodes]
    expect(sorted(names), ['Lamp','Panels','Rig','Sun'], 'hierarchy')
    rig, panels = nodes[names.index('Rig')], nodes[names.index('Panels')]
    identity = [1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.]
    rig_at, local, world = identity.copy(), identity.copy(), identity.copy()
    transforms = AUTHOR['transforms']
    rig_at[12], local[12] = transforms['RigTranslationX'], transforms['PanelsTranslationX']
    local[0] = world[0] = transforms['PanelsScaleX']
    expect(rig, dict(parent=-1,local=rig_at,world=rig_at), 'Rig')
    expect(panels,dict(parent=names.index('Rig'), local=local, world=world, fixture=True, parts=AUTHOR['parts']), 'Panels')
    expect(nodes[names.index('Lamp')]['world'][12:15], transforms['LampPosition'], 'Lamp.position')
    expect(scene['materials'], AUTHOR['materials'], 'material')
    diffuse = 'missing.png' if negative else 'paint.png'
    orm = '' if negative else 'packed.png'
    # These legacy rows and submeshes are decoded from the actual cooked bytes.
    expect(data['materials'], [dict(name='Paint',diffuse=diffuse,normal='tilt.png',orm=orm),
                               dict(name='Glow',diffuse='cutout.png',normal='',orm='')], 'cooked.materials')
    keys = [gltf_material_key(m['name']) if fmt=='gltf' else m['slot'] for m in AUTHOR['materials']]
    parts = [(m['material_index'],m['index_count']) for m in data['submeshes'] if m['lod_id']==0]
    expect(parts, [(keys[p['slot']], 3*p['triangleCount']) for p in AUTHOR['parts']], 'cooked.lod0')
    paint = dict(AUTHOR['textures']['Paint'])
    if negative:
        del paint['orm']
        paint['diffuse'] = ('missing.png','sRGB','RGBA')
        paint['specular'] = ('gloss.png','sRGB','RGB')
    for material,expected in zip(scene['materials'], (paint, AUTHOR['textures']['Glow'])):
        textures = material['textures']
        expect(sorted(t['role'] for t in textures),sorted(expected),material['name']+'.roles')
        for t in textures:
            uri,space,channels = expected[t['role']]
            expect(t,dict(uri=uri,colorSpace=space,channels=channels,uv=0,embedded=False),material['name']+'.'+t['role'])
    lights = {names[t['node']]: t for t in scene['lights']}
    for name, values in AUTHOR['lights'].items():
        expected = dict(values)
        if negative and name=='Lamp':
            expected['unit'] = 'unknown'
        expect(lights[name], expected, name)
    issues = scene['diagnostics']
    for item in issues:
        if not item['reason'].strip() or not item['repair'].strip() or item['node'] < 0:
            raise ValueError(f'Unattributed issue {item}')
    found = [[x['code'], names[x['node']], x['slot'], x['uri']] for x in issues]
    expect(sorted(found),sorted(AUTHOR['exceptions']) if negative else [],'diagnostics')
    return dict(format=fmt,source=source.name,parts=parts,counts=scene['counts'],diagnostics=issues), scene['manualRepairs']


def check_failed_extraction(cook, source):
    # A file in place of the extraction directory fails without relying on permissions.
    with tempfile.TemporaryDirectory() as temp:
        folder = shutil.copytree(source.parent, Path(temp)/'Panel')
        model = folder/source.name
        data = json.loads(model.read_text(encoding='utf-8'))
        png = base64.b64encode((folder/'paint.png').read_bytes()).decode('ascii')
        data['images'][0]['uri'] = 'data:image/png;base64,' + png
        save(model, data)
        (folder/'panel_extracted').touch()
        mesh = model.with_suffix('.mesh')
        old = {p: p.read_bytes() for p in (mesh, model.with_suffix('.model.json'))}
        published = cook(os.fsencode(model), os.fsencode(mesh), 178., 1, 1, 0, 0, 0, 1)
        if published or any(p.read_bytes() != before for p, before in old.items()):
            raise ValueError('Failed embedded image extraction must preserve the previous model')


def run(library, generator, root):
    if os.name=='nt':
        dll_path = os.add_dll_directory(str(library.parent))
    cook = ctypes.CDLL(str(library)).CookMeshWithSettings
    cook.argtypes = [ctypes.c_char_p,ctypes.c_char_p,ctypes.c_float] + [ctypes.c_uint8]*6
    cook.restype = ctypes.c_uint32
    save(root/'author.json', AUTHOR)
    results, manual = {}, []
    for variant in ('clean','negative'):
        for fmt in ('gltf','fbx'):
            name = fmt+'-'+variant
            source = fixture(root/name, fmt, variant=='negative', generator)
            output = source.with_suffix('.mesh')
            if not cook(os.fsencode(source),os.fsencode(output),178.,1,1,0,0,0,1):
                raise ValueError(f'CookMeshWithSettings failed for {source}')
            results[name], repairs = verify(source,variant=='negative')
            manual.extend(repairs)
            print(name,results[name]['parts'],[d['code'] for d in results[name]['diagnostics']],flush=True)
            if name == 'gltf-clean':
                check_failed_extraction(cook, source)
    save(root/'automatic.json',results)
    save(root/'manual-repairs.json',manual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library',type=Path)
    parser.add_argument('generator',type=Path,help='TestFbxSkeletalImporter executable')
    parser.add_argument('output',type=Path,nargs='?')
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True,exist_ok=True)
        run(args.library.resolve(),args.generator.resolve(),args.output.resolve())
    else:
        with tempfile.TemporaryDirectory() as directory:
            run(args.library.resolve(),args.generator.resolve(),Path(directory))
