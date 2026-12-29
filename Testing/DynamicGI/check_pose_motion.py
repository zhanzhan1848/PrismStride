"""A4 fixed-root pose. One 2 s cycle, captured at 30-step intervals."""
from pathlib import Path
import argparse
import csv
import json
import math
import re
import shutil
import struct
import subprocess
import sys

repo = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(repo / 'Testing' / p) for p in ('SceneScalability', 'DynamicGI')]
sys.path.insert(0, str(repo / 'Tools/LumenCompare'))
from check_dispatch_limit import entity
from check_player_window import fixture_env, clear_capture_env, rgba
from check_material_layers import texture
from report import raw_bytes

frames = (1, 31, 61, 91, 121)
size = (480, 320)
fixture = repo / 'Testing/CharacterAnimation/fixtures'


def record():
    out.mkdir(parents=True)
    for ext in ('mesh', 'skel', 'anims'):
        shutil.copyfile(fixture/f'bar.{ext}', out/f'bar.{ext}')
    texture(out/'orange.texture', (246, 75, 8))
    texture(out/'marker.texture', (15, 105, 248))
    texture(out/'ground.texture', (145, 148, 153))
    scene = '# primal-runtime-scene v2\nscene "Fixed root"\n'
    scene += entity('camera', '0.82 0.43 -3.35', 'camera 0 44 0.05 60 1')
    scene += entity('key', '-0.2 2.1 -2', 'light 1 420 1 1 1 9 0 0 1 v2_rad_half 1 1')
    scene += entity('fill', '1.4 1.2 2.2', 'light 1 190 1 1 1 9 0 0 1 v2_rad_half 0 1')
    scene += entity('floor', '0.8 -0.27 0', 'scl 7 0.16 5\nbuiltin box\ntex 0 "ground.texture"')
    scene += entity('marker', '-0.46 0.04 0', 'scl 0.28 0.46 0.28\nbuiltin box\ntex 0 "marker.texture"')
    scene += entity('bar', '0 0 0', 'mesh "bar.mesh"\ntex 0 "orange.texture"\n'
                    'animation "bar.skel" "bar.anims" 0 1 1')
    (out/'bar.primalrun').write_text(scene)
    world = out/'project.primalworld'
    world.write_text('# primal-runtime-world v1\nproject pose\nentry test\nscene test "bar.primalrun"\n')
    env = fixture_env(False)
    clear_capture_env(env)
    env.update(DYLD_LIBRARY_PATH=str(player.parent), PRIMAL_REPO_ROOT=str(repo),
               PRIMAL_SHADER_ROOT=str(repo if api == 'metal' else player.parent),
               PRIMAL_CPU_STALL_AUDIT='1', PRIMAL_SC_PATCH_TRANSFORMS='1',
               PRIMAL_SC_SPARSE_UPLOAD='1', PRIMAL_SC_REFIT_TLAS='1',
               PRIMAL_SC_INCLUDE_FALLBACK_CARDS='1', PRIMAL_SC_RETAIN_STATIC_SURFACES='1',
               PRIMAL_SC_GEOMETRY_CACHE_DIR=str(out/'cache'),
               LUMEN_COMPARE_DIR=str(out/'draw'), LUMEN_COMPARE_PASSES='GI.GBuffer,Nanite.Visibility',
               LUMEN_COMPARE_CULL_STAGES='1',
               LUMEN_COMPARE_FRAMES=','.join(map(str,frames)), LUMEN_COMPARE_STAGING_MIB='48')
    cmd = [player,'--backend',api,'--world',world,'--world-gi','--debug',
           '--offscreen','--fixed','--width',str(size[0]),'--height',str(size[1]),
           '--dryrun',str(frames[-1]),'--animation-trace',out/'pose.csv','--clock-trace',out/'clock.csv',
           '--record',out/'final','--record-frames',str(len(frames)),'--record-every','30',
           '--save-dir',out/'saves']
    with (out/'player.log').open('wb') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=out, env=env, timeout=180, check=True)


def mask(frame, png):
    root = out/f'draw/frame-{frame}'
    meta = json.loads((root/'capture.json').read_text())
    assert meta['complete'] and meta['completion_checked'] and meta['ordinal']==frame and meta['engine_frame']==frame-1
    def read(stage, key):
        r, = [r for r in meta['resources'] if (r['pass'], r['name']) == (stage,key)]
        data = raw_bytes(out/'draw', root/r['file'])
        assert r['status']=='captured' and len(data)==r['bytes']
        return r, data
    _, rows = read('GI.GBuffer', 'draw-instances')
    _, clusters = read('GI.GBuffer', 'draw-cluster-map')
    info, vis = read('Nanite.Visibility', 'packed')
    w,h = info['width'], info['height']
    roots = [struct.unpack_from('<16f', rows, j) for j in range(0, len(rows), 192)]
    index, = [i for i,row in enumerate(roots) if row[12:15]==(0.,0.,0.)]
    marker, = [i for i,row in enumerate(roots) if abs(row[12]+.46)<.001]
    owners = memoryview(clusters).cast('I')[1::4]
    assert len(vis)==w*h*4
    covered = {index:[], marker:[]}
    for p,key in enumerate(memoryview(vis).cast('I')):
        if key and (owner:=owners[key>>8]) in covered:
            covered[owner].append((p%w,p//w))
    pixels = rgba(png,size)
    def bounds(i):
        pts = covered[i]
        assert pts, (frame,'object invisible',i)
        x,y = zip(*pts)
        sample = []
        for u,v in pts:
            k = ((v*size[1]//h)*size[0] + u*size[0]//w)*4
            sample.append(max(pixels[k:k+3]))
        return dict(pixels=len(x), box=[min(x),min(y),max(x),max(y)], peak=max(sample))
    return dict(frame=frame, root=roots[index], bar=bounds(index), marker=bounds(marker))


def verify():
    log = (out/'player.log').read_text(errors='replace')
    assert '[player] clean exit' in log and f'active RHI backend={api}' in log
    assert 'scene_complete=false' not in log
    assert 'VUID-' not in log and 'MTLCommandBufferError' not in log
    clock = list(csv.DictReader((out/'clock.csv').open()))
    trace = (out/'pose.csv').read_text().splitlines()[1:]
    assert len(clock)==len(trace)==frames[-1] and all(c['render_ok']=='1' and c['step_count']=='1' for c in clock)
    errors=[]
    for line in trace:
        parts=line.split(',')
        t,x,y,z,dx,dy,dz=[struct.unpack('<f', struct.pack('<I',int(p,16)))[0] for p in parts[1:-1]]
        assert parts[-1]=='2' and (x,y,z)==(0.,0.,0.)
        a=(1-abs(1-t%2))*math.pi/2
        errors.extend([abs(dx-math.cos(a)+1),abs(dy-math.sin(a)),abs(dz)])
    assert max(errors)<1e-5, max(errors)
    uploads=[{k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
             for line in re.findall(r'\[SC_BVH_UPLOAD\] ([^\n]+)',log)]
    audits=[json.JSONDecoder().raw_decode(row)[0] for row in re.findall(r'\[CPU_STALL_AUDIT\] (\{[^\n]+)',log)]
    assert len(audits)==frames[-1] and all(a['submit_ok'] and a['frame_complete'] for a in audits)
    (out/'uploads.json').write_text(json.dumps(uploads,indent=2))
    masks=[mask(f,out/f'final/frame_{i:04}.png') for i,f in enumerate(frames)]
    warm=uploads[9:]
    summary=dict(frames=len(clock), max_tip_error=max(errors), uploads=len(uploads),
                 steady_static_bytes=sum(u['blas']+u['triangles'] for u in warm),
                 pose_ranges=sorted({(u['pose_blas'],u['pose_triangles']) for u in warm}),
                 mesh_epochs=sorted({u['mesh_epoch'] for u in warm}), captures=masks)
    (out/'result.json').write_text(json.dumps(summary,indent=2))
    print(api, len(uploads),summary['steady_static_bytes'],summary['pose_ranges'],[r['bar'] for r in masks],flush=True)
    assert len(uploads)==len(clock) and len(summary['mesh_epochs'])==1 and summary['steady_static_bytes']==0
    assert all(u['pose_blas']>0 and u['pose_triangles']>0 for u in warm)
    assert all(r['root']==masks[0]['root'] and r['bar']['peak']>0 for r in masks)
    # A horizontal bar becomes V-shaped and rises a metre before returning.
    heights=[r['bar']['box'][3]-r['bar']['box'][1] for r in masks]
    assert heights[2]>2*max(heights[0],heights[-1]), heights


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run this test with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--player', type=Path, required=True)
    parser.add_argument('--backend', choices=('metal', 'vulkan'), required=True)
    parser.add_argument('--out', type=Path, required=True, help='Fresh capture directory')
    args = parser.parse_args()
    player, api, out = args.player.resolve(), args.backend, args.out.resolve()
    record()
    verify()
