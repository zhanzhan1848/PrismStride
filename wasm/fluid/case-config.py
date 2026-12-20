"""Bake gallery inputs from the same .fluid files accepted by the native workbench."""
import json
import math
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
cases = root / 'Testing/Fluid/cases'
water = json.loads((cases / 'water-release.fluid').read_text())
# The authored style in each .fluid recipe selects the same native scene as the desktop Player.
smoke_files = (('mushroom', 'explosion'), ('trailBurst', 'explosion-trails'), ('clusterBloom', 'explosion-cluster'))
smokes = {key: json.loads((cases / f'{name}.fluid').read_text()) for key, name in smoke_files}
if (water['preset'], water['liquidSeedLayout'], water.get('obstacle', False)) != ('pour', 'drop-impact', False):
    raise ValueError('The water gallery expects the native drop-impact case with an unobstructed basin')
for case in (water, *smokes.values()):
    if case['schemaVersion'] != 1 or case['fps'] != 30 or case.get('upAxis','Y') != 'Y' or case.get('metersPerUnit',1) != 1:
        raise ValueError('Gallery source must be a 30 Hz, Y-up SI version 1 case')
fields = {key: water[key] for key in (
    'liquidBasinHalfWidthMeters', 'liquidPoolRadiusMeters', 'liquidPoolDepthMeters',
    'liquidDropRadiusMeters', 'liquidInitialVelocityMetersPerSecond', 'liquidImpactSpeedMetersPerSecond',
    'liquidParticleSpacingMeters', 'liquidSurfaceCellSizeMeters', 'liquidSurfaceSupportRadiusMeters',
    'liquidSurfaceIsoValue')}
lines = ['#pragma once', 'namespace reference_case {']
for key,value in fields.items():
    if not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError(f'{key} must be finite')
    lines.append(f'inline constexpr float {key} = {float(value)!r}f;')
lines.append('struct SmokeCase { const char* style; unsigned seed; float extinction; };')
for key, smoke in smokes.items():
    style = smoke.get('smokeStyle', 'mushroom')
    extinction = smoke['smokeExtinctionM2PerKg']
    if type(style) is not str or smoke['preset'] != 'explosion' or smoke.get('solverBackend', 'cpu') != 'cpu':
        raise ValueError(f'{key} must select a supported native volume style')
    if type(extinction) not in (int, float) or not math.isfinite(extinction) or extinction < 0:
        raise ValueError(f'{key} smokeExtinctionM2PerKg must be finite and nonnegative')
    seed = 'prism::fluid::SmokeVolumeField::Config{}.seed'
    if 'smokeSeed' in smoke:
        if type(smoke['smokeSeed']) is not int or not 0 <= smoke['smokeSeed'] <= 0xffffffff:
            raise ValueError(f'{key} smokeSeed must be a uint32')
        seed = f"{smoke['smokeSeed']}u"
    lines.append(f'inline constexpr SmokeCase {key}{{{json.dumps(style)}, {seed}, {float(extinction)!r}f}};')
lines.append('}')
Path(sys.argv[1]).write_text('\n'.join(lines)+'\n')
