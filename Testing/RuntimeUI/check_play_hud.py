#!/usr/bin/env python3
"""Verify native Play HUD pointer routing and isolation from the Designer document."""

import argparse
import ctypes as c
import json
import os
import shutil
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def check_menu_labels(pixels, labels):
    # 保存 and 继续 have the same font and layout. Missing glyphs produce
    # identical boxes, even when the buttons and their icons are correct.
    def strokes(left, top, width, height):
        return {(x, y) for y in range(height) for x in range(width)
                if min(pixels.getpixel((left + x, top + y))) > 160}

    save, resume = (strokes(*rect) for rect in labels)
    difference = len(save ^ resume)
    assert save and resume and difference > len(save | resume) * .1, "Missing or indistinguishable 保存 / 继续"
    return difference


def check_gpu_overlay(lib, backend, output, hud, rules, labels):
    from PIL import Image

    width, height = 320, 240
    platform = {"d3d12": 1, "vulkan": 2, "metal": 3}[backend]
    output.mkdir(parents=True, exist_ok=True)
    assert lib.InitializeEngine(platform, 0) and lib.GetEngineRHIPlatform() == platform
    lib.SetPipelineViewportSize(width, height)
    assert lib.CreateEditorRenderPipeline(lib.GetEngineDeviceHandle())
    camera = lib.CreateEntity(0, 1, -3)
    slot = lib.CreateCamera(camera, 48 / 180, width / height, .05, 100)
    assert slot != 0xffffffff and lib.AddEntityCamera(camera, 0, .837758, width / height, .05, 100, None)
    target = lib.CreateRenderTarget(width, height, 1)  # RGBA16F, as in EngineViewport3D.
    assert target
    player = lib.CreateEntity(0, 0, 0)
    assert lib.ScriptCreateForEntity(player, rules, None, None, 0) != 0xffffffff
    row = {}
    try:
        for stage, casts in (("baseline", 0), ("full", 0), ("spent", 2), ("menu", 0), ("empty", 3), ("stopped", 0)):
            if stage == "full":
                assert lib.UiPlayLoadDocumentFile(hud)
            active = stage in ("full", "spent", "menu", "empty")
            if stage == "stopped":
                lib.UiPlayUnloadDocument()
            if active:
                lib.UiPlaySetBinding(b"player.menuVisible", b"true" if stage == "menu" else b"false")
                lib.UiPlayLayout(width, height, 1)
                clicked = c.create_string_buffer(32)
                for _ in range(casts):
                    assert lib.UiPlayProcessPointer(267, 24, 1, clicked, len(clicked)) and not clicked.value
                    assert lib.UiPlayProcessPointer(267, 24, 2, clicked, len(clicked)) and clicked.value == b"castLight"
                    lib.ScriptEmitEntityEvent(b"play.lightCreated", player)
                    lib.PipelineTick(1 / 60)
                value = c.create_string_buffer(32)
                assert lib.ScriptStateTryGetPath(f"entities.{player}.mana".encode(), value, len(value))
                assert int(value.value) == {"full": 100, "spent": 60, "menu": 60, "empty": 0}[stage]
                lib.UiPlaySetBinding(b"player.mana", value.value)
                lib.UiPlaySetBinding(b"player.manaText", "蓝量 ".encode() + value.value)
                # A higher-DPI layout must keep its own raster size when the
                # camera renders into a smaller target on the first draw.
                scale = 2 if stage == "spent" else 1
                lib.UiPlayLayout(width * scale, height * scale, scale)

            for preset in range(4):
                lib.PipelineApplyModePreset(preset)
                lib.PipelineSetEditorMode(int(preset == 0))
                if active:
                    assert lib.UiPlayPushOverlay()
                # Forward must consume a newly pushed HUD in the very first draw.
                for _ in range(1 if preset == 0 else 2):
                    assert lib.PipelineRenderFrameForSceneCamera(target, slot, 0xffffffff, camera)
                lib.FlushGPU()
                path = output / f"preset-{preset}-{stage}.png"
                assert lib.SaveRenderTargetAsPng(target, str(path).encode())
                with Image.open(path) as frame:
                    pixels = frame.convert("RGB")
                    filled = sum(max(abs(a-b) for a, b in zip(pixels.getpixel((x, 33)), (85, 233, 249))) <= 2
                                 for x in range(45, 118))
                    # The white centre is outlined in dark ink for bright skies.
                    # Compare both parts to the same frame outside the 22 px reticle.
                    crosshair = pixels.getpixel((width // 2, height // 2))
                    outline = pixels.getpixel((width // 2 + 1, height // 2))
                    background = pixels.getpixel((width // 2 + 14, height // 2))
                    # This fixture's lit sky must survive behind the overlay. A
                    # missing world shader can leave just the HUD on black.
                    if preset == 3:
                        assert max(background) > 0, (backend, stage, "missing lit HUD background")
                    contrast = max(abs(a - b) for ink in (crosshair, outline) for a, b in zip(ink, background))
                    row.setdefault(str(preset), {})[stage] = {
                        "barPixels": filled, "crosshairRGB": crosshair, "outlineRGB": outline, "backgroundRGB": background,
                    }
                    if stage == "menu":
                        row[str(preset)][stage]["labelPixelDifference"] = check_menu_labels(pixels, labels)
                    if active:
                        # Both store controls have a cyan icon over their own button.
                        for left in (180, 248):
                            icon = pixels.crop((left + 6, 54, left + 22, 71))
                            cyan = sum(g > 190 and b > 210 and r < 150 for r, g, b in icon.getdata())
                            assert (cyan > 15) == (stage == "menu"), (stage, cyan)
                        assert min(crosshair) > 200 and min(crosshair) - max(outline) > 100 and contrast > 100, (
                            backend, preset, stage, crosshair, outline, background)
                    else:
                        assert contrast <= 4, (backend, preset, stage, crosshair, outline, background)
                    if stage == "full":
                        assert filled == 65, (backend, preset, stage, filled)
                    elif stage in ("spent", "menu"):
                        assert 37 <= filled <= 41, (backend, preset, stage, filled)
                    else:
                        assert filled == 0, (backend, preset, stage, filled)
        (output / "summary.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    finally:
        lib.UiPlayUnloadDocument()
        lib.ScriptEndPlaySession()
        lib.DestroyStandardRenderPipeline()
        lib.DestroyRenderTarget(target)
        lib.RemoveCamera(slot)
        lib.DestroyEntity(camera)
        lib.DestroyEntity(player)
        lib.ShutdownEngine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--backend", choices=("metal", "vulkan", "d3d12"))
    parser.add_argument("--output", type=Path, help="Directory for native GPU HUD readbacks")
    args = parser.parse_args()
    if bool(args.backend) != bool(args.output):
        parser.error("--backend and --output must be supplied together")
    engine_path = args.engine.resolve()
    lib = c.CDLL(str(engine_path))
    U, F = c.c_uint32, c.c_float
    signatures = {
        "UiLoadDocumentJson": (U, c.c_char_p), "UiLoadDocumentFile": (U, c.c_char_p),
        "UiUnloadDocument": (None,),
        "UiLayout": (None, U, U, F), "UiLayoutPassCount": (c.c_uint64,),
        "UiGetNodeRect": (U, c.c_char_p, *[c.POINTER(F)] * 4),
        "UiSetBindingValue": (U, c.c_char_p, c.c_char_p),
        "UiPlayLoadDocumentFile": (U, c.c_char_p),
        "UiPlayLoadDocumentJson": (U, c.c_char_p), "UiPlayUnloadDocument": (None,),
        "UiPlayLayout": (None, U, U, F), "UiPlaySetBinding": (None, c.c_char_p, c.c_char_p),
        "UiPlayProcessPointer": (U, F, F, U, c.c_void_p, U),
        "CreateEntity": (U, F, F, F), "DestroyEntity": (None, U),
        "ScriptCreateForEntity": (c.c_uint64, U, c.c_char_p, c.c_void_p, c.c_void_p, U),
        "ScriptEmitEntityEvent": (None, c.c_char_p, U),
        "ScriptStateTryGetPath": (U, c.c_char_p, c.c_void_p, U),
        "ScriptEndPlaySession": (None,), "PipelineTick": (None, F),
    }
    if args.backend:
        H = c.c_uint64
        signatures.update({
            "InitializeEngine": (U, U, U), "GetEngineRHIPlatform": (U,), "GetEngineDeviceHandle": (H,),
            "ShutdownEngine": (None,), "SetPipelineViewportSize": (None, U, U),
            "CreateEditorRenderPipeline": (U, H), "DestroyStandardRenderPipeline": (None,),
            "CreateCamera": (U, U, F, F, F, F), "RemoveCamera": (None, U),
            "AddEntityCamera": (U, U, U, F, F, F, F, c.POINTER(F)),
            "CreateRenderTarget": (H, U, U, U), "DestroyRenderTarget": (None, H),
            "PipelineApplyModePreset": (None, U), "PipelineSetEditorMode": (None, U),
            "UiPlayPushOverlay": (U,), "PipelineRenderFrameForSceneCamera": (U, H, U, U, U),
            "FlushGPU": (None,), "SaveRenderTargetAsPng": (c.c_int, H, c.c_char_p),
        })
    for symbol, (result, *inputs) in signatures.items():
        method = getattr(lib, symbol)
        method.restype, method.argtypes = result, inputs

    rules = str(ROOT / "PrimalEditor_Avalonia/Assets/DefaultPlay/DefaultPlay.lua").encode()
    players = [lib.CreateEntity(0, 0, 0) for _ in range(2)]
    def mana(player):
        result = c.create_string_buffer(32)
        assert lib.ScriptStateTryGetPath(f"entities.{player}.mana".encode(), result, len(result))
        return int(result.value)
    try:
        for player in players:
            assert lib.ScriptCreateForEntity(player, rules, None, None, 0) != 0xffffffff
        for count in range(6):
            assert [mana(player) for player in players] == [100 - 20 * count, 100]
            if count < 5:
                lib.ScriptEmitEntityEvent(b"play.lightCreated", players[0])
                lib.PipelineTick(1 / 60)
    finally:
        lib.ScriptEndPlaySession()
        for player in players:
            lib.DestroyEntity(player)

    designer = (ROOT / "Testing/RuntimeUI/fixtures/hud_s1.pui.json").read_bytes()
    source = ROOT / "PrimalEditor_Avalonia/Assets/DefaultPlay/DefaultPlay.pui.json"
    hud = str(source).encode()
    assert lib.UiLoadDocumentJson(designer)
    lib.UiLayout(800, 600, 1)
    designer_passes = lib.UiLayoutPassCount()
    rect = [F() for _ in range(4)]
    assert lib.UiGetNodeRect(b"actionBtn", *map(c.byref, rect))
    opened_rect = [v.value for v in rect]

    buffer = c.create_string_buffer(32)

    def pointer(x, y, phase):
        consumed = lib.UiPlayProcessPointer(x, y, phase, buffer, len(buffer))
        return bool(consumed), buffer.value

    try:
        assert lib.UiPlayLoadDocumentJson(designer)
        assert not lib.UiPlayLoadDocumentFile(hud)
        lib.UiPlayUnloadDocument()
        assert lib.UiPlayLoadDocumentFile(hud)
        for width, height, scale in ((640, 480, 1), (960, 720, 1.5)):
            lib.UiPlaySetBinding(b"player.mana", b"60")
            lib.UiPlaySetBinding(b"player.manaText", "蓝量 60".encode())
            lib.UiPlayLayout(width, height, scale)
            x, y = width - 53 * scale, 24 * scale
            assert pointer(width / 2, height / 2, 1) == (False, b"")
            assert pointer(width / 2, height / 2, 2) == (False, b"")
            assert pointer(x, y, 1) == (True, b"")
            assert pointer(x, y, 2) == (True, b"castLight")
            assert pointer(x, y, 2) == (True, b"")
            x, y = width - 108 * scale, 62 * scale
            assert pointer(x, y, 1) == (False, b"")
            assert pointer(x, y, 2) == (False, b"")
            lib.UiPlaySetBinding(b"player.menuVisible", b"true")
            lib.UiPlayLayout(width, height, scale)
            for offset, button in ((108, b"saveCheckpoint"), (40, b"continueCheckpoint")):
                x, y = width - offset * scale, 62 * scale
                assert pointer(x, y, 1) == (True, b"")
                assert pointer(x, y, 2) == (True, button)
                assert pointer(x, y, 2) == (True, b"")
            # Closing during a press must also cancel capture and focus.
            assert pointer(x, y, 1) == (True, b"")
            for visible in (b"false", b"true", b"false"):
                lib.UiPlaySetBinding(b"player.menuVisible", visible)
                lib.UiPlayLayout(width, height, scale)
                assert pointer(x, y, 2) == (visible == b"true", b"")
        assert lib.UiLayoutPassCount() == designer_passes
        assert lib.UiGetNodeRect(b"actionBtn", *map(c.byref, rect))
        assert [v.value for v in rect] == opened_rect
        lib.UiPlayUnloadDocument()
        assert pointer(587, 24, 1)[0] is False
        assert lib.UiGetNodeRect(b"actionBtn", *map(c.byref, rect))
        print("Play HUD input at 100% and 150% DPI, single activation, and Designer isolation passed")
    finally:
        lib.UiPlayUnloadDocument()
        lib.UiUnloadDocument()
    if args.backend:
        output = args.output.resolve()
        # Binary shaders ship beside EngineDLL. Metal also loads Lumen sources
        # relative to the repository, as in the editor integration tests.
        os.environ.setdefault("PRIMAL_SHADER_ROOT", str(engine_path.parent))
        # The Metal library loader also resolves ./shaders/metal beside the engine.
        os.chdir(engine_path.parent if args.backend == "metal" else ROOT)
        # A narrow Windows path can load neither the PUI nor its relative PNGs.
        # Keep the process cwd outside the fixture so the document root is necessary.
        with tempfile.TemporaryDirectory(prefix="primal-hud-") as tmp:
            folder = Path(tmp) / "机器人 仪表"
            folder.mkdir()
            doc = folder / "试玩.pui.json"
            shutil.copyfile(source, doc)
            for image in ("HudCore.png", "HudPulse.png", "HudSight.png", "HudSave.png", "HudResume.png"):
                shutil.copyfile(source.parent / image, folder / image)
            path = str(doc).encode()
            assert lib.UiLoadDocumentFile(path)
            try:
                # Resolve label bounds from the same document at the menu capture size.
                lib.UiSetBindingValue(b"player.menuVisible", b"true")
                lib.UiLayout(320, 240, 1)
                assert lib.UiGetNodeRect(b"castLight", *map(c.byref, rect))
                labels = []
                for node in (b"saveCheckpointLabel", b"continueCheckpointLabel"):
                    assert lib.UiGetNodeRect(node, *map(c.byref, rect))
                    labels.append(tuple(round(v.value) for v in rect))
            finally:
                lib.UiUnloadDocument()
            check_gpu_overlay(lib, args.backend, output, path, rules, labels)


if __name__ == "__main__":
    main()
