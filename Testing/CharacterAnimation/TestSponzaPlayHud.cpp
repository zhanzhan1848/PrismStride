#include "Components/Entity.h"
#include "Components/Script.h"
#include "Components/ScriptEventBus.h"
#include "Components/ScriptState.h"
#include "EngineAPI/GameEntity.h"
#include "Scripting/LuaBackend.h"
#include "UI/UiRuntime.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char** argv)
{
    using namespace prism;
    if (argc != 3) return 2;
    std::ifstream input(argv[2]);
    const std::string document{std::istreambuf_iterator<char>(input), {}};
    ui::UiRuntime hud;
    std::string error;
    if (!hud.LoadDocumentJson(document, error)) {
        std::cerr << error << '\n';
        return 1;
    }

    hud.AddImageSearchRoot(std::filesystem::path(argv[2]).parent_path().string());
    script::initialize();
    auto& lua = lua_backend::LuaBackend::instance();
    lua.initialize();
    auto player = game_entity::create();
    auto id = player.get_id();
    const auto type = lua.register_type("sponza-player", argv[1]);
    bool ok = type != u64_invalid_id && lua.create_instance(type, id) != u64_invalid_id;
    auto mana = [&] { return script::state().get({"entities", std::to_string(id), "mana"}).n; };
    ok = ok && mana() == 100;
    for (float scale : {1.f, 1.5f}) {
        const float width = 640.f * scale;
        hud.LayoutAndBuild({width, 480.f * scale, scale, {}});
        ui::UiPointerEvent click;
        click.pos = {width - 53.f * scale, 24.f * scale};
        click.phase = ui::UiPointerPhase::Down;
        ok &= hud.ProcessPointer(click) && hud.ConsumeClicked().empty();
        click.phase = ui::UiPointerPhase::Up;
        ok &= hud.ProcessPointer(click) && hud.ConsumeClicked() == "castLight";
        ok &= hud.ConsumeClicked().empty();
        click.pos = {width - 108.f * scale, 62.f * scale};
        click.phase = ui::UiPointerPhase::Down;
        ok &= !hud.ProcessPointer(click);
        hud.SetBindingLeaf("player.menuVisible", "true");
        hud.LayoutAndBuild({width, 480.f * scale, scale, {}});
        ok &= hud.ProcessPointer(click);
        click.phase = ui::UiPointerPhase::Up;
        ok &= hud.ProcessPointer(click) && hud.ConsumeClicked() == "saveCheckpoint";
        for (const auto& diag : hud.Diagnostics()) ok &= diag.code.find("image.") != 0;
        hud.SetBindingLeaf("player.menuVisible", "false");
        hud.LayoutAndBuild({width, 480.f * scale, scale, {}});
        ok &= !hud.ProcessPointer(click);
        auto& bus = script::script_event_bus::instance();
        bus.emit_portable_bytes("play.lightCreated", std::to_string(id));
        script::frame_tick(1.f / 60.f);
        ok &= mana() == (scale == 1.f ? 80 : 60);
    }
    if (!ok) std::cerr << "Default Play HUD click or Lua mana check failed, mana=" << mana() << '\n';
    script::remove_for_entity(id);
    game_entity::remove(id);
    lua.shutdown();
    script::shutdown();
    return ok ? 0 : 1;
}
