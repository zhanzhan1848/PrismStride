// Runs through the same EngineDLL ABI as a packaged Player. The saved entity is
// rebuilt at a different native handle and the old world and Lua VM are gone.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
uint32_t CreateEntity(float, float, float);
void DestroyEntity(uint32_t);
void SetEntityLocalTransform(uint32_t, const float*, const float*, const float*);
uint32_t SetEntityTransformParent(uint32_t, uint32_t, uint32_t);
uint32_t GetEntityPosition(uint32_t, float*);
uint32_t ScriptEnsureSystems();
uint64_t ScriptCreateForEntity(uint32_t, const char*, const char**, const char**, uint32_t);
void ScriptDestroyForEntity(uint64_t);
void ScriptEndPlaySession();
void PipelineTick(float);
void GameplayClear();
uint32_t NavigationBake(const float*,uint32_t,const uint32_t*,uint32_t,const float*);
uint32_t NavigationMoveTo(uint64_t,const float*,float);
void NavigationClear();
uint32_t GameplayRegisterNamedEntity(unsigned long long, const char*);
uint32_t GameplayTriggerAdd(unsigned long long, const void*, const char*, uint32_t);
uint32_t GameplayTaskBegin(unsigned long long, const char*);
uint32_t GameplayTaskAddCondition(uint32_t, const void*);
uint32_t GameplayTaskEnd();
uint32_t GameplayTaskGetState(unsigned long long, const char*, uint32_t*);
int WorldCaptureState(const uint32_t*, const char* const*, uint32_t, void*, uint32_t);
int WorldValidateState(const char* const*, uint32_t, const void*, uint32_t);
int WorldRestoreState(const uint32_t*, const char* const*, uint32_t, const void*, uint32_t);
void WorldSetRestoringScripts(int);
void WorldDiscardPendingState();
const char* WorldStateLastError();
void* WorldPlayOpen(const char*, const char* const*, uint32_t, const char*, int);
void WorldPlayClose(void*);
const char* WorldPlayActive(void*);
int WorldPlayCapture(void*, const char*, const uint32_t*, const char* const*, uint32_t, uint64_t, const char*, int);
int WorldPlaySave(void*);
const char* WorldPlaySnapshot(void*, const char*, const char*, float*, uint64_t*);
int WorldPlayRestore(void*, const char*, const uint32_t*, const char* const*, uint32_t, int);
uint32_t ScriptStateTryGetPath(const char*, char*, uint32_t);
uint32_t PhysicsInitialize(const void*);
void PhysicsShutdown();
uint32_t AddEntityCollider(uint32_t, uint32_t, const float*, const float*, uint32_t, uint32_t);
uint32_t AddEntityRigidBody(uint32_t, uint32_t, float, float, float, const float*);
uint32_t PhysicsCharacterSpawnEntity(uint32_t, const float*);
uint32_t PhysicsCharacterStepEntity(uint32_t, float, float, float, uint32_t);
void PhysicsCharacterRemoveEntity(uint32_t);
}

namespace {
constexpr float dt = 1.f / 60;
const char* stable = "character-guid";
struct Predicate {
    uint8_t kind{}, op{};
    uint16_t reserved{};
    char a[32]{}, b[32]{}, key[64]{};
    float value{}, spare{};
};
static_assert(sizeof(Predicate) == 140);

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "TestWorldState failed: %s (%s)\n", message, WorldStateLastError());
        std::exit(1);
    }
}
struct Actor {
    uint32_t handle;
    uint64_t script;
    void stop() const {
        ScriptDestroyForEntity(script);
        GameplayClear();
        WorldDiscardPendingState();
        ScriptEndPlaySession();
        DestroyEntity(handle);
    }
    std::vector<uint8_t> capture() const {
        const int length = WorldCaptureState(&handle, &stable, 1, nullptr, 0);
        require(length > 0, "query size");
        std::vector<uint8_t> bytes(length);
        require(WorldCaptureState(&handle, &stable, 1, bytes.data(), length) == length, "write slot");
        return bytes;
    }
    bool restore(const std::vector<uint8_t>& bytes) const {
        return WorldRestoreState(&handle, &stable, 1, bytes.data(), uint32_t(bytes.size())) == 1;
    }
    unsigned task() const {
        unsigned result{};
        require(GameplayTaskGetState(handle, "edge", &result) == 0, "task query");
        return result;
    }
};

Actor create(const std::filesystem::path& script, bool restoring) {
    require(ScriptEnsureSystems() == 1, "init script system");
    auto id = CreateEntity(0,0,0);
    require(GameplayRegisterNamedEntity(id, "EightNNN") == 0, "register 8-byte name");
    WorldSetRestoringScripts(restoring);
    auto handle = ScriptCreateForEntity(id, script.string().c_str(), nullptr, nullptr, 0);
    WorldSetRestoringScripts(0);
    require(handle != UINT64_MAX && handle != UINT32_MAX, "attach script");

    Predicate pred;
    pred.kind = 2; pred.op = 3; pred.value = dt; // timer >= 1 step
    require(GameplayTriggerAdd(id, &pred, "nativeEdge", 0) == 0, "install one-shot trigger");
    pred.kind = 3; pred.value = 1; std::strcpy(pred.key, "nativeEdge");
    require(GameplayTaskBegin(id, "edge") == 0 && GameplayTaskAddCondition(0,&pred) == 0 &&
            GameplayTaskEnd() == 0, "install counted event task");
    return {id,handle};
}

void position(const Actor& a, int x, int y, int z);

void check_play_world(const std::filesystem::path& dir) {
    struct PhysicsSettings {
        float gravity[3];
        uint32_t bodies, workers;
        float step;
        uint32_t substeps;
    } settings{{0,-9.81f,0},4096,0,dt,5};
    static_assert(sizeof(PhysicsSettings)==28);
    require(PhysicsInitialize(&settings) && ScriptEnsureSystems(), "start Play world");
    const float half[] = {10,.5f,10}, zero[] = {0,0,0};
    const uint32_t floor = CreateEntity(0,-.5f,0);
    require(AddEntityCollider(floor,0,half,zero,0,0), "create static floor");
    const char* scenes[] = {"gallery","room"};
    const auto slot = (dir / "checkpoint.slot").string();
    auto* session = WorldPlayOpen("play",scenes,2,slot.c_str(),0);
    require(session && !std::strcmp(WorldPlayActive(session),"gallery"), "new Play session");
    const char* ids[] = {"player","prop"};
    uint32_t handles[] = {CreateEntity(0,0,0), CreateEntity(4,5,6)};
    const float spawn[] = {2,0,0,.29f,1.8f,2.4f,80,0};
    auto mana = [&] {
        char text[16]{};
        const auto path = "entities." + std::to_string(handles[0]) + ".mana";
        require(ScriptStateTryGetPath(path.c_str(),text,sizeof(text))==1, "read stable player's mana");
        return std::atoi(text);
    };
    const float slab[] = {.06f,1.2f,1}, lifted[] = {1,2.5f,0};
    const auto carrier = CreateEntity(1,0,0);
    const auto gate = CreateEntity(2,1.2f,0), trigger = CreateEntity(2,1.2f,0);
    for (auto id : {gate,trigger})
        require(AddEntityCollider(id,0,slab,zero,id==trigger,1) &&
                AddEntityRigidBody(id,2,1,0,.5f,zero), "materialize Play door and trigger");
    require(PhysicsCharacterSpawnEntity(handles[0],spawn)==3, "closed door blocks spawn");
    require(SetEntityTransformParent(gate,carrier,1), "attach door without moving it");
    SetEntityLocalTransform(carrier,lifted,zero,nullptr);
    require(PhysicsCharacterSpawnEntity(handles[0],spawn)==1, "lifted door and trigger allow spawn");
    DestroyEntity(gate);
    DestroyEntity(carrier);
    DestroyEntity(trigger);
    require(WorldPlayRestore(session,scenes[0],handles,ids,2,80) && mana()==80, "initial balance");
    const auto dynamic = CreateEntity(8,2,0);
    const float small[] = {.25f,.25f,.25f};
    require(AddEntityCollider(dynamic,0,small,zero,0,1) &&
            AddEntityRigidBody(dynamic,1,1,0,.5f,zero), "extra solver body");
    require(!WorldPlayCapture(session,scenes[0],handles,ids,2,0,"{}",1), "dynamic body blocks capture");
    require(!WorldPlayRestore(session,scenes[1],handles,ids,2,60) && mana()==80 &&
            !std::strcmp(WorldPlayActive(session),"gallery"), "dynamic target cannot strand player");
    DestroyEntity(dynamic);

    require(PhysicsCharacterStepEntity(handles[0],dt,1,0,0), "walk into portal");
    require(!WorldPlayCapture(session,scenes[0],handles,ids,2,1,"{}",1), "moving checkpoint rejected");
    const char* orb = R"({"stepsRemaining":321})";
    require(WorldPlayCapture(session,scenes[0],handles,ids,2,1,orb,0), "capture moving transfer");
    require(!WorldPlaySave(session), "transfer cannot publish a slot");
    require(WorldPlayRestore(session,scenes[1],handles,ids,2,80), "transfer into new room");
    require(PhysicsCharacterStepEntity(handles[0],dt,0,0,0), "stop at checkpoint");
    require(WorldPlayCapture(session,scenes[1],handles,ids,2,12,"{}",1) && WorldPlaySave(session),
            "persist stationary room snapshot");
    require(PhysicsCharacterStepEntity(handles[0],dt,0,0,1), "jump");
    require(!WorldPlayCapture(session,scenes[1],handles,ids,2,13,"{}",1) && !WorldPlaySave(session),
            "airborne save leaves previous slot intact");
    WorldPlayClose(session);
    PhysicsCharacterRemoveEntity(handles[0]);
    DestroyEntity(handles[0]);
    DestroyEntity(handles[1]);
    WorldDiscardPendingState();
    ScriptEndPlaySession();

    require(!WorldPlayOpen("other",scenes,2,slot.c_str(),1), "foreign project rejected");
    session = WorldPlayOpen("play",scenes,2,slot.c_str(),1);
    require(session && !std::strcmp(WorldPlayActive(session),"room"), "load active room");
    uint64_t steps{};
    float trs[9]{};
    require(WorldPlaySnapshot(session,scenes[1],ids[0],trs,&steps) && steps==12 && trs[0]>2,
            "restore saved feet and room clock");
    const auto old = handles[0];
    handles[0] = CreateEntity(0,0,0);
    handles[1] = CreateEntity(0,0,0);
    float resumed[] = {trs[0],trs[1],trs[2],.29f,1.8f,2.4f,80,0};
    require(handles[0]!=old && PhysicsCharacterSpawnEntity(handles[0],resumed)==1 && ScriptEnsureSystems(),
            "recreate player at saved position with fresh handle");
    require(WorldPlayRestore(session,scenes[1],handles,ids,2,-1) && mana()==80, "read active player's balance");
    position({handles[1],0},4,5,6);
    auto saved = WorldPlaySnapshot(session,scenes[0],ids[0],trs,&steps);
    require(saved && !std::strcmp(saved,orb) && steps==1, "gallery clock and orb remained suspended");
    require(WorldPlayRestore(session,scenes[0],handles,ids,2,60) && mana()==60,
            "live balance takes precedence over older scene state");
    WorldPlayClose(session);
    PhysicsCharacterRemoveEntity(handles[0]);
    DestroyEntity(handles[0]);
    DestroyEntity(handles[1]);
    DestroyEntity(floor);
    WorldDiscardPendingState();
    ScriptEndPlaySession();
    PhysicsShutdown();
    std::filesystem::remove_all(dir);
}

void check_navigation() {
    const float floor[] = {-10,0,-10, -10,0,10, 10,0,10, 10,0,-10};
    const uint32_t indices[] = {0,1,2,0,2,3};
    const float target[] = {4,0,2};
    auto bake = [&] { require(NavigationBake(floor,4,indices,6,nullptr)==0, "bake grid"); };
    bake();
    Actor first{CreateEntity(0,0,0),0};
    require(NavigationMoveTo(first.handle,target,2)==0, "start path");
    for (int i=0; i<15; ++i) PipelineTick(dt);
    float saved[3]{}, expected[3]{}, actual[3]{};
    GetEntityPosition(first.handle,saved);
    const auto snapshot=first.capture();
    for (int i=0; i<20; ++i) PipelineTick(dt);
    GetEntityPosition(first.handle,expected);
    require(saved[0] != expected[0], "navigation moved after checkpoint");
    NavigationClear();
    DestroyEntity(first.handle);
    bake();
    Actor resumed{CreateEntity(saved[0],saved[1],saved[2]),0};
    require(resumed.restore(snapshot), "restore navigation path on equivalent bake");
    for (int i=0; i<20; ++i) PipelineTick(dt);
    GetEntityPosition(resumed.handle,actual);
    require(!std::memcmp(expected,actual,sizeof(actual)), "navigation continuation matches baseline");
    NavigationClear();
    DestroyEntity(resumed.handle);
}

void position(const Actor& a, int x, int y, int z) {
    float p[3]{};
    require(GetEntityPosition(a.handle,p) == 1, "read entity position");
    if (p[0] != x || p[1] != y || p[2] != z) {
        std::fprintf(stderr,"expected (%d,%d,%d), got (%g,%g,%g)\n", x,y,z,p[0],p[1],p[2]);
        require(false, "held state / event count / logical step");
    }
}
}

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto file = std::filesystem::temp_directory_path() /
                      ("primal-world-state-" + std::to_string(nonce) + ".lua");
    {
        std::ofstream out(file);
        out << R"LUA(
local M = {}
local function wire()
    bus.on("test.data", function(value)
        if value[3].ready and value.name == "a\0b" then
            state.entities[entity_id].tables = (state.entities[entity_id].tables or 0) + 1
        end
    end)
    bus.on("test.integer", function(value)
        if math.type(value) == "integer" and value == 9007199254740993 then
            state.entities[entity_id].integers = (state.entities[entity_id].integers or 0) + 1
        end
    end)
    bus.on("nativeEdge", function(bytes)
        if bytes == "entity=EightNNN\0" then
            state.entities[entity_id].edges = (state.entities[entity_id].edges or 0) + 1
        end
    end)
end
function M:begin_play()
    state.entities[entity_id].legacy = 41
    wire()
    bus.emit("test.data", {[3]={ready=true}, name="a\0b"})
    bus.emit("test.integer", 9007199254740993)
end
function M:on_restore()
    local s = state.entities[entity_id]
    if s.legacy ~= nil then
        s.score = s.legacy
        s.legacy = nil
    end
    wire()
end
function M:update()
    local s = state.entities[entity_id]
    entity.set_position((s.score or s.legacy or 0) + (s.tables or 0) + (s.integers or 0),
                        s.edges or 0, state.engine.frame)
end
return M
)LUA";
        require(bool(out), "write Lua fixture");
    }
    auto a = create(file, false);
    const auto initial = a.capture(); // two pending Lua events, not yet consumed
    const auto old_handle = a.handle;
    a.stop();
    require(WorldValidateState(&stable,1,initial.data(),uint32_t(initial.size()))==1,
            "validate inactive scene without a resident VM");
    const char* wrong="another-stable-id";
    require(!WorldValidateState(&wrong,1,initial.data(),uint32_t(initial.size())),
            "reject unknown suspended scene identity");
    auto bad_event=initial;
    const std::string integer="i9007199254740993";
    auto tag=std::search(bad_event.begin(),bad_event.end(),integer.begin(),integer.end());
    require(tag!=bad_event.end(),"find encoded Lua integer");
    *tag='z';
    require(!WorldValidateState(&stable,1,bad_event.data(),uint32_t(bad_event.size())),
            "reject malformed pending Lua event without a resident VM");
    auto b = create(file, true);
    require(old_handle != b.handle, "native handle changed");
    require(b.restore(initial), "restore initial pending Lua events and migrate field");
    PipelineTick(dt);
    position(b,41,0,1);
    require(b.task() == 0, "native trigger emitted but still pending");
    const auto edge = b.capture(); // native payload has exactly sizeof(LuaEventPayload) bytes on LP64
    PipelineTick(dt);
    position(b,43,0,2);
    require(b.task() == 1, "native event counted");
    PipelineTick(dt);
    position(b,43,1,3);
    auto before_bad = b.capture();
    auto broken = edge;
    broken.pop_back();
    require(!b.restore(broken), "reject truncated candidate");
    require(b.capture() == before_bad, "failed restore leaves old state intact");
    b.stop();

    auto c = create(file,true);
    require(c.restore(edge), "restore pending native event, clock and trigger edge");
    PipelineTick(dt);
    position(c,43,0,2);
    require(c.task() == 1, "task terminal after restored event");
    PipelineTick(dt);
    position(c,43,1,3);
    PipelineTick(dt);
    position(c,43,1,4);
    c.stop();
    {
        std::ofstream out(file);
        out << "return { begin_play=function() bus.emit('cannot.save',{fn=function() end}) end }";
    }
    auto bad = create(file,false);
    require(WorldCaptureState(&bad.handle,&stable,1,nullptr,0) < 0 &&
            std::string(WorldStateLastError()).find("cannot.save") != std::string::npos,
            "unsupported Lua closure names pending event in error");
    bad.stop();
    {
        std::ofstream out(file);
        out << "return { on_restore=function() error('schema migration failed') end }";
    }
    auto migration=create(file,true);
    require(!migration.restore(initial) && std::string(WorldStateLastError()).find("schema migration failed")!=std::string::npos,
            "migration failure identifies failed hook");
    migration.stop();
    {
        std::ofstream out(file);
        out << R"LUA(return {
          begin_play=function()
            local function once() state.game.posted=(state.game.posted or 0)+1 end
            post(once)
            post_delayed(0,once)
            post_delayed_wall(0,once)
          end,
          update=function() entity.set_position(state.game.posted or 0,0,0) end
        })LUA";
    }
    auto legacy=create(file,false);
    require(WorldCaptureState(&legacy.handle,&stable,1,nullptr,0)<0,
            "pending legacy callbacks block unsafe capture");
    PipelineTick(dt);
    PipelineTick(dt);
    position(legacy,3,0,0);
    auto settled=legacy.capture();
    legacy.stop();
    auto reconnected=create(file,true);
    require(reconnected.restore(settled),"restore legacy script after callback completion");
    PipelineTick(dt);
    position(reconnected,3,0,0);
    reconnected.stop();
    check_navigation();
    check_play_world(file.string()+".world");
    std::filesystem::remove(file);
    std::puts("TestWorldState passed");
}
