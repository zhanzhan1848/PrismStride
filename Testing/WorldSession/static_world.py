"""Exercise the two-scene Player path without any dynamic templates."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

player = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="primal-static-world-") as work:
    root = Path(work)
    world = root / "project.primalworld"
    world.write_text('# primal-runtime-world v1\nproject demo\nentry A\nscene A "a.primalrun"\nscene B "b.primalrun"\n')
    for key in ("a", "b"):
        (root/f"{key}.primalrun").write_text(f'# primal-runtime-scene v2\nscene "{key.upper()}"\nentity\nname "Shared"\nidentity {key}\nscript "{key}.lua"\nend\n')
    (root/"a.lua").write_text("""local M = {}
function M:update()
    local s = state.entities[entity_id]
    s.n=(s.n or 0)+1
    if s.n==1 then
        entity.set_position(4,0,0)
        assert(world.switch('B'))
        assert(world.save('stale'))
    end
    if s.n==2 then assert(world.save(world.error()=='' and 'returned' or 'recovered')) end
end
return M
""")
    (root/"b.lua").write_text("""local M = {}
function M:update()
    local s = state.entities[entity_id]
    s.n=(s.n or 0)+1
    entity.set_position(s.n,0,0)
    if s.n==2 then assert(world.save('mid')) end
    if s.n==4 then assert(world.switch('A')) end
end
return M
""")
    def run(directory, steps, *options, success=True):
        args = [str(player),"--world",str(world),"--headless","--logic-steps",str(steps),"--save-dir",str(directory),*options]
        proc = subprocess.run(args,cwd=root,capture_output=True,timeout=30)
        log = (proc.stderr + proc.stdout).decode(errors='replace')
        assert (proc.returncode == 0) == success and 'assertion failed' not in log, log
        return log
    baseline, restart = root/"baseline", root/"restart"
    run(baseline,6)
    restart.mkdir()
    shutil.copy(baseline/"mid.sav",restart)
    run(restart,3,"--load-slot","mid")
    assert (baseline/"returned.sav").read_bytes()==(restart/"returned.sav").read_bytes()
    original=(root/"b.lua").read_text()
    (root/"b.lua").write_text("invalid lua !!!")
    # A recovered scene discards the retired instance's queued save and
    # observes the switch error on its next step at A:2.
    run(root/"rollback",2)
    assert not (root/"rollback"/"stale.sav").exists()
    assert (root/"rollback"/"recovered.sav").is_file()
    (root/"b.lua").write_text(original)
    world.write_text(world.read_text().replace("project demo","project other"))
    assert "foreign" in run(restart,1,"--load-slot","mid",success=False)
    print("Passed two-scene Player switch, fresh-process continuation, failed scene rollback and foreign slot rejection.")
