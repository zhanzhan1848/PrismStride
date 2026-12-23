"""Run serial P7 captures on the Windows GTX 1060 runner."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from p6_vt import sha
from run_p1_native import d3d12_validation


def latest(path):
    # Read just the last complete record while the native writer is running.
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, size - 4096))
            lines = stream.read().rpartition(b"\n")[0].splitlines()
    except (FileNotFoundError, PermissionError):
        return ""
    if not lines or lines[-1].startswith(b"mode,"):
        return ""
    mode, curve, frame, *_ = lines[-1].decode("ascii").split(",")
    return f"{mode} / {curve}   frame {frame}"


def wait_idle(window, label):
    # Poll only before a capture. No monitoring subprocess runs alongside the host.
    deadline = time.monotonic() + 60
    quiet = 0
    while quiet < 3:
        label.configure(text=f"Waiting for an idle GTX 1060   {quiet}/3")
        window.update()
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True,
                              creationflags=subprocess.CREATE_NO_WINDOW) as query:
            try:
                while query.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("GPU idle check timed out")
                    window.update()
                    time.sleep(.1)
                load = max(map(int, query.communicate()[0].split()))
            finally:
                if query.poll() is None:
                    query.terminate()
        if query.returncode or time.monotonic() >= deadline:
            raise RuntimeError("GPU busy or utilization query failed")
        quiet = quiet + 1 if load <= 35 else 0
        if quiet < 3:
            for _ in range(15):
                window.update()
                time.sleep(.1)


def capture(args, window, label, api, case):
    stem = api if case == "pressure" else f"{api}-{case}"
    csv_path = args.out / f"{stem}.csv"
    log_path = args.out / f"{stem}.log"
    env = dict(os.environ, PRIMAL_VULKAN_SYNC_VALIDATION="1", PRIMAL_P1_D3D12_SCENE="1",
               PRIMAL_D3D12_VALIDATION="1", PRIMAL_D3D12_ERROR_LOG="1",
               PRIMAL_VK_MEM_BUDGET_DIAG="0" if case == "pool" else "1")
    cmd = [args.player, api, args.source, args.trace, args.out, csv_path, "--" + case]
    print("Starting", stem)
    window.title("Primal P7 • Sponza Arch • " + stem)
    wait_idle(window, label)
    start = time.monotonic()
    with log_path.open("wb") as log, (args.out / f"{stem}-progress.txt").open("w") as progress:
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                              creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            try:
                tick = -1
                while True:
                    finished = proc.poll() is not None
                    elapsed = int(time.monotonic() - start)
                    if tick != elapsed or finished:
                        tick = elapsed
                        sample = latest(csv_path) or "Waiting for first sample"
                        duration = f"{elapsed}s" + (" / 600s" if case == "walk" else "")
                        label.configure(text=f"{stem}   {duration}\n{sample}")
                        window.update()
                        if not window.winfo_viewable():
                            raise RuntimeError("progress window is hidden")
                        print(duration, sample, file=progress, flush=True)
                        if elapsed % 30 == 0 or finished:
                            print(stem, duration, sample)
                    if finished:
                        break
                    window.update()
                    time.sleep(.1)
            finally:
                if proc.poll() is None:
                    proc.terminate()
    if proc.returncode:
        raise RuntimeError(f"native host exited with {proc.returncode}")
    text = log_path.read_text(errors="replace")
    device = re.search(r"\[P7Device\] ([^\r\n]+)", text)
    done = re.search(r"\[P7Done\] ([^\r\n]+)", text)
    if not device or "NVIDIA GeForce GTX 1060 6GB" not in device[1] or not done or not latest(csv_path):
        raise ValueError("missing GTX 1060, completion or CSV evidence")
    if re.search(r"VUID-|SYNC-HAZARD|DEVICE_LOST|Validation Error|GPU Fault", text):
        raise ValueError("GPU validation failure")
    if api == "vulkan" and "synchronization validation enabled" not in text:
        raise ValueError("missing synchronization validation")
    if api == "d3d12" and case == "resume":
        # Each orderly teardown closes a separate debug-layer transcript.
        first, second, end = re.split(r"(?m)^.*\[P7Drained\] registration=\d+\s*$", text)
        validation = [d3d12_validation(first), d3d12_validation(second + end)]
    else:
        validation = d3d12_validation(text) if api == "d3d12" else {"sync_validation": True}
    receipt = dict(api=api, case=case, device=device[1], done=done[1], returncode=proc.returncode,
                   validation=validation, csv_sha256=sha(csv_path), elapsed_s=elapsed)
    (args.out / f"{stem}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if case == "pressure":
        from p7_analysis import analyze
        summary = analyze(csv_path)
        (args.out / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(stem, json.dumps(receipt))


def run(args):
    import tkinter as tk
    inputs = [args.player, args.source, args.trace, *args.out.glob("VTPageSample.*")]
    (args.out / "inputs.json").write_text(json.dumps({p.name: sha(p) for p in inputs}, indent=2))
    window = tk.Tk()
    window.geometry("460x110+32+32")
    window.attributes("-topmost", True)
    label = tk.Label(window, font=("Segoe UI", 13))
    label.pack(expand=True)
    failed = []
    try:
        cases = (
            ("vulkan", "pressure"),
            ("vulkan", "pool"),
            ("d3d12", "pressure"),
            ("vulkan", "resume"),
            ("d3d12", "resume"),
            ("d3d12", "walk"),
        )
        if args.mode == "resume":
            cases = (("vulkan", "resume"), ("d3d12", "resume"))
        for api, case in cases:
            if case == "walk":
                if failed or args.mode not in ("all", "walk"):
                    continue
            elif case == "resume":
                if args.mode not in ("all", "resume"):
                    continue
            elif args.mode not in ("all", api):
                continue
            try:
                capture(args, window, label, api, case)
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                print(f"{api} {case} failed: {error}")
                failed.append(f"{api}-{case}")
    finally:
        window.destroy()
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("player", "source", "trace", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("all", "vulkan", "d3d12", "walk", "resume"), required=True)
    run(parser.parse_args())
