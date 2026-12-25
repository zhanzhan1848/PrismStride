#!/usr/bin/env python3
"""macos_f350_parity.py - macOS MoltenVK f350 400-frame visual capture & PSNR/SSIM gate.

macOS counterpart of scripts/win-ci/run_f350.ps1 + scripts/win-ci/parity_report.py.
Runs TestVulkanSponzaRenderGraph on MacMini M6 (MoltenVK) for 3 canonical groups:
  1. mac-vulkan-gion   (canonical mode-7 GI-on,  400 frames, capture frame 350)
  2. mac-vulkan-gioff  (GI_ISOLATE=all GI-off,   400 frames, capture frame 350)
  3. mac-vulkan-mode0  (DDGI_RAY_SAMPLE=0 GI-on, 400 frames, capture frame 350)

Each capture is compared against the in-repo SHA-verified frozen references in
.github/ci-assets/ using scripts/win-ci/compare_f350.py (exact same stdlib PSNR
and 8x8 luma SSIM formula as Windows parity), generates side-by-side triptych
PNGs (ref | macmini | 8x diff heatmap), and writes a Markdown visual comparison
table for $GITHUB_STEP_SUMMARY.
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import zlib

REFS = {
    "mac-vulkan-gion": {
        "rel": ".github/ci-assets/ref_mac_vulkan_RG_f350.ppm",
        "sha256": "f0b032b3b006f6655e510f77c0ece832341678215df9fb3b2cd5272fa9477158",
        "label": "Mac Vulkan GI-on (mode 7)",
        "ppm": "art2_mac_vulkan_f350.ppm",
        "triptych": "triptych_gion_vs_ref.png",
        "gate_db": 38.0,
        "gated": True,
    },
    "mac-vulkan-gioff": {
        "rel": ".github/ci-assets/ref_mac_vulkan_gioff_f350.ppm",
        "sha256": "358be857973d4cffd30deaeabfffd13374d5c9ea40f4b7c0f26c35e8b633a450",
        "label": "Mac Vulkan GI-off",
        "ppm": "art2_mac_vulkan_gioff_f350.ppm",
        "triptych": "triptych_gioff_vs_ref.png",
        "gate_db": 43.5,
        "gated": True,
    },
    "mac-vulkan-mode0": {
        "rel": ".github/ci-assets/ref_win_vulkan_mode0_f350.ppm",
        "sha256": "59360839e0530cd33f2bd6c0c89c74be402d8d5d5475f7c7ab9897d6d644d81f",
        "label": "Mac Vulkan GI-on (mode 0 vs Win ref)",
        "ppm": "art2_mac_vulkan_mode0_f350.ppm",
        "triptych": "triptych_mode0_vs_ref.png",
        "gate_db": 35.0,
        "gated": True,
    },
}

ASSET_GATES = [
    "EngineTest/assets/SponzaTangentFrames.model",
    "EngineTest/assets/Sponza.model",
    "EngineTest/assets/textures/hdr/sunset.hdr",
    "EngineTest/assets/Sponza_global_sdf.v3.cache",
]

DIFF_GAIN = 8


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_p6(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:2] != b"P6":
        raise ValueError("%s: not a P6 PPM" % path)
    i, fields = 2, []
    while len(fields) < 3:
        while i < len(data) and data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while i < len(data) and data[i] != 0x0A:
                i += 1
            continue
        j = i
        while j < len(data) and not data[j:j + 1].isspace():
            j += 1
        fields.append(int(data[i:j]))
        i = j
    i += 1
    w, h, maxv = fields
    if maxv != 255:
        raise ValueError("%s: unsupported maxval %d" % (path, maxv))
    px = data[i:i + w * h * 3]
    if len(px) != w * h * 3:
        raise ValueError("%s: truncated pixel data (%d of %d)" % (path, len(px), w * h * 3))
    return w, h, px


def write_png(path, w, h, rgb):
    row = 3 * w
    raw = bytearray()
    mv = memoryview(rgb)
    for y in range(h):
        raw.append(0)
        raw += mv[y * row:(y + 1) * row]

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n")
        fh.write(chunk(b"IHDR", ihdr))
        fh.write(chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        fh.write(chunk(b"IEND", b""))


def save_triptych(ref_path, cap_path, out_png):
    w, h, a = read_p6(ref_path)
    w2, h2, b = read_p6(cap_path)
    if (w, h) != (w2, h2):
        raise ValueError("dimension mismatch %dx%d vs %dx%d" % (w, h, w2, h2))
    stride = w * 3
    out = bytearray()
    for y in range(h):
        s = y * stride
        e = s + stride
        ra = a[s:e]
        rb = b[s:e]
        out += ra
        out += rb
        out += bytes(min(255, abs(x - z) * DIFF_GAIN) for x, z in zip(ra, rb))
    write_png(out_png, w * 3, h, out)


def mean_luma(px):
    total = 0
    count = len(px) // 3
    for i in range(0, len(px), 3):
        total += (54 * px[i] + 183 * px[i + 1] + 19 * px[i + 2]) // 256
    return (total / count) if count else 0.0


def build_group_env(group_name, ppm_path, no_progress_secs):
    env = os.environ.copy()
    for key in (
        "PRIMAL_DDGI_VARIANCE_FENCED", "DDGI_VARIANCE_FENCE_AUDIT",
        "PRIMAL_D3D12_MEASURED_GEOMETRY", "PRIMAL_F350_SC_RAYS",
        "PRIMAL_F350_GI_BINDINGS", "PRIMAL_VK_HANG_DIAG", "PRIMAL_SPGI_SKIP",
        "GI_ISOLATE", "PRIMAL_DDGI_GEOMETRY_QUERY_KERNEL", "RHI_TEST_PLATFORM",
        "PRIMAL_LIGHTING_DEBUG", "TAA_OFF", "PRIMAL_SHADOW_RENDER_OFF",
        "PRIMAL_DIRECT_LIGHT", "PRIMAL_LIGHT_DIR", "SPONZA_REFERENCE", "PRIMAL_TEST_LIGHT_FILE",
    ):
        env.pop(key, None)

    env["RHI_TEST_PLATFORM"] = "vulkan"
    env["PRIMAL_DDGI_GEOMETRY_VISIBILITY"] = "1"
    env["PRIMAL_TEST_MODEL"] = "SponzaTangentFrames.model"
    env["PRIMAL_VK_TANGENT_FRAME"] = "1"
    env["DDGI_MEASURED_GEOMETRY"] = "1"
    env["PRIMAL_SC_OWNER_CARD_DIRECTORY"] = "1"
    env["SPGI_DDGI_VISIBILITY"] = "2"
    env["PRIMAL_VK_ALBEDO_MIPS"] = "1"
    # Keep identical linear maps resident once, including while the array
    # copy is in flight on the 16 GiB mini. Preserve every material binding.
    env["PRIMAL_P1_SHARE_LINEAR_MAPS"] = "1"
    env["PRIMAL_DDGI_TRAVERSAL_AUDIT"] = "0"
    env["SPONZA_MAX_FRAMES"] = "400"
    env["SPONZA_CAPTURE_FRAME"] = "350"
    env["PRIMAL_SPONZA_WATCHDOG_SECS"] = str(no_progress_secs)
    env["SPONZA_CAPTURE"] = ppm_path

    if group_name == "mac-vulkan-gion":
        env["DDGI_RAY_SAMPLE"] = "7"
        env["PRIMAL_DDGI_GEOMETRY_QUERY_KERNEL"] = "1"
        env["PRIMAL_DDGI_VARIANCE_FENCED"] = "source-frame"
        env["DDGI_VARIANCE_FENCE_AUDIT"] = "1"
        env["PRIMAL_F350_GI_BINDINGS"] = "1"
    elif group_name == "mac-vulkan-gioff":
        env["DDGI_RAY_SAMPLE"] = "7"
        env["GI_ISOLATE"] = "all"
        # The frozen GI-off reference (e506b669) used the white deferred
        # sun. Leave GI-on and mode 0 on their existing scene light.
        env["PRIMAL_DIRECT_LIGHT"] = "3,3,3"
    elif group_name == "mac-vulkan-mode0":
        env["DDGI_RAY_SAMPLE"] = "0"
        env["PRIMAL_DDGI_GEOMETRY_QUERY_KERNEL"] = "1"
        env["PRIMAL_DDGI_VARIANCE_FENCED"] = "source-frame"
        env["DDGI_VARIANCE_FENCE_AUDIT"] = "1"
        env["PRIMAL_F350_GI_BINDINGS"] = "1"
    else:
        raise ValueError("unknown group: %s" % group_name)
    return env


def run_group(group_name, repo, exe, out_dir, no_progress_secs, hard_cap_secs):
    cfg = REFS[group_name]
    ppm_path = os.path.join(out_dir, cfg["ppm"])
    stdout_log = os.path.join(out_dir, "%s.stdout.log" % group_name)
    stderr_log = os.path.join(out_dir, "%s.stderr.log" % group_name)
    if os.path.exists(ppm_path):
        os.remove(ppm_path)

    env = build_group_env(group_name, ppm_path, no_progress_secs)
    print("[f350] START %s -> %s" % (group_name, ppm_path), flush=True)
    t0 = time.monotonic()
    watchdog_hit = False
    with open(stdout_log, "wb") as fout, open(stderr_log, "wb") as ferr:
        proc = subprocess.Popen([exe], cwd=repo, env=env, stdout=fout, stderr=ferr)
        last_activity = t0
        last_size = 0
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            now = time.monotonic()
            cur_size = 0
            for p in (stdout_log, stderr_log):
                if os.path.exists(p):
                    cur_size += os.path.getsize(p)
            if cur_size != last_size:
                last_size = cur_size
                last_activity = now
            if (now - last_activity) > no_progress_secs or (now - t0) > hard_cap_secs:
                watchdog_hit = True
                print("[f350] WATCHDOG killing %s (idle=%.0fs total=%.0fs)" % (
                    group_name, now - last_activity, now - t0), flush=True)
                proc.kill()
                rc = proc.wait()
                break
            time.sleep(2.0)

    elapsed = round(time.monotonic() - t0, 1)
    ppm_exists = os.path.isfile(ppm_path) and os.path.getsize(ppm_path) > 0
    ppm_sha = sha256_file(ppm_path) if ppm_exists else ""
    print("[f350] DONE  %s exit=%s watchdog=%s ppm=%s elapsed=%.1fs" % (
        group_name, rc, watchdog_hit, ppm_exists, elapsed), flush=True)
    return {
        "group": group_name,
        "label": cfg["label"],
        "exit_code": rc,
        "watchdog": watchdog_hit,
        "elapsed_s": elapsed,
        "ppm": cfg["ppm"],
        "ppm_path": ppm_path,
        "ppm_exists": ppm_exists,
        "ppm_sha256": ppm_sha,
        "direct_light_override": env.get("PRIMAL_DIRECT_LIGHT"),
        "shared_linear_maps": env["PRIMAL_P1_SHARE_LINEAR_MAPS"] == "1",
    }


def compare_pair_via_script(repo, ref_path, cap_path):
    script = os.path.join(repo, "scripts", "win-ci", "compare_f350.py")
    proc = subprocess.run(
        [sys.executable, script, ref_path, cap_path],
        cwd=repo, capture_output=True, text=True, check=True,
    )
    # compare_f350.py prints JSON followed by a human table; parse JSON block.
    text = proc.stdout
    end_idx = text.rfind("}")
    if end_idx < 0:
        raise ValueError("compare_f350.py produced no JSON: %s" % text[:400])
    # Extract the top-level JSON object cleanly via raw_decode.
    decoder = json.JSONDecoder()
    start_idx = text.find("{")
    data, _ = decoder.raw_decode(text, start_idx)
    return data["pairs"][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default="")
    ap.add_argument("--no-progress-secs", type=int, default=300)
    ap.add_argument("--hard-cap-secs", type=int, default=900)
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    exe = os.path.abspath(args.exe)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    missing_assets = [a for a in ASSET_GATES if not os.path.isfile(os.path.join(repo, a))]
    if missing_assets:
        print("[f350] FATAL missing Sponza asset gates: %s" % ", ".join(missing_assets), file=sys.stderr)
        sys.exit(2)
    if not os.path.isfile(exe):
        print("[f350] FATAL exe not found: %s" % exe, file=sys.stderr)
        sys.exit(2)

    # Verify frozen in-repo reference PPMs by SHA-256.
    for gname, cfg in REFS.items():
        ref_path = os.path.join(repo, cfg["rel"])
        if not os.path.isfile(ref_path):
            print("[f350] FATAL missing frozen reference: %s" % ref_path, file=sys.stderr)
            sys.exit(2)
        got = sha256_file(ref_path)
        if got != cfg["sha256"]:
            print("[f350] FATAL reference SHA mismatch for %s: got %s expected %s" % (
                cfg["rel"], got, cfg["sha256"]), file=sys.stderr)
            sys.exit(2)

    records = []
    rows = []
    all_ok = True

    for gname in ("mac-vulkan-gion", "mac-vulkan-gioff", "mac-vulkan-mode0"):
        cfg = REFS[gname]
        rec = run_group(gname, repo, exe, out_dir, args.no_progress_secs, args.hard_cap_secs)
        with open(os.path.join(out_dir, gname + ".stderr.log"), "rb") as fh:
            log = fh.read()
        rec["validation_enabled"] = (b"Initialized with validation layers enabled" in log
                                     and b"Debug messenger initialized." in log)
        rec["validation_errors"] = log.count(b"[Vulkan validation] ERROR:")
        rec["ray_modes"] = sorted({int(m) for m in re.findall(rb"\[LumenDDGI\] RaySampleMode = (\d+)", log)})
        expected_mode = 0 if gname == "mac-vulkan-mode0" else 7
        records.append(rec)

        row = {
            "group": gname,
            "label": cfg["label"],
            "exit_code": rec["exit_code"],
            "validation_enabled": rec["validation_enabled"],
            "validation_errors": rec["validation_errors"],
            "ray_modes": rec["ray_modes"],
            "elapsed_s": rec["elapsed_s"],
            "psnr_db": None,
            "ssim": None,
            "mean_diff": None,
            "max_diff": None,
            "luma_mean": None,
            "gate_db": cfg["gate_db"],
            "status": "FAIL",
            "reason": "",
        }
        if rec["exit_code"] != 0 or rec["watchdog"] or not rec["ppm_exists"]:
            row["reason"] = "exit=%s watchdog=%s ppm=%s" % (
                rec["exit_code"], rec["watchdog"], rec["ppm_exists"])
            all_ok = False
            rows.append(row)
            continue

        # Save standalone PNG + triptych PNG for human visual inspection.
        w, h, px = read_p6(rec["ppm_path"])
        luma = mean_luma(px)
        row["luma_mean"] = round(luma, 2)
        png_path = os.path.splitext(rec["ppm_path"])[0] + ".png"
        write_png(png_path, w, h, px)

        ref_path = os.path.join(repo, cfg["rel"])
        save_triptych(ref_path, rec["ppm_path"], os.path.join(out_dir, cfg["triptych"]))

        cmp_res = compare_pair_via_script(repo, ref_path, rec["ppm_path"])
        psnr = cmp_res["psnr_rgb_db"]
        ssim = cmp_res["ssim_luma_8x8block"]
        row["psnr_db"] = psnr
        row["ssim"] = round(ssim, 5)
        row["mean_diff"] = round(cmp_res["mean_abs_diff_rgb"], 3)
        row["max_diff"] = cmp_res["max_abs_diff_rgb"]

        non_black = luma >= 5.0
        psnr_pass = (psnr == float("inf")) or (psnr >= cfg["gate_db"])
        if (non_black and psnr_pass and rec["validation_enabled"] and not rec["validation_errors"]
                and rec["ray_modes"] == [expected_mode]):
            row["status"] = "PASS"
            row["reason"] = "non-black & PSNR >= %.1f dB" % cfg["gate_db"]
        else:
            row["status"] = "FAIL"
            reasons = []
            if rec["ray_modes"] != [expected_mode]:
                reasons.append("expected DDGI mode %d, observed %s" % (expected_mode, rec["ray_modes"]))
            if not rec["validation_enabled"]:
                reasons.append("Vulkan validation not confirmed")
            if rec["validation_errors"]:
                reasons.append("%d Vulkan validation error lines" % rec["validation_errors"])
            if not non_black:
                reasons.append("black frame (luma=%.2f)" % luma)
            if not psnr_pass:
                reasons.append("PSNR %.2f < %.1f dB" % (psnr, cfg["gate_db"]))
            row["reason"] = "; ".join(reasons)
            if cfg["gated"]:
                all_ok = False
        rows.append(row)

    with open(os.path.join(out_dir, "f350_gates.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)
    with open(os.path.join(out_dir, "f350_report.json"), "w", encoding="utf-8") as fh:
        json.dump({"all_ok": all_ok, "rows": rows}, fh, indent=2)

    lines = [
        "### Sponza f350 Visual Parity (MacMini M6 MoltenVK vs Frozen References)",
        "",
        "| Group | Exit | Time | Mean Luma | PSNR (dB) | SSIM (8x8) | Mean/Max Diff | Gate | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        psnr_s = "inf" if r["psnr_db"] == float("inf") else (
            "%.2f" % r["psnr_db"] if r["psnr_db"] is not None else "n/a")
        ssim_s = "%.5f" % r["ssim"] if r["ssim"] is not None else "n/a"
        diff_s = "%.3f / %s" % (r["mean_diff"], r["max_diff"]) if r["mean_diff"] is not None else "n/a"
        luma_s = "%.2f" % r["luma_mean"] if r["luma_mean"] is not None else "n/a"
        icon = "PASS" if r["status"] == "PASS" else "FAIL"
        lines.append("| %s | %s | %.1fs | %s | %s | %s | %s | >= %.1f dB | **%s** (%s) |" % (
            r["label"], r["exit_code"], r["elapsed_s"], luma_s, psnr_s, ssim_s,
            diff_s, r["gate_db"], icon, r["reason"]))
    lines.append("")
    lines.append("Triptych PNGs (`ref | macmini | 8x diff`) uploaded in artifact `macos-f350-parity`.")
    md = "\n".join(lines) + "\n"

    with open(os.path.join(out_dir, "f350_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md, flush=True)

    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as fh:
            fh.write("\n" + md)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
