"""CPU-only replay for the Vulkan P1 timing driver. Never launches the engine."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from Testing.DynamicGI import bench_bounce as bench
from Tools.RenderBaseline import run_p1_native as native


def timing_lines(sun=False):
    for frame in range(120, 720):
        yield (f"[FRAME_TIMING] frame={frame} timing_only=1 interval_ms=19 submit_ms=0.4 endframe_ms=0.1 "
               "render_cpu_ms=2 fence_ms=0.5 acquire_ms=0.2 acquire_ok=1 fence_valid=1")
        yield f"[DDGI_FAR_FRAME] native_frame={frame} near_count=220 far_count={2048 if sun else 0} far_policy=false"
        for name in (("FrameCommandBuffer",) if sun else ("FrameCommandBuffer", "WorldBounceReference")):
            yield (f"[VK_PASS_TIMESTAMP_AUDIT] source_frame={frame} pass={name} "
                   "occurrence=0 elapsed_ns=11500000 status=accepted")
    for tick in range(120, 721):
        yield f"[WorldGI.Displayed] id={tick} actual_ns={tick * 20000000}"


class TestP1Timing(unittest.TestCase):
    def test_plan_is_independent_aa_then_exactly_two_rounds_for_each_candidate(self):
        self.assertEqual(bench.p1_plan("A"), [("aa-1", "A"), ("aa-2", "A")])
        plan = bench.p1_plan("all")
        self.assertEqual(len(set(folder for folder, _ in plan)), 26)
        self.assertEqual([name for _, name in plan], ["A", "A"] + sum(
            (["A", b, b, "A"] * 2 for b in ("SC", "Nanite", "both")), []))
        windows = [{"case": case, "p95_ms": {"gpu": ms}}
                   for (_, case), ms in zip(bench.p1_plan("SC"), (10, 11, 10, 11, 11, 10, 10, 8, 8, 10))]
        first, second = bench.p1_comparisons(windows)["SC"]
        self.assertFalse(first["gpu"]["outside_aa_spread"])
        self.assertTrue(second["gpu"]["outside_aa_spread"])
        self.assertAlmostEqual(second["gpu"]["delta_pct"], -20)

    def test_measured_window_rejects_dropped_duplicate_and_nonfinite_samples(self):
        lines = list(timing_lines())
        def valid(data):
            return bench.read_measurements(data, 723, ["FrameCommandBuffer", "WorldBounceReference"],
                                           strict=True)["valid_frame_window"]
        self.assertTrue(valid(lines))
        for altered in (lines[1:], lines[:2] + lines[3:], lines + [lines[0]], lines + [lines[2]],
                        [lines[0].replace("render_cpu_ms=2", "render_cpu_ms=nan"), *lines[1:]],
                        [lines[0].replace("fence_valid=1", "fence_valid=0"), *lines[1:]],
                        lines + ["[VK_PASS_TIMESTAMP_AUDIT] status=capacity_overflow"]):
            self.assertFalse(valid(altered))

    def drive(self, root, options, mutate=lambda text: text, overlaps=(), telemetry=None):
        shader = root / "Engine/Graphics/Vulkan/shaders/test.spv"
        shader.parent.mkdir(parents=True, exist_ok=True)
        for path in (root / "host", root / "Sponza.model", shader):
            path.write_bytes(b"fixture")
        calls = []

        class Host:
            pid = 123
            returncode = None

            def __init__(self, command, *, cwd, env, stdout, stderr):
                calls.append(env)
                sc, nanite = env.get("PRIMAL_P1_SC"), env.get("PRIMAL_P1_NANITE")
                sun = "--p1-sun-legacy" in options
                legacy = sun and env["PRIMAL_VK_WORLD_LIGHTS"] == "0"
                actual = "0" if legacy else sc
                switch = (f"[P1] sc_requested={sc} sc_effective={actual} "
                          f"nanite_requested={nanite} nanite_effective={nanite}")
                lines = [
                    "[VulkanDevice] Picked physical device: Apple M4 Pro",
                    "[VulkanDevice] Driver: driver_id=14 name=MoltenVK",
                    "[VulkanDevice] Initialized (validation disabled).", "[P1] validation=0 timing=1",
                    "[Part30.4] Loaded 393 meshes from Sponza.model", "[Part30.4] Scene proxies: 393",
                    "[WorldGI.NativeExtent] image=1920x1080 desc=1920x1080", "[Pipeline] render=1920x1080",
                    "[Part37] IBL wired to pipeline",
                    f"[WorldLightFixture] loaded lights=1 file={env.get('PRIMAL_TEST_LIGHT_FILE')}",
                    f"[OfflineSDFMerger] Loaded cache: {env.get('PRIMAL_SDF_CACHE_PATH')} (108 MB)",
                ]
                if sun:
                    count = 0 if actual == "1" else 6
                    contract = {"passes": {"render": [1920, 1080], "shadow": {"map_resolution": 2048, "cascades": 4},
                                            "sc_atlas": {"size": 2048, "cards": 436},
                                            "ddgi": {"probe_counts": [14, 7, 9]}},
                                "exposure": {"ev": 0, "adapt_enabled": False}, "camera": {"view": [[1]]},
                                "direct_light_color": [3.0, 2.64, 2.16], "ddgi_probe_light_color": [4.5, 3.96, 3.24],
                                "sc_direct_scale": 50}
                    lines.extend([
                        f"[P1] sc_on_demand requested={sc} effective={actual} atlas_ledger_live={count} "
                        f"owner_live_handles={count} owner_live_bytes={count * 33554432}",
                        "[Part37] IBL wired to pipeline", "[SC_P4] indirect block: on=true gi_frame=0 warmup=90",
                        "[SurfaceCache] LightEval dispatch: 3172352 texels, 436 cards, 12392 groups",
                        "[SC_SHADOW] dispatching" if legacy else "[WorldSunBounds] digest=1234 bytes=21470752 generation=2",
                        "[SunContract] " + json.dumps(contract),
                        "[ScreenProbeGI] Initialized (grid: 240x135 = 32400 probes, 16 rays/probe, downsample=8)",
                    ])
                else:
                    lines.append("[WorldBounceReference] grid=30x17 cosine_samples=256 material=owner_card")
                lines.extend([switch, switch, *timing_lines(sun), f"clean exit at frame {env['SPONZA_MAX_FRAMES']}"])
                if env.get("SPONZA_CAM_SCRIPT") == "1":
                    lines.extend(f"[CamScript] frame={frame} phase={i}"
                                 for i, frame in enumerate((120, 240, 300, 360), 1))
                stdout.write(mutate("\n".join(lines)))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def poll(self):
                return self.returncode

            def wait(self, timeout):
                self.returncode = 0

        def fixtures(scene, cache, report):
            cache.write_bytes(b"sdf")
            report.update(sdf_sha256=native.digest(cache), lights_sha256=native.digest(native.V5_SUN))

        args = [str(root / "out"), "--binary", str(root / "host"), "--shader-root", str(root), *options]
        if "--p1-case" in options:
            args.extend(["--asset-dir", str(root)])
        default_telemetry = {"platform": "darwin", "gpu": {"device_pct": 4, "renderer_pct": 3, "tiler_pct": 1},
                             "power": {"power_source": "AC Power", "powermode": 0,
                                       "low_power_mode": False, "thermal_warning": False}}
        telemetry_patch = (nullcontext() if telemetry is False else
                           patch.object(bench, "sample_host_telemetry", return_value=telemetry or default_telemetry))
        with patch.object(native, "git", side_effect=["b" * 40, ""]), \
                patch.object(native, "prepare_v5_assets", side_effect=fixtures), \
                patch.object(bench.subprocess, "Popen", Host), patch.object(bench, "ROOT", root), \
                patch.object(bench, "other_engine_processes", return_value=list(overlaps)), \
                telemetry_patch, \
                patch.dict(bench.os.environ, {"PRIMAL_P1_TRACE": "should_not_write", "PRIMAL_P1_SC": "1",
                                              "PRIMAL_VK_WORLD_BOUNCE_SAMPLES": "256", "SPONZA_CAPTURE": "stale",
                                              "LUMEN_COMPARE_DIR": "stale", "VK_INSTANCE_LAYERS": "validation"}), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = bench.main(args)
        return code, calls

    def test_retry_preserves_whole_missing_display_window_only(self):
        options = ["--p1-case", "SC", "--p1-single", "--p1-window-attempts", "2"]
        with tempfile.TemporaryDirectory() as tmp:
            first = [True, False]
            def broken_clock(text):
                return text.replace("Displayed] id=130 ", "Dropped] id=130 ") if first.pop(0) else text
            root = Path(tmp)
            code, calls = self.drive(root, options, broken_clock)
            self.assertEqual((code, len(calls)), (0, 2))
            report = json.loads((root / "out/report.json").read_text())
            self.assertTrue(report["within_budget"])
            row = report["windows"][0]
            self.assertEqual(row["discarded"][0]["capture"], "single-SC")
            self.assertEqual(row["capture"], "single-SC-try2")
            self.assertTrue((root / "out/single-SC/metrics.json").exists())
            self.assertEqual(row["sample_counts"]["present"], 600)
            self.assertEqual(row["p99_ms"]["gpu"], 11.5)
        for bad, code in (("timing", 0), ("validation", 1)):
            with tempfile.TemporaryDirectory() as tmp:
                def change(text):
                    if bad == "timing":
                        return text.replace("elapsed_ns=11500000", "elapsed_ns=34000000")
                    return text + "\\n[Vulkan validation] ERROR: rejected"
                result, calls = self.drive(Path(tmp), options, change)
                self.assertEqual((result, len(calls)), (code, 1))
                if bad == "timing":
                    report = json.loads((Path(tmp) / "out/report.json").read_text())
                    self.assertFalse(report["within_budget"])

    def test_sun_freeze_rollup_and_noise_boundary(self):
        # 54c3e32f/bench-sun-legacy-abba-rollup.json. The first two entries
        # here are additional A/A controls and never enter either ABBA mean.
        ms = [31, 31, 34.337333, 35.586334, 35.615833, 35.469583,
              39.668584, 41.274916, 42.112333, 41.9405]
        windows = [dict(folder=f, case=c, mode=m, status="measured", policy={"fallback": []}, p95_ms={"gpu": v})
                   for (f, c, m), v in zip(bench.sun_plan("A"), ms)]
        result = bench.sun_comparisons(windows)["A"]
        self.assertEqual(result["gate"], "within_limit")
        self.assertAlmostEqual(result["rounds"][0]["delta_pct"], 1.9987288938534427)
        self.assertAlmostEqual(result["rounds"][1]["delta_pct"], 2.1788812137629203)
        windows[0]["p95_ms"]["gpu"] = 33
        self.assertEqual(bench.sun_comparisons(windows)["A"]["gate"], "needs_retest")
        for row in windows:
            row["p95_ms"]["gpu"] = 10.5 if row["mode"] == "probes" else 10
        self.assertEqual(bench.sun_comparisons(windows)["A"]["gate"], "within_limit")
        windows[8]["p95_ms"]["gpu"] += .001
        self.assertEqual(bench.sun_comparisons(windows)["A"]["gate"], "regression")
        with self.assertRaises(ValueError):
            bench.sun_comparisons(windows[:-1])

    def test_v5_budget_accepts_exact_30hz_vblank_and_rejects_drops(self):
        # 4 x 8.333333 ms = 33.333332 ms on a 120 Hz FIFO display is exact 30.000 FPS.
        self.assertEqual(bench.over_v5_budget({"cpu": 2.1, "gpu": 29.54, "present": 33.333166}), [])
        self.assertEqual(bench.over_v5_budget({"cpu": 2.1, "gpu": 33.34, "present": 33.333166}), ["gpu"])
        self.assertEqual(bench.over_v5_budget({"cpu": 2.1, "gpu": 29.54, "present": 41.666459}), ["present"])

    def test_darwin_telemetry_parsing_and_gpu_idle_gate(self):
        ioreg = (
            '"PerformanceStatistics" = {"Tiler Utilization %"=12,"Renderer Utilization %"=28,'
            '"Device Utilization %"=31}\n'
            '"PerformanceStatistics" = {"Tiler Utilization %"=20,"Renderer Utilization %"=41,'
            '"Device Utilization %"=42}\n'
        )
        self.assertEqual(bench.parse_darwin_gpu_utilization(ioreg),
                         {"device_pct": 42, "renderer_pct": 41, "tiler_pct": 20})
        self.assertIsNone(bench.parse_darwin_gpu_utilization("empty"))
        power = bench.parse_darwin_power(
            "Now drawing from 'AC Power'\n -InternalBattery-0 80%",
            " standby 1\n powermode 0\n",
            "Note: No thermal warning level has been recorded\n")
        self.assertEqual(power, {"power_source": "AC Power", "powermode": 0,
                                 "low_power_mode": False, "thermal_warning": False})
        throttled = bench.parse_darwin_power(
            "Now drawing from 'Battery Power'\n",
            " lowpowermode 1\n",
            "CPU_Speed_Limit = 80\nThermal_Level = 1\n")
        self.assertTrue(throttled["low_power_mode"])
        self.assertTrue(throttled["thermal_warning"])
        self.assertEqual(throttled["cpu_speed_limit"], 80)

        samples = [
            {"platform": "darwin", "gpu": {"device_pct": 65}, "power": power},
            {"platform": "darwin", "gpu": {"device_pct": 8}, "power": power},
            {"platform": "darwin", "gpu": {"device_pct": 6}, "power": power},
            {"platform": "darwin", "gpu": {"device_pct": 10}, "power": power},
        ]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(bench, "sample_host_telemetry", side_effect=samples), \
                patch.object(bench.time, "sleep") as mocked_sleep:
            root = Path(tmp)
            code, calls = self.drive(root, ["--p1-case", "SC", "--p1-single", "--p1-gpu-idle-max", "15"],
                                     telemetry=False)
            self.assertEqual((code, len(calls)), (0, 1))
            mocked_sleep.assert_called_once_with(2)
            report = json.loads((root / "out/report.json").read_text())
            self.assertEqual(report["host_telemetry_summary"]["max_pre_gpu_device_pct"], 6)
            self.assertEqual(report["host_telemetry_summary"]["max_post_gpu_device_pct"], 10)
            self.assertFalse(report["host_telemetry_summary"]["any_thermal_warning"])
            run_json = json.loads((root / "out/single-SC/run.json").read_text())
            self.assertEqual(run_json["hardware_window"]["host_telemetry"]["pre_window"]["gpu"]["device_pct"], 6)

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(bench, "sample_host_telemetry",
                             return_value={"platform": "darwin", "gpu": {"device_pct": 90}, "power": power}), \
                patch.object(bench.time, "monotonic", side_effect=[0.0, 10.0]), \
                patch.object(bench.time, "sleep"):
            root = Path(tmp)
            code, calls = self.drive(root, ["--p1-case", "SC", "--p1-single", "--p1-gpu-idle-max", "15",
                                            "--p1-timeout", "5"], telemetry=False)
            self.assertEqual((code, len(calls)), (1, 0))
            report = json.loads((root / "out/report.json").read_text())
            self.assertIn("host GPU utilization stayed at 90%", report["reason"])

    def test_idle_streak_restarts_after_gpu_spike(self):
        samples = [{"gpu": {"device_pct": value}} for value in (0, 85, 12, 10, 8)]
        with patch.object(bench, "sample_host_telemetry", side_effect=samples), patch.object(bench.time, "sleep"):
            self.assertEqual(bench.wait_for_idle_window(30, 60, check_engines=False, consecutive=3), 8)

    def test_sun_two_rounds_and_explicit_legacy_sc_fallback(self):
        self.assertEqual(len(bench.sun_plan("all")), 40)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, calls = self.drive(root, ["--p1-case", "both", "--p1-sun-legacy"])
            report = json.loads((root / "out/report.json").read_text())
            self.assertEqual(code, 0, report.get("reason"))
            self.assertEqual([c["PRIMAL_VK_WORLD_LIGHTS"] for c in calls], list("0001100110"))
            self.assertEqual(report["comparisons"]["both"]["legacy_fallback"], ["SC"])
            self.assertEqual(report["comparisons"]["both"]["probes_fallback"], [])
            self.assertEqual(report["comparisons"]["both"]["gate"], "within_limit")
            self.assertFalse(report["p1_signed_off"])
            for cfg, window in zip(calls, report["windows"]):
                self.assertEqual(cfg["PRIMAL_VK_WORLD_BOUNCE_SPACING"], "16")
                self.assertEqual(cfg["PRIMAL_GI_FIXED_SCALE"], "0.25")
                self.assertEqual(cfg["PRIMAL_VK_BOUNCE_TIMESTAMPS"], "1")
                self.assertEqual(window["near_far_updates"], {"(220, 2048)": 600})
                self.assertNotIn("bounce", window["p95_ms"])
                for key in ("PRIMAL_P1_TRACE", "PRIMAL_VK_WORLD_BOUNCE_SAMPLES", "PRIMAL_VK_WORLD_BOUNCE_REUSE",
                            "PRIMAL_SC_BUDGET", "PRIMAL_SC_RADIOSITY_STRIDE", "PRIMAL_GI_VIS_DIVISOR",
                            "LUMEN_COMPARE_DIR", "VK_INSTANCE_LAYERS", "SPONZA_CAPTURE", "SPONZA_CAM_SCRIPT"):
                    self.assertNotIn(key, cfg)
                for suffix in ("RECEIVER_CACHE", "SCREEN_CACHE", "DEPTH_REUSE", "INTERVALS"):
                    self.assertEqual(cfg.get("PRIMAL_VK_SUN_" + suffix), "1" if window["mode"] == "probes" else None)

    def test_sun_requires_actual_producers_matching_work_and_policies(self):
        for mode, old, new in (
                ("legacy", "sc_effective=0", "sc_effective=1"),
                ("legacy", "[SC_SHADOW] dispatching", "[WorldSunBounds] digest=1 bytes=16 generation=2"),
                ("legacy", "owner_live_handles=6", "owner_live_handles=0"),
                ("probes", "sc_effective=1", "sc_effective=0"),
                ("probes", "nanite_effective=1", "nanite_effective=0"),
                ("probes", "bytes=21470752", "bytes=0"),
                ("probes", "near_count=220", "near_count=219"),
                ("probes", "far_count=2048", "far_count=0"),
                ("probes", "16 rays/probe", "8 rays/probe"),
                ("probes", "Loaded 393 meshes", "Loaded 392 meshes"),
                ("probes", '"sc_direct_scale": 50', '"sc_direct_scale": 5'),
                ("probes", "timing_only=1", "timing_only=0"),
                ("probes", "validation=0", "validation=1"),
                ("probes", "clean exit", "[WorldBounceReference] grid=30x17\nclean exit"),
                ("probes", "clean exit", "[LUMEN_COMPARE]\nclean exit"),
                ("probes", "clean exit", "VUID-vkCmdDraw\nclean exit"),
                ("probes", "clean exit", "[DDGI_FAR_FRAME] native_frame=200 near_count=220 far_count=2048\nclean exit")):
            with self.subTest(mode=mode, old=old), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                code, _ = self.drive(root, ["--p1-case", "both", "--p1-sun-legacy", "--p1-single", "--mode", mode],
                                     lambda text: text.replace(old, new))
                report = json.loads((root / "out/report.json").read_text())
                self.assertEqual((code, report["status"]), (1, "failed"))
                self.assertNotIn("comparisons", report)
                if mode == "probes" and old == "sc_effective=1":
                    self.assertEqual(report["windows"][0]["policy"]["fallback"], ["SC"])

    def test_sun_regression_is_not_averaged_away(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def regress(text):
                return text.replace("elapsed_ns=11500000", "elapsed_ns=12100000") if "WorldSunBounds" in text else text
            code, calls = self.drive(root, ["--p1-case", "A", "--p1-sun-legacy"], regress)
            report = json.loads((root / "out/report.json").read_text())
            self.assertEqual((code, len(calls), report["status"]), (1, 10, "failed"))
            self.assertEqual(report["comparisons"]["A"]["gate"], "regression")

    def test_sun_forbids_profile_drift_and_mislabelled_single_windows(self):
        for extra in (["--mode", "256"], ["--moving-camera"], ["--p1-single"], ["--mode", "legacy"],
                      ["--spacing", "64"], ["--reuse"], ["--frames", "250"], ["--profile", "passes"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.main(["out", "--binary", "host", "--p1-case", "A", "--p1-sun-legacy", *extra])

    def test_capture_reuses_legacy_parser_and_separates_traffic_from_gpu_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, calls = self.drive(root, ["--p1-case", "SC", "--moving-camera"])
            result = json.loads((root / "out/report.json").read_text())
            self.assertEqual(code, 0, result.get("reason"))
            self.assertEqual(len(calls), 10)
            self.assertTrue(all("PRIMAL_P1_TRACE" not in env and env["PRIMAL_P1_TIMING"] == "1"
                                and env["SPONZA_CAM_SCRIPT"] == "1" for env in calls))
            self.assertEqual(result["trajectory"], "moving")
            self.assertEqual(result["aa_spread_ms"]["gpu"], 0)
            self.assertEqual(result["windows"][0]["p95_ms"], {"cpu": 2, "gpu": 11.5, "bounce": 11.5, "present": 20})
            self.assertFalse(result["p1_signed_off"])
            self.assertFalse((root / "out/v5-sdf.cache").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "EngineTest/assets").mkdir(parents=True)
            (root / "EngineTest/assets/Sponza.model").write_bytes(b"fixture")
            code, calls = self.drive(root, ["--mode", "legacy", "--frames", "124"])
            self.assertIsNone(code)
            self.assertNotIn("PRIMAL_P1_TIMING", calls[0])
            self.assertNotIn("PRIMAL_P1_SC", calls[0])
            self.assertEqual(json.loads((root / "out/metrics.json").read_text())["expected"], 1)

    def test_missing_strategy_display_or_exclusivity_retains_failed_window(self):
        for marker, overlaps in (("sc_effective=1", ()), ("validation=0 timing=1", ()),
                                 ("[WorldGI.Displayed] id=250 ", ()), ("source_frame=123 ", ()),
                                 ("", ("456 TestModularPipeline",))):
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                code, calls = self.drive(root, ["--p1-case", "SC", "--p1-single"],
                                         lambda text: text.replace(marker, "missing ", 1), overlaps)
                result = json.loads((root / "out/report.json").read_text())
                self.assertEqual(code, 1)
                self.assertEqual(result["status"], "failed")
                self.assertIn("reason", result)
                self.assertEqual(len(calls), 1)
                self.assertTrue((root / "out/single-SC/render.log").is_file())
                self.assertNotIn("comparisons", result)


if __name__ == "__main__":
    unittest.main()
