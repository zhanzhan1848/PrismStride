"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { hasIdleMacRunner, buildFluidMatrix } = require("./ci_matrix.cjs");

const DEFAULT_MAC_LABELS = ["self-hosted", "Vulkan", "macOS", "ARM64", "M6", "MacMini", "Metal"];

const mac = {
  os: "macos", status: "online", busy: false,
  labels: ["Self-Hosted", "Vulkan", "macOS", "ARM64", "M6", "MacMini", "Metal", "M2-Lab"].map(name => ({ name })),
};

test("match every required label on the same online idle macOS runner", () => {
  assert.equal(hasIdleMacRunner([mac]), true);
  const vars = { FLUID_MACOS_RUNNER: "m2-lab" };
  assert.equal(hasIdleMacRunner([{ ...mac, busy: true }, mac], vars), true);
  for (const runners of [
    null, [], [{ ...mac, status: "offline" }], [{ ...mac, busy: true }],
    [{ ...mac, busy: undefined }], [{ ...mac, os: "linux" }], [{ ...mac, labels: [] }],
    [{ ...mac, labels: mac.labels.slice(1) }], [{ ...mac, labels: mac.labels.slice(0, 2) }],
    [{ ...mac, labels: mac.labels.slice(0, 2) }, { ...mac, labels: mac.labels.slice(-1) }],
  ]) assert.equal(hasIdleMacRunner(runners, vars), false);
});

test("unavailable inventory omits macOS and preserves Windows and Linux", () => {
  for (const unavailable of [false, undefined, "false", "true"]) {
    const { include } = buildFluidMatrix(unavailable);
    assert.deepEqual(include.map(job => job.platform), ["windows", "linux"]);
    assert.deepEqual(include[0].runner, ["self-hosted", "Windows", "X64", "D3D12", "Vulkan"]);
    assert.equal(include[1].runner, "ubuntu-24.04");
    assert.equal(include[1].policy, "software");
  }
});

test("hardware jobs keep their selectors, backends and evidence policy", () => {
  const select = (vars, platform) => buildFluidMatrix(true, vars).include.find(job => job.platform === platform);
  assert.deepEqual(select({}, "macos").runner, DEFAULT_MAC_LABELS);
  assert.equal(select({}, "macos").backends, "Metal");
  assert.deepEqual(select({ FLUID_MACOS_RUNNER: "MACOS" }, "macos").runner, DEFAULT_MAC_LABELS);
  const vars = { FLUID_MACOS_RUNNER: "m2-lab", FLUID_MACOS_BACKENDS: "Metal Vulkan Dawn",
                 FLUID_LINUX_GPU_RUNNER: "linux-gpu" };
  const apple = select(vars, "macos");
  assert.deepEqual(apple.runner, [...DEFAULT_MAC_LABELS, "m2-lab"]);
  assert.equal(apple.backends, "Metal Vulkan Dawn");
  assert.equal(apple.policy, "hardware");
  assert.equal(select(vars, "linux").runner, "linux-gpu");
  assert.equal(select(vars, "linux").policy, "hardware");
});
