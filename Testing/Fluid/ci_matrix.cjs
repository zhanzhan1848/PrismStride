"use strict";

function macLabels(vars) {
  const labels = ["self-hosted", "Vulkan", "macOS", "ARM64", "M6", "MacMini", "Metal"];
  const extra = vars.FLUID_MACOS_RUNNER?.trim();
  if (extra && !labels.some(label => label.toLowerCase() === extra.toLowerCase())) {
    labels.push(extra);
  }
  return labels;
}

function hasIdleMacRunner(runners, vars = {}) {
  if (!Array.isArray(runners)) return false;
  const required = macLabels(vars).map(label => label.toLowerCase());
  return runners.some(runner => {
    if (runner?.os?.toLowerCase() !== "macos" || runner.status !== "online" ||
        runner.busy !== false || !Array.isArray(runner.labels)) return false;
    const labels = runner.labels.map(label => label?.name?.toLowerCase());
    return required.every(label => labels.includes(label));
  });
}

function buildFluidMatrix(macAvailable, vars = {}) {
  const include = [{
    platform: "windows", name: "Windows · D3D12 and Vulkan",
    runner: ["self-hosted", "Windows", "X64", "D3D12", "Vulkan"],
    backends: "D3D12 Vulkan", policy: "hardware",
  }];
  if (macAvailable === true) {
    const backends = vars.FLUID_MACOS_BACKENDS?.trim() || "Metal";
    include.push({
      platform: "macos", name: `macOS · ${backends}`, runner: macLabels(vars),
      backends, policy: "hardware",
    });
  }
  const linuxRunner = vars.FLUID_LINUX_GPU_RUNNER?.trim();
  include.push({
    platform: "linux", name: linuxRunner ? "Linux · hardware Vulkan" : "Linux · Vulkan software smoke",
    runner: linuxRunner || "ubuntu-24.04", backends: "Vulkan", policy: linuxRunner ? "hardware" : "software",
  });
  return { include };
}

module.exports = { hasIdleMacRunner, buildFluidMatrix };
