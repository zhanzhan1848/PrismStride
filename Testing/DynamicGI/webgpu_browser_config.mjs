import {execFileSync} from 'node:child_process';
import fs from 'node:fs';
import {createReadStream} from 'node:fs';
import {readFile, stat} from 'node:fs/promises';
import http from 'node:http';
import {extname, resolve, sep} from 'node:path';
import {Readable} from 'node:stream';
import {setTimeout as delay} from 'node:timers/promises';

export const EXPECTED_MODE12_SPP = {
    high: 256,
    balanced: 128,
    constrained: 64,
};

export const MODE_RUN_STATUS = Object.freeze({
    HARDWARE_VERIFIED: 'hardware_verified',
    SOFTWARE_ONLY: 'software_only',
    UNAVAILABLE: 'unavailable',
    FAILED: 'failed',
});

export function getModeTimeouts({
    adapterClass = null,
    env = process.env,
} = {}) {
    const isSoftware = adapterClass?.adapterKind === 'software';
    const parseMs = (val, fallback) => {
        const n = Number(val);
        return Number.isFinite(n) && n >= 1000 ? Math.floor(n) : fallback;
    };
    return {
        probeTimeoutMs: parseMs(env.PRIMAL_WEBGPU_PROBE_TIMEOUT_MS, 15000),
        reportTimeoutMs: parseMs(env.PRIMAL_WEBGPU_REPORT_TIMEOUT_MS, env.PRIMAL_P7_PRESSURE === '1'
            ? (Number(env.PRIMAL_P7_SECONDS ?? 600) + 150) * 1000 : isSoftware ? 65000 : 90000),
        liveTimeoutMs: parseMs(env.PRIMAL_WEBGPU_LIVE_TIMEOUT_MS, isSoftware ? 20000 : 30000),
    };
}

export function computeWebGPUBrowserBudget({
    modeCount = 6,
    adapterClass = null,
    env = process.env,
} = {}) {
    const count = Math.max(1, Math.floor(Number(modeCount) || 6));
    const timeouts = getModeTimeouts({adapterClass, env});
    const devToolsStartupMs = 30000;
    const adapterProbeMaxMs = 2 * timeouts.probeTimeoutMs;
    const sessionTeardownMs = 10000;
    const jitterHeadroomPerModeMs = 60000;

    const initialProbeBudgetMs =
        devToolsStartupMs + timeouts.probeTimeoutMs + adapterProbeMaxMs + sessionTeardownMs;
    const perModeBudgetMs =
        devToolsStartupMs +
        timeouts.probeTimeoutMs +
        adapterProbeMaxMs +
        timeouts.reportTimeoutMs +
        timeouts.liveTimeoutMs +
        sessionTeardownMs;
    const computedTotalMs =
        initialProbeBudgetMs + count * (perModeBudgetMs + jitterHeadroomPerModeMs);

    const parseOverrideMs = (val, minMs, fallback) => {
        const n = Number(val);
        return Number.isFinite(n) && n >= minMs ? Math.floor(n) : fallback;
    };
    const totalModesBudgetMs = parseOverrideMs(env.PRIMAL_WEBGPU_TOTAL_BUDGET_MS, 10000, computedTotalMs);
    const shutdownTimeoutMs = parseOverrideMs(env.PRIMAL_WEBGPU_SHUTDOWN_TIMEOUT_MS, 100, 5000);
    const teardownAndReceiptMinutes = 2;
    const ciSetupAndArtifactBufferMinutes = 15;
    const recommendedJobTimeoutMinutes =
        Math.ceil(totalModesBudgetMs / 60000) + teardownAndReceiptMinutes + ciSetupAndArtifactBufferMinutes;

    return {
        modeCount: count,
        timeouts,
        devToolsStartupMs,
        adapterProbeMaxMs,
        sessionTeardownMs,
        jitterHeadroomPerModeMs,
        initialProbeBudgetMs,
        perModeBudgetMs,
        totalModesBudgetMs,
        shutdownTimeoutMs,
        teardownAndReceiptMinutes,
        ciSetupAndArtifactBufferMinutes,
        recommendedJobTimeoutMinutes,
    };
}

export function getChromeExecutableCandidates({
    platform = process.platform,
    env = process.env,
} = {}) {
    const candidates = [];
    const seen = new Set();
    const pushUnique = (p) => {
        if (!p || typeof p !== 'string') return;
        const trimmed = p.trim();
        if (!trimmed || seen.has(trimmed)) return;
        seen.add(trimmed);
        candidates.push(trimmed);
    };

    if (env.CHROME_BIN && env.CHROME_BIN.trim()) {
        pushUnique(env.CHROME_BIN);
    }

    if (platform === 'darwin') {
        pushUnique('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
    } else if (platform === 'win32') {
        const pf = env.PROGRAMFILES || env.ProgramFiles || 'C:\\Program Files';
        const pf86 = env['PROGRAMFILES(X86)'] || env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)';
        const localApp = env.LOCALAPPDATA || '';
        pushUnique(`${pf}\\Google\\Chrome\\Application\\chrome.exe`);
        pushUnique(`${pf86}\\Google\\Chrome\\Application\\chrome.exe`);
        if (localApp) {
            pushUnique(`${localApp}\\Google\\Chrome\\Application\\chrome.exe`);
        }
        const pathVar = env.PATH || env.Path || '';
        for (const rawDir of pathVar.split(';')) {
            const dir = rawDir.trim().replace(/^"+|"+$/g, '').replace(/[\\\/]+$/, '');
            if (!dir) continue;
            pushUnique(`${dir}\\chrome.exe`);
            pushUnique(`${dir}\\chrome`);
        }
        pushUnique(`${pf}\\Microsoft\\Edge\\Application\\msedge.exe`);
    } else {
        pushUnique('/usr/bin/google-chrome');
        pushUnique('/usr/bin/google-chrome-stable');
        pushUnique('/usr/bin/chromium');
        pushUnique('/usr/bin/chromium-browser');
        const pathVar = env.PATH || '';
        for (const rawDir of pathVar.split(':')) {
            const dir = rawDir.trim().replace(/\/+$/, '');
            if (!dir) continue;
            pushUnique(`${dir}/google-chrome`);
            pushUnique(`${dir}/chrome`);
        }
    }

    return candidates;
}

export function resolveChromeExecutable({
    platform = process.platform,
    env = process.env,
    existsSync = fs.existsSync,
} = {}) {
    if (env.CHROME_BIN && env.CHROME_BIN.trim()) {
        return env.CHROME_BIN.trim();
    }

    const candidates = getChromeExecutableCandidates({platform, env});
    for (const candidate of candidates) {
        if (existsSync(candidate)) {
            return candidate;
        }
    }
    return candidates[0];
}

export function buildChromeArgs({
    platform = process.platform,
    profile,
    windowSize = '1440,900',
    visible = false,
    angleBackend = process.env.PRIMAL_WEBGPU_ANGLE || '',
} = {}) {
    const args = [
        ...(visible ? ['--no-first-run', '--no-default-browser-check', '--window-position=40,60']
                    : ['--headless=new', '--no-sandbox']),
        '--disable-dev-shm-usage',
        '--enable-unsafe-webgpu',
    ];

    if (platform === 'darwin') {
        args.push(`--use-angle=${angleBackend || 'metal'}`);
    } else if (platform === 'win32') {
        args.push(`--use-angle=${angleBackend || 'd3d11'}`);
    } else {
        args.push(`--use-angle=${angleBackend || 'vulkan'}`);
        args.push('--enable-features=Vulkan');
    }

    args.push(
        `--window-size=${windowSize}`,
        '--remote-debugging-port=0',
        '--user-data-dir=' + profile,
        'about:blank',
    );
    return args;
}

export const P0_DEFAULT_RESOLUTION = '1440x900';
export const DIAGNOSTIC_RESOLUTION = '256x144';

export function parseResolution(raw, {fallback = null} = {}) {
    if (raw === undefined || raw === null || raw === '') {
        return fallback;
    }
    const text = String(raw).trim().toLowerCase();
    const match = /^(\d+)\s*[x×]\s*(\d+)$/.exec(text);
    if (!match) {
        return null;
    }
    const width = Number(match[1]);
    const height = Number(match[2]);
    if (!(width > 0 && height > 0)) {
        return null;
    }
    return {width, height, label: `${width}x${height}`};
}

export function isDiagnosticResolution(resolution) {
    if (!resolution) return false;
    const label = typeof resolution === 'string' ? resolution : resolution.label;
    return String(label) === DIAGNOSTIC_RESOLUTION;
}

export function buildModeRuns({
    modes = [12, 11],
    tiers = ['high', 'balanced', 'constrained'],
    sppOverride = null,
    resolution = null,
} = {}) {
    const runs = [];
    const parsedRes = typeof resolution === 'string' ? parseResolution(resolution) : resolution;
    for (const mode of modes) {
        for (const tier of tiers) {
            const defaultSpp = Number(mode) === 12 ? (EXPECTED_MODE12_SPP[tier] ?? null) : null;
            const expectedSpp = Number(mode) === 12
                ? (sppOverride !== null && sppOverride !== undefined ? Number(sppOverride) : defaultSpp)
                : null;
            runs.push({
                mode: Number(mode),
                tier,
                scene: Number(mode) === 11 ? 'sponza' : 'world_gi',
                expectedSpp,
                resolution: parsedRes ? parsedRes.label : null,
                width: parsedRes ? parsedRes.width : null,
                height: parsedRes ? parsedRes.height : null,
                diagnostic: Boolean(parsedRes && isDiagnosticResolution(parsedRes)),
            });
        }
    }
    return runs;
}

export function buildDiagnosticConfig({
    resolution = null,
    spp = null,
    tiers = [],
    modes = [],
    enabled = null,
} = {}) {
    const parsedRes = typeof resolution === 'string' ? parseResolution(resolution) : resolution;
    const singleTier = Array.isArray(tiers) && tiers.length > 0 && tiers.length < 3;
    const customSpp = spp !== null && spp !== undefined
        && ![EXPECTED_MODE12_SPP.constrained, EXPECTED_MODE12_SPP.balanced, EXPECTED_MODE12_SPP.high]
            .includes(Number(spp));
    const shouldMark = enabled === true
        || isDiagnosticResolution(parsedRes)
        || singleTier
        || customSpp;
    if (!shouldMark) {
        return null;
    }
    return {
        enabled: true,
        resolution: parsedRes ? parsedRes.label : null,
        width: parsedRes ? parsedRes.width : null,
        height: parsedRes ? parsedRes.height : null,
        spp: spp === null || spp === undefined ? null : Number(spp),
        tiers: [...tiers],
        modes: modes.map(Number),
        note: 'diagnostic config (not P0 spec)',
    };
}

export function parseVerifyBrowserArgs(argv = [], {env = process.env} = {}) {
    const deployDir = argv[0] || '/tmp/agy-webgpu-deploy';
    const outDir = argv[1] || '/tmp/agy-webgpu-out';
    const tiers = (argv[2] || 'high,balanced,constrained').split(',').filter(Boolean);
    const modes = (argv[3] || '12,11').split(',').filter(Boolean).map(Number);

    const envResolution = env.PRIMAL_WEBGPU_RESOLUTION || env.PRIMAL_WEBGPU_SIZE || '';
    const argResolution = argv[4] || '';
    const resolution = parseResolution(argResolution || envResolution);

    let sppOverride = null;
    const envSpp = env.PRIMAL_WEBGPU_SPP || env.PRIMAL_WORLD_BOUNCE_SAMPLES || '';
    const argSpp = argv[5];
    const sppRaw = argSpp !== undefined && argSpp !== '' ? argSpp : envSpp;
    if (sppRaw !== undefined && sppRaw !== null && String(sppRaw).trim() !== '') {
        const n = Number(sppRaw);
        if (Number.isFinite(n) && n > 0) {
            sppOverride = Math.floor(n);
        }
    }

    const diagnosticConfig = buildDiagnosticConfig({
        resolution,
        spp: sppOverride,
        tiers,
        modes,
        enabled: env.PRIMAL_WEBGPU_DIAGNOSTIC === '1' || undefined,
    });

    return {
        deployDir,
        outDir,
        tiers,
        modes,
        resolution,
        sppOverride,
        diagnosticConfig,
        windowSize: resolution ? `${resolution.width},${resolution.height}` : '1440,900',
    };
}

export function buildModeRunUrl(baseUrl, runSpec, {
    sponzaWorldGI = false,
    p1Lifecycle = false,
    p4Wlg2 = false,
    p5bFallback = false,
    p6VT = false,
    p7Seconds = null,
    resolution = null,
    sppOverride = null,
} = {}) {
    const url = new URL(`${baseUrl}/wasm.html`);
    url.searchParams.set('mode', String(runSpec.mode));
    url.searchParams.set('tier', String(runSpec.tier));
    if (p4Wlg2) url.searchParams.set('p4_wlg2', '1');
    if (p5bFallback) url.searchParams.set('p5b_fallback', '1');
    if (p6VT) url.searchParams.set('p6_vt', '1');
    if (p7Seconds !== null) {
        url.searchParams.set('p7_pressure', '1');
        url.searchParams.set('p7_seconds', String(p7Seconds));
    }
    if (runSpec.mode === 11 && (sponzaWorldGI || p4Wlg2)) url.searchParams.set('world_gi', '1');
    if ((p1Lifecycle || p4Wlg2) && runSpec.mode === 11) {
        if (p1Lifecycle && !sponzaWorldGI) throw new Error('P1 lifecycle requires Sponza World GI');
        // Reuse the queue completion path without running the P1 lifecycle transitions for P4.
        url.searchParams.set('p1_mode11', '1');
        if (p1Lifecycle && runSpec.tier === 'balanced') url.searchParams.set('p1_lifecycle', '1');
    }
    const res = runSpec.resolution
        ? parseResolution(runSpec.resolution)
        : (typeof resolution === 'string' ? parseResolution(resolution) : resolution);
    if (res) {
        url.searchParams.set('width', String(res.width));
        url.searchParams.set('height', String(res.height));
    }
    const spp = runSpec.expectedSpp ?? sppOverride;
    if (spp !== null && spp !== undefined) {
        url.searchParams.set('spp', String(spp));
    }
    if (runSpec.diagnostic || (res && isDiagnosticResolution(res))) {
        url.searchParams.set('diagnostic', '1');
    }
    return url.toString();
}

const SOFTWARE_ADAPTER_RE = /swiftshader|llvmpipe|lavapipe|software|basic render|warp|cpu/i;

export function classifyWebGPUAdapter(adapterInfo) {
    if (!adapterInfo) {
        return {
            adapterKind: 'none',
            adapterName: 'none',
            qualificationStatus: 'unavailable',
        };
    }

    const info = adapterInfo.info || {};
    const parts = [info.description, info.device, info.vendor, info.architecture]
        .map(v => (typeof v === 'string' ? v.trim() : ''))
        .filter(Boolean);
    const adapterName = info.description?.trim() || info.device?.trim() || parts.join(' ') || 'unknown-webgpu-adapter';
    const combined = parts.join(' ');
    const isSoftware = Boolean(adapterInfo.isFallbackAdapter) || SOFTWARE_ADAPTER_RE.test(combined);

    return {
        adapterKind: isSoftware ? 'software' : 'hardware',
        adapterName,
        qualificationStatus: isSoftware ? 'software_only' : 'hardware',
    };
}

// Each mode starts a new browser. A hardware preflight cannot certify a later process.
export function checkModeAdapter(preflight, current, requireHardware) {
    const expected = classifyWebGPUAdapter(preflight);
    const actual = classifyWebGPUAdapter(current);
    if (!current || (requireHardware && actual.adapterKind !== 'hardware')) {
        throw new Error('WebGPU mode requires hardware, got ' + actual.adapterKind + ' ' + actual.adapterName);
    }
    const identity = ['vendor', 'architecture', 'device', 'description'];
    if (actual.adapterKind !== expected.adapterKind || actual.adapterName !== expected.adapterName ||
        identity.some(key => (current.info?.[key] || '') !== (preflight?.info?.[key] || ''))) {
        throw new Error('WebGPU adapter changed between preflight and mode: ' +
            expected.adapterName + ' -> ' + actual.adapterName);
    }
    return {...actual, isFallbackAdapter: Boolean(current.isFallbackAdapter), info: current.info || {}};
}

// Installed through CDP before the WASM page runs. Emdawnwebgpu requests a
// GPUDevice from GPUAdapter. Observe only fulfilled requests and return the
// original promise, leaving selection, limits and device creation untouched.
function observeEngineDevices() {
    const devices = [];
    Object.defineProperty(window, '__PRIMAL_DEVICE_ADAPTERS', {value: devices});
    const proto = globalThis.GPUAdapter?.prototype;
    const request = proto?.requestDevice;
    if (!request) return;
    proto.requestDevice = function (...args) {
        const pending = Reflect.apply(request, this, args);
        pending.then(device => {
            const info = device.adapterInfo ?? this.info;
            devices.push({
                source: device.adapterInfo ? 'GPUDevice.adapterInfo' : 'GPUAdapter.requestDevice',
                maxStorageBuffersPerShaderStage: device.limits?.maxStorageBuffersPerShaderStage,
                info: info ? {vendor: info.vendor, architecture: info.architecture,
                    device: info.device, description: info.description} : null,
                isFallbackAdapter: info?.isFallbackAdapter ?? this.info?.isFallbackAdapter ??
                    this.isFallbackAdapter ?? null,
            });
        }, () => {});
        return pending;
    };
}

export function buildEngineAdapterObserver() {
    return '(' + observeEngineDevices.toString() + ')()';
}

export function checkEngineAdapter(probe, devices) {
    if (!Array.isArray(devices) || devices.length !== 1) {
        throw new Error('Expected one successful engine GPUDevice request');
    }
    const selected = devices[0];
    const info = selected?.info;
    if (!['GPUDevice.adapterInfo', 'GPUAdapter.requestDevice'].includes(selected?.source) ||
        probe?.isFallbackAdapter !== false || selected?.isFallbackAdapter !== false ||
        !(info?.description?.trim() || info?.device?.trim() || (info?.vendor?.trim() && info?.architecture?.trim()))) {
        throw new Error('No comparable, non-fallback engine GPU adapter identity');
    }
    return {...checkModeAdapter(probe, selected, true), source: selected.source,
        maxStorageBuffersPerShaderStage: selected.maxStorageBuffersPerShaderStage};
}

// All mode/tier pairs use independent Chrome processes. Only Balanced Sponza
// changes its output surface and Fusion inputs within the same device.
function validateP1Lifecycle(report) {
    const proof = report?.p1Lifecycle;
    if (proof?.scope !== 'mode11-output-and-fusion' || !Array.isArray(proof.frames) ||
        proof.frames.length !== 15 || !Number.isInteger(report.framesRendered) || report.framesRendered < 108 ||
        report.width !== 1280 || report.height !== 720 ||
        report.internalWidth !== 2560 || report.internalHeight !== 1440) {
        return 'Missing P1 Sponza output and Fusion lifecycle';
    }
    const handle = h => typeof h === 'string' && /^(0|[1-9][0-9]{0,19})$/.test(h) &&
        BigInt(h) < 0xffffffffffffffffn;
    const world = proof.frames[0]?.world;
    const slots = new Set();
    const fusion = new Set([world]);
    for (const [i, row] of proof.frames.entries()) {
        const small = i >= 3 && i < 12;
        if (row?.frame !== 90 + i || row.slot !== i % 3 || row.indirectActive !== true ||
            row.width !== (small ? 960 : 1280) || row.height !== (small ? 540 : 720) ||
            row.canvasWidth !== row.width || row.canvasHeight !== row.height) {
            return 'P1 resize, recovery or active tile evidence missing at observation ' + i;
        }
        const fallback = i >= 6 && i < 9;
        if (!handle(row.world) || row.world !== world || !handle(row.ddgi) || !handle(row.spgi) ||
            (fallback ? new Set([world, row.ddgi, row.spgi]).size !== 3 :
                (row.ddgi !== world || row.spgi !== world))) {
            return 'P1 Fusion input switch or recovery missing at observation ' + i;
        }
        fusion.add(row.ddgi);
        fusion.add(row.spgi);
        for (const key of ['noDirect', 'indirect']) {
            const atlas = row[key];
            if (!handle(atlas?.handle) || atlas.format !== 'rgba16f' || atlas.width !== 2048 || atlas.height !== 2048 ||
                atlas.logicalBytes !== atlas.width * atlas.height * 8 ||
                atlas.handle !== proof.frames[row.slot][key].handle) {
                return 'Invalid P1 ' + key + ' atlas at observation ' + i;
            }
            slots.add(atlas.handle);
        }
    }
    if (slots.size !== 6 || [...slots].some(h => fusion.has(h))) return 'Aliased P1 Dawn textures';
    return '';
}

export function validateSessionAndReport(runSpec, {sessionState, report, validationErrors = [], p1Lifecycle = false, p4Wlg2 = false, p5bFallback = false, p6VT = false, p7Seconds = null} = {}) {
    const errors = [];
    if (!sessionState || sessionState.visibilityState !== 'visible') {
        errors.push(`Expected visibilityState='visible', got '${sessionState?.visibilityState ?? 'missing'}'`);
    }
    const width = Number(sessionState?.canvasWidth ?? 0);
    const height = Number(sessionState?.canvasHeight ?? 0);
    if (!(width > 0 && height > 0)) {
        errors.push(`Expected non-zero canvas dimensions, got ${width}x${height}`);
    }
    if (validationErrors.length > 0) {
        errors.push(`WebGPU validation errors: ${validationErrors.join(' | ')}`);
    }
    if (!report || report.passed !== true) {
        errors.push(`Report did not pass for mode=${runSpec.mode} tier=${runSpec.tier}`);
    }

    let actualSpp = null;
    if (typeof report?.spp === 'number') {
        actualSpp = report.spp;
    } else if (typeof report?.config?.bounceSamples === 'number') {
        actualSpp = report.config.bounceSamples;
    }

    if (p7Seconds !== null) {
        const p = report?.p7;
        const events = p?.events;
        if (runSpec.mode !== 12 || runSpec.tier !== 'constrained' ||
            report?.limits?.maxStorageBuffersPerShaderStage !== 8 ||
            p?.scope !== 'engine-vt-pool' || p.osBudgetBytes !== null ||
            p.requestedSeconds !== p7Seconds || !(p.activeSeconds >= p7Seconds) ||
            p.longWindow !== (p7Seconds >= 600) || !Number.isInteger(p.hiddenTransitions) || p.hiddenTransitions < 0 ||
            !(p.frames >= 2400) || p.visibleFrames !== p.frames || p.noSignalFrames !== 600 ||
            p.shadowFirstDropFrame !== 60 || p.shadowUsedBytes !== 8232 ||
            p.lifecycle !== 'same-device-pool-rebuild' || p.rebuilds !== 1 ||
            p.shrinks !== p.frames / 600 - 2 || p.restores !== p.shrinks ||
            p.finalBytes !== 8232 || p.residualBytes !== 20 || p.pixelErrors !== 0 || p.validationErrors !== 0 ||
            !Array.isArray(events) || events.length !== 2 * p.shrinks ||
            events.some((e, i) => {
                const start = (2 + Math.floor(i / 2)) * 600;
                return i % 2 === 0
                    ? e.frame !== start + 60 || e.capBytes !== (i % 4 ? 4116 : 7408) ||
                        e.beforeBytes !== 8232 || e.afterBytes !== 4136 || e.expectedReleaseBytes !== 4096
                    : !(e.frame >= start + 240 && e.frame < start + 600) || e.capBytes !== 12348 ||
                        e.beforeBytes !== 4136 || e.afterBytes !== 8232 || e.checksum === events[i - 1].checksum;
            })) {
            errors.push('P7 engine pool limits, recovery, lifecycle or visible window failed');
        }
    }

    if (p6VT) {
        const vt = report?.p6;
        const frames = vt?.frames;
        if (runSpec.mode !== 12 || (runSpec.tier === 'constrained' &&
            report?.limits?.maxStorageBuffersPerShaderStage !== 8) ||
            vt?.slots !== 2 || vt?.atlasCount !== 1 || vt?.uploadBudget !== 1 || vt?.uploads !== 4 ||
            vt?.fallbackPages !== 21 || vt?.pixelErrors !== 0 || vt?.validationErrors !== 0 ||
            frames?.length !== 6 || frames.some(f => f.uploads > 1) ||
            frames.map(f => f.leaf).join() !== '-1,0,-1,3,-1,0' ||
            frames.map(f => f.generation).join() !== '1,2,1,3,1,4' ||
            frames[1].checksum !== frames[5].checksum || frames[1].checksum === frames[3].checksum) {
            errors.push('P6 VT sampling, fallback or page reuse failed');
        }
    }

    if (p5bFallback) {
        const limited = runSpec.tier === 'constrained';
        const slots = report?.limits?.maxStorageBuffersPerShaderStage;
        const expected = limited ? 'binding-limit' : 'table-full';
        if (runSpec.mode !== 12 || report?.p5b?.route !== expected ||
            (limited ? slots !== 8 : !(slots >= 9))) {
            errors.push('Missing P5B fallback or incorrect device binding limit');
        }
    }

    if (p4Wlg2) {
        if (report?.p4?.passed !== true) errors.push('Missing or failed WLG2 hardware checks');
        if (runSpec.tier === 'constrained' && report?.limits?.maxStorageBuffersPerShaderStage !== 8) {
            errors.push('Constrained WLG2 requires a device with 8 storage buffers per shader stage');
        }
    }

    if (p1Lifecycle) {
        const tier = runSpec.tier;
        if (report?.tier?.toLowerCase?.() !== tier ||
            report?.config?.bounceSamples !== EXPECTED_MODE12_SPP[tier] ||
            actualSpp !== EXPECTED_MODE12_SPP[tier]) {
            errors.push('P1 effective tier or bounce samples differ from request');
        }
        if (runSpec.mode === 11) {
            if (report?.mode !== 11 || report.scene !== 'sponza' || report.worldGIEnabled !== true ||
                report.requestedTier?.toLowerCase?.() !== tier || report.validationErrorCount !== 0 ||
                report.deviceLost !== false || width !== 1280 || height !== 720 ||
                report.width !== 1280 || report.height !== 720 ||
                report.internalWidth !== 2560 || report.internalHeight !== 1440) {
                errors.push('Missing clean P1 World GI Sponza session');
            }
            const finalFrame = tier === 'balanced' ? 108 : 30;
            if (report?.config?.bounceSpacing !== 64 || report?.framesRendered !== finalFrame || report?.p1Queue?.completedFrame !== finalFrame ||
                report?.p1Queue?.bounceWarmup !== (tier === 'high')) {
                errors.push('Missing P1 mode 11 final queue completion or unexpected bounce warmup');
            }
            // Count only completed work. High covers 23 coarse tile rows in 12 submissions.
            const warmFrames = tier === 'high' ? finalFrame : 0;
            const queue = report?.p1Queue;
            for (const [field, expected] of Object.entries({
                bounceWorkgroupsCompleted: warmFrames * 40 * 23,
                bounceTileRowsCompleted: warmFrames * 23,
                bounceBatchesCompleted: warmFrames * Math.ceil(23 / 2),
                bounceFramesCompleted: warmFrames,
            })) {
                if (!queue || !Object.hasOwn(queue, field) || !Object.is(queue[field], expected)) {
                    errors.push(`P1 mode 11 ${tier} requires ${field}=${expected}`);
                }
            }
            if (tier === 'balanced') {
                const failure = validateP1Lifecycle(report);
                if (failure) errors.push(failure);
            }
        }
    }

    if (runSpec.expectedSpp !== null && runSpec.expectedSpp !== undefined) {
        if (actualSpp === null) {
            errors.push(`Missing spp in report for mode ${runSpec.mode} tier=${runSpec.tier} (expected ${runSpec.expectedSpp})`);
        } else if (actualSpp !== runSpec.expectedSpp) {
            errors.push(`Expected spp=${runSpec.expectedSpp} for mode ${runSpec.mode} tier=${runSpec.tier}, got ${actualSpp}`);
        }
    }

    return {
        valid: errors.length === 0,
        actualSpp,
        errors,
    };
}

export function buildAdapterProbeExpression(timeoutMs = 15000, {allowFallback = true, highPerformance = false} = {}) {
    const ms = Math.max(1000, Number(timeoutMs) || 15000);
    const fallbackFlag = allowFallback ? 'true' : 'false';
    const observedFallback = highPerformance
        ? 'usedFallback || (a.info?.isFallbackAdapter ?? a.isFallbackAdapter ?? null)'
        : 'Boolean(a.isFallbackAdapter || usedFallback)';
    return `(async () => {
        const timeoutMs = ${ms};
        const allowFallback = ${fallbackFlag};
        const withTimeout = (promise, label) => Promise.race([
            promise,
            new Promise((_, reject) => setTimeout(() => reject(new Error(label + ' timed out after ' + timeoutMs + 'ms')), timeoutMs)),
        ]);
        if (typeof navigator === 'undefined' || !navigator.gpu) {
            return { available: false, reason: 'navigator.gpu is unavailable in this browser context', adapter: null };
        }
        try {
            let usedFallback = false;
            let a = await withTimeout(navigator.gpu.requestAdapter(${highPerformance ? "{powerPreference:'high-performance'}" : ""}),
                'navigator.gpu.requestAdapter()');
            if (!a && allowFallback) {
                a = await withTimeout(
                    navigator.gpu.requestAdapter({ forceFallbackAdapter: true }),
                    'navigator.gpu.requestAdapter({forceFallbackAdapter: true})'
                );
                usedFallback = Boolean(a);
            }
            if (!a) {
                return {
                    available: false,
                    reason: allowFallback
                        ? 'navigator.gpu.requestAdapter() returned null'
                        : 'navigator.gpu.requestAdapter() returned null (hardware adapter required; software fallback disabled)',
                    adapter: null,
                };
            }
            const info = a.info ? {
                vendor: a.info.vendor,
                architecture: a.info.architecture,
                device: a.info.device,
                description: a.info.description,
            } : {};
            return {
                available: true,
                reason: '',
                adapter: {
                    info,
                    isFallbackAdapter: ${observedFallback},
                    hasTimestampQuery: a.features ? a.features.has('timestamp-query') : false,
                    limits: {
                        maxStorageBuffersPerShaderStage: a.limits.maxStorageBuffersPerShaderStage,
                        maxStorageTexturesPerShaderStage: a.limits.maxStorageTexturesPerShaderStage,
                        maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize,
                        maxTextureDimension2D: a.limits.maxTextureDimension2D,
                        maxComputeWorkgroupStorageSize: a.limits.maxComputeWorkgroupStorageSize,
                    },
                },
            };
        } catch (err) {
            return {
                available: false,
                reason: err && err.message ? String(err.message) : String(err),
                adapter: null,
            };
        }
    })()`;
}

export function buildUnavailableSummary({
    platform = process.platform,
    userAgent = '',
    reason = 'navigator.gpu.requestAdapter() returned null',
    consoleLogs = [],
    pageErrors = [],
    validationErrors = [],
    runs = {},
} = {}) {
    const adapterClass = classifyWebGPUAdapter(null);
    return {
        passed: false,
        status: 'unavailable',
        reason,
        platform,
        userAgent,
        browserAdapter: null,
        adapterKind: adapterClass.adapterKind,
        adapterName: adapterClass.adapterName,
        qualificationStatus: adapterClass.qualificationStatus,
        mode12TiersVerified: 0,
        mode11SponzaVerified: 0,
        consoleLogs,
        pageErrors,
        validationErrors,
        runs,
    };
}

export function buildFailureSummary({
    platform = process.platform,
    userAgent = '',
    adapterInfo = null,
    reason = 'WebGPU browser verification failed',
    failedRun = null,
    consoleLogs = [],
    pageErrors = [],
    validationErrors = [],
    runs = {},
} = {}) {
    const adapterClass = classifyWebGPUAdapter(adapterInfo);
    const mode12VerifiedTiers = new Set(
        Object.values(runs)
            .filter(r => r && r.mode === 12 && r.validationPassed)
            .map(r => r.tier),
    );
    const mode11VerifiedRuns = Object.values(runs)
        .filter(r => r && r.mode === 11 && r.validationPassed);
    return {
        passed: false,
        status: 'failed',
        reason,
        failedRun,
        platform,
        userAgent,
        browserAdapter: adapterInfo,
        adapterKind: adapterClass.adapterKind,
        adapterName: adapterClass.adapterName,
        qualificationStatus: adapterClass.qualificationStatus,
        mode12TiersVerified: mode12VerifiedTiers.size,
        mode11SponzaVerified: mode11VerifiedRuns.length,
        consoleLogs,
        pageErrors,
        validationErrors,
        runs,
    };
}

export function formatDiagnosticsTail({
    consoleLogs = [],
    pageErrors = [],
    validationErrors = [],
    maxLines = 40,
} = {}) {
    const sections = [];
    if (pageErrors.length > 0) {
        sections.push(`Page/Runtime Errors (${pageErrors.length}):\n  ${pageErrors.slice(-maxLines).join('\n  ')}`);
    }
    if (validationErrors.length > 0) {
        sections.push(`WebGPU Validation Errors (${validationErrors.length}):\n  ${validationErrors.slice(-maxLines).join('\n  ')}`);
    }
    if (consoleLogs.length > 0) {
        sections.push(`Recent Console Logs (last ${Math.min(consoleLogs.length, maxLines)} of ${consoleLogs.length}):\n  ${consoleLogs.slice(-maxLines).join('\n  ')}`);
    }
    return sections.length > 0 ? sections.join('\n') : '(no browser console/pageerror logs captured)';
}

const FATAL_WEBGPU_LOG_RE = /Failed to create device|Device creation failed|Device lost|A valid external Instance reference no longer exists|Aborted\(|WaitForCompletion timed out|\[DawnDevice\] Failed to get device|Failed to initialize Mode 12|Failed to initialize Mode 11|Failed to create WebGPU Context Provider|requestAdapter\(\) returned null|requestAdapter returned null|Adapter request failed/i;

export function detectFatalWebGPULog(text) {
    if (typeof text !== 'string' || !text) {
        return null;
    }
    return FATAL_WEBGPU_LOG_RE.test(text) ? text : null;
}

const UNAVAILABLE_ADAPTER_RE = /navigator\.gpu is unavailable|requestAdapter\(\) returned null|requestAdapter returned null|Failed to create WebGPU Context Provider|WebGPU not available on this browser|Adapter request failed/i;

export function isUnavailableAdapterError(reason) {
    if (typeof reason !== 'string' || !reason) {
        return false;
    }
    return UNAVAILABLE_ADAPTER_RE.test(reason);
}

const SOFTWARE_TIER_ORDER = {
    constrained: 0,
    balanced: 1,
    high: 2,
};

export function planAdapterModeRuns({
    adapterClass,
    modes = [12, 11],
    tiers = ['high', 'balanced', 'constrained'],
    sppOverride = null,
    resolution = null,
} = {}) {
    const isSoftware = adapterClass?.adapterKind === 'software';
    const orderedTiers = isSoftware
        ? [...tiers].sort((a, b) => (SOFTWARE_TIER_ORDER[a] ?? 99) - (SOFTWARE_TIER_ORDER[b] ?? 99))
        : [...tiers];
    return {
        runs: buildModeRuns({modes, tiers: orderedTiers, sppOverride, resolution}),
        allowSoftwareCompatBoundary: isSoftware,
    };
}

const SOFTWARE_SYNC_BOUNDARY_RE = /WaitForCompletion timed out|Device lost|A valid external Instance reference no longer exists|Aborted\(Unexpected failure in GPUShaderModule\.getCompilationInfo|Timed out waiting for WebGPU/i;

export function isSoftwareSyncBoundaryError(reason) {
    if (typeof reason !== 'string' || !reason) {
        return false;
    }
    if (/WebGPU validation error|Expected spp=|visibilityState|non-zero canvas/i.test(reason)) {
        return false;
    }
    return SOFTWARE_SYNC_BOUNDARY_RE.test(reason);
}

export function hasDeviceInitializationEvidence(consoleLogs = []) {
    return consoleLogs.some(line =>
        typeof line === 'string' &&
        /\[DawnDevice\] capability unsupported on adapter|tier=(High|Balanced|Constrained)|\[WEBGPU_WORLD_GI_REPORT\]|=== Dawn WebGPU WASM ===/i.test(line),
    );
}

export function classifyModeRunOutcome({
    runSpec,
    adapterClass,
    sessionState = null,
    report = null,
    live = null,
    screenshot = null,
    validation = null,
    errorReason = '',
    consoleLogs = [],
    pageErrors = [],
    validationErrors = [],
    allowSoftwareCompatBoundary = false,
} = {}) {
    const isSoftware = adapterClass?.adapterKind === 'software';
    const isHardware = adapterClass?.adapterKind === 'hardware';
    const base = {
        mode: runSpec.mode,
        scene: runSpec.scene,
        tier: runSpec.tier,
        expectedSpp: runSpec.expectedSpp ?? null,
        actualSpp: validation?.actualSpp ?? null,
        validationErrors: [...validationErrors],
    };

    if (!errorReason && validation?.valid === true) {
        if (isHardware) {
            return {
                ...base,
                status: MODE_RUN_STATUS.HARDWARE_VERIFIED,
                sessionState,
                timings: {
                    rafMs: live?.rafMs ?? null,
                    cpuMs: live?.cpuMs ?? null,
                    gpuMs: live?.gpuMs ?? null,
                },
                report,
                live,
                validationPassed: true,
                validationFailures: [],
                screenshot,
            };
        }
        if (isSoftware) {
            return {
                ...base,
                status: MODE_RUN_STATUS.SOFTWARE_ONLY,
                sessionState,
                timings: {
                    rafMs: live?.rafMs ?? null,
                    cpuMs: live?.cpuMs ?? null,
                    gpuMs: live?.gpuMs ?? null,
                },
                report,
                live,
                validationPassed: true,
                validationFailures: [],
                softwareBoundaryExceeded: false,
                syncBoundary: {exceeded: false, reason: ''},
                screenshot,
            };
        }
    }

    const combinedUnavailableLog = consoleLogs.find(line => isUnavailableAdapterError(line));
    const reasonText = errorReason || (validation?.errors?.join('; ') || 'WebGPU mode verification failed');

    if (
        validationErrors.length === 0 &&
        (isUnavailableAdapterError(reasonText) || Boolean(combinedUnavailableLog))
    ) {
        const unavailReason = isUnavailableAdapterError(reasonText)
            ? reasonText
            : `${reasonText} (${combinedUnavailableLog})`;
        return {
            ...base,
            status: MODE_RUN_STATUS.UNAVAILABLE,
            validationPassed: false,
            reason: unavailReason,
            failureReason: unavailReason,
        };
    }

    const deviceInitialized = hasDeviceInitializationEvidence(consoleLogs);
    if (
        allowSoftwareCompatBoundary &&
        isSoftware &&
        validationErrors.length === 0 &&
        isSoftwareSyncBoundaryError(reasonText) &&
        deviceInitialized
    ) {
        return {
            ...base,
            status: MODE_RUN_STATUS.SOFTWARE_ONLY,
            validationPassed: false,
            softwareBoundaryExceeded: true,
            syncBoundary: {exceeded: true, reason: reasonText},
            failureReason: reasonText,
        };
    }

    return {
        ...base,
        status: MODE_RUN_STATUS.FAILED,
        sessionState,
        report,
        live,
        validationPassed: false,
        validationFailures: validation?.errors ? [...validation.errors] : [],
        failureReason: reasonText,
        logs: {
            consoleTail: consoleLogs.slice(-30),
            pageErrors: pageErrors.slice(-20),
            validationErrors: [...validationErrors],
        },
    };
}

export async function runIsolatedModeSessions({
    modeRuns = [],
    p1Lifecycle = false,
    runSingleMode,
    onModeComplete = null,
    totalBudgetMs = null,
    nowFn = Date.now,
} = {}) {
    const results = {};
    if (p1Lifecycle) {
        const keys = modeRuns.map(run => `mode${run.mode}_${run.tier}`);
        if (new Set(keys).size !== keys.length) throw new Error('Duplicate P1 browser mode/tier');
    }
    const startMs = nowFn();
    const budgetLimitMs = Number.isFinite(Number(totalBudgetMs)) && Number(totalBudgetMs) > 0
        ? Number(totalBudgetMs)
        : null;

    for (const runSpec of modeRuns) {
        const runKey = `mode${runSpec.mode}_${runSpec.tier}`;
        const elapsedMs = nowFn() - startMs;
        let record;
        if (budgetLimitMs !== null && elapsedMs >= budgetLimitMs) {
            const msg = `Total browser verification budget exceeded (${Math.round(elapsedMs)}ms >= ${Math.round(budgetLimitMs)}ms) before ${runKey}`;
            record = {
                mode: runSpec.mode,
                scene: runSpec.scene,
                tier: runSpec.tier,
                expectedSpp: runSpec.expectedSpp ?? null,
                actualSpp: null,
                status: MODE_RUN_STATUS.FAILED,
                validationErrors: [],
                validationPassed: false,
                budgetExceeded: true,
                failureReason: msg,
                logs: {consoleTail: [], pageErrors: [msg], validationErrors: []},
            };
        } else {
            try {
                record = await runSingleMode(runSpec, runKey);
            } catch (err) {
                const msg = err && err.message ? String(err.message) : String(err);
                record = {
                    mode: runSpec.mode,
                    scene: runSpec.scene,
                    tier: runSpec.tier,
                    expectedSpp: runSpec.expectedSpp ?? null,
                    actualSpp: null,
                    status: MODE_RUN_STATUS.FAILED,
                    validationErrors: [],
                    validationPassed: false,
                    failureReason: msg,
                    logs: {consoleTail: [], pageErrors: [msg], validationErrors: []},
                };
            }
        }
        results[runKey] = record;
        if (typeof onModeComplete === 'function') {
            await onModeComplete(runKey, record, results);
        }
    }
    return results;
}

export function buildSoftwareCompatSummary({
    platform = process.platform,
    userAgent = '',
    adapterInfo = null,
    runs = {},
    softwareBoundaryRuns = [],
    deviceInitialized = false,
    consoleLogs = [],
    pageErrors = [],
    validationErrors = [],
    diagnosticConfig = null,
} = {}) {
    const adapterClass = classifyWebGPUAdapter(adapterInfo);
    const mode12VerifiedTiers = new Set(
        Object.values(runs)
            .filter(r => r && r.mode === 12 && r.validationPassed)
            .map(r => r.tier),
    );
    const mode11VerifiedRuns = Object.values(runs)
        .filter(r => r && r.mode === 11 && r.validationPassed);
    const boundaryKeys = softwareBoundaryRuns.map(r => r.runKey).filter(Boolean);
    const reason = boundaryKeys.length > 0
        ? `Software adapter ${adapterClass.adapterName} reached sync boundary on: ${boundaryKeys.join(', ')}`
        : `Software adapter ${adapterClass.adapterName} compatibility report`;
    const summary = {
        passed: true,
        status: 'software_compat',
        reason,
        platform,
        userAgent,
        browserAdapter: adapterInfo,
        adapterKind: 'software',
        adapterName: adapterClass.adapterName,
        qualificationStatus: 'software_only',
        deviceInitialized: Boolean(deviceInitialized || mode12VerifiedTiers.size > 0 || mode11VerifiedRuns.length > 0),
        mode12TiersVerified: mode12VerifiedTiers.size,
        mode11SponzaVerified: mode11VerifiedRuns.length,
        softwareCompatibilityBoundary: {
            exceeded: softwareBoundaryRuns.length > 0,
            runs: softwareBoundaryRuns,
            reason,
        },
        consoleLogs,
        pageErrors,
        validationErrors,
        runs,
    };
    if (diagnosticConfig) {
        summary.diagnosticConfig = diagnosticConfig;
    }
    return summary;
}

export function finalizeAdapterVerificationSummary({
    platform = process.platform,
    userAgent = '',
    adapterInfo = null,
    adapterClass = classifyWebGPUAdapter(adapterInfo),
    runs = {},
    allowSoftwareCompatBoundary = false,
    softwareBoundaryRuns = [],
    consoleLogs = [],
    pageErrors = [],
    validationErrors = [],
    assetIssues = [],
    diagnosticConfig = null,
} = {}) {
    const runEntries = Object.entries(runs || {});
    const modeStatuses = {};
    const failedRuns = [];
    const unavailableRuns = [];
    const derivedBoundaryRuns = [...softwareBoundaryRuns];
    const boundaryRunKeys = new Set(derivedBoundaryRuns.map(r => r.runKey));

    for (const [runKey, r] of runEntries) {
        if (!r || typeof r !== 'object') continue;
        let st = r.status;
        if (!st) {
            if (r.validationPassed) {
                st = adapterClass.adapterKind === 'hardware'
                    ? MODE_RUN_STATUS.HARDWARE_VERIFIED
                    : MODE_RUN_STATUS.SOFTWARE_ONLY;
            } else if (r.softwareBoundaryExceeded) {
                st = MODE_RUN_STATUS.SOFTWARE_ONLY;
            } else {
                st = MODE_RUN_STATUS.FAILED;
            }
        }
        modeStatuses[runKey] = st;
        if (st === MODE_RUN_STATUS.FAILED) {
            failedRuns.push({runKey, reason: r.failureReason || r.reason || 'mode failed'});
        } else if (st === MODE_RUN_STATUS.UNAVAILABLE) {
            unavailableRuns.push({runKey, reason: r.reason || r.failureReason || 'adapter unavailable'});
        } else if (
            st === MODE_RUN_STATUS.SOFTWARE_ONLY &&
            (r.softwareBoundaryExceeded || r.syncBoundary?.exceeded) &&
            !boundaryRunKeys.has(runKey)
        ) {
            boundaryRunKeys.add(runKey);
            derivedBoundaryRuns.push({
                runKey,
                mode: r.mode,
                tier: r.tier,
                expectedSpp: r.expectedSpp ?? null,
                reason: r.syncBoundary?.reason || r.failureReason || 'Software sync boundary exceeded',
            });
        }
    }

    const mode12VerifiedTiers = new Set(
        Object.values(runs)
            .filter(r => r && r.mode === 12 && r.validationPassed)
            .map(r => r.tier),
    );
    const mode11VerifiedRuns = Object.values(runs)
        .filter(r => r && r.mode === 11 && r.validationPassed);

    if (failedRuns.length > 0) {
        const failReason = failedRuns.map(r => `${r.runKey}: ${r.reason}`).join('; ');
        return {
            ...buildFailureSummary({
                platform,
                userAgent,
                adapterInfo,
                reason: failReason,
                failedRun: failedRuns[0].runKey,
                consoleLogs,
                pageErrors,
                validationErrors,
                runs,
            }),
            modeStatuses,
            failedRuns,
            unavailableRuns,
            assetIssues,
        };
    }

    if (unavailableRuns.length > 0) {
        const unavailReason = unavailableRuns.map(r => `${r.runKey}: ${r.reason}`).join('; ');
        return {
            passed: false,
            status: 'unavailable',
            reason: unavailReason,
            platform,
            userAgent,
            browserAdapter: adapterInfo,
            adapterKind: adapterClass.adapterKind,
            adapterName: adapterClass.adapterName,
            qualificationStatus: unavailableRuns.length === runEntries.length ? 'unavailable' : adapterClass.qualificationStatus,
            mode12TiersVerified: mode12VerifiedTiers.size,
            mode11SponzaVerified: mode11VerifiedRuns.length,
            modeStatuses,
            unavailableRuns,
            assetIssues,
            consoleLogs,
            pageErrors,
            validationErrors,
            runs,
        };
    }

    if (allowSoftwareCompatBoundary && derivedBoundaryRuns.length > 0) {
        const deviceInitialized = hasDeviceInitializationEvidence(consoleLogs);
        if (validationErrors.length > 0 || (!deviceInitialized && mode12VerifiedTiers.size === 0 && mode11VerifiedRuns.length === 0)) {
            throw new Error(
                `Software adapter ${adapterClass.adapterName} failed without device/tier evidence: ` +
                derivedBoundaryRuns.map(r => `${r.runKey}(${r.reason})`).join('; '),
            );
        }
        return {
            ...buildSoftwareCompatSummary({
                platform,
                userAgent,
                adapterInfo,
                runs,
                softwareBoundaryRuns: derivedBoundaryRuns,
                deviceInitialized,
                consoleLogs,
                pageErrors,
                validationErrors,
                diagnosticConfig,
            }),
            modeStatuses,
            assetIssues,
        };
    }

    const passed = {
        passed: true,
        status: 'passed',
        platform,
        userAgent,
        browserAdapter: adapterInfo,
        adapterKind: adapterClass.adapterKind,
        adapterName: adapterClass.adapterName,
        qualificationStatus: adapterClass.qualificationStatus,
        mode12TiersVerified: mode12VerifiedTiers.size,
        mode11SponzaVerified: mode11VerifiedRuns.length,
        modeStatuses,
        assetIssues,
        runs,
    };
    if (diagnosticConfig) {
        passed.diagnosticConfig = diagnosticConfig;
    }
    return passed;
}

export function safeRemoveDirSync(dirPath, rmSyncFn = fs.rmSync) {
    if (!dirPath) return;
    try {
        rmSyncFn(dirPath, {recursive: true, force: true});
    } catch {
        // Ignore transient browser profile cleanup errors (e.g. ENOTEMPTY on Default/)
        // so structured summary emission and exit code are never clobbered.
    }
}

export const DEVTOOLS_PORT_RETRYABLE_CODES = Object.freeze(['ENOENT', 'EBUSY', 'EACCES', 'EPERM']);

export async function readDevToolsActivePort(portFilePath, {
    readFileFn = readFile,
    delayFn = delay,
    nowFn = Date.now,
    maxAttempts = 200,
    retryDelayMs = 150,
    timeoutMs = 30000,
    onBeforeAttempt = null,
} = {}) {
    const attemptsLimit = Math.max(1, Math.floor(Number(maxAttempts) || 1));
    const baseDelayMs = Math.max(0, Math.floor(Number(retryDelayMs) || 0));
    const deadlineMs = nowFn() + Math.max(0, Number(timeoutMs) || 0);
    let lastError = null;
    let attempts = 0;

    while (attempts < attemptsLimit) {
        if (typeof onBeforeAttempt === 'function') {
            onBeforeAttempt();
        }
        attempts++;
        try {
            const raw = await readFileFn(portFilePath, 'utf8');
            const port = String(raw || '').split(/\r?\n/)[0].trim();
            if (/^\d+$/.test(port)) {
                return port;
            }
            lastError = new Error(`DevToolsActivePort is empty or incomplete (${JSON.stringify(port)})`);
        } catch (err) {
            if (!err || !DEVTOOLS_PORT_RETRYABLE_CODES.includes(err.code)) {
                throw err;
            }
            lastError = err;
        }

        const remainingMs = deadlineMs - nowFn();
        if (attempts >= attemptsLimit || remainingMs <= 0) {
            break;
        }
        const sleepMs = Math.min(baseDelayMs, remainingMs);
        if (sleepMs > 0) {
            await delayFn(sleepMs);
        }
    }

    const detail = lastError
        ? `${lastError.code ? `${lastError.code}: ` : ''}${lastError.message || String(lastError)}`
        : 'timed out';
    const finalErr = new Error(
        `Timed out reading DevToolsActivePort (${portFilePath}) after ${attempts} attempt(s): ${detail}`,
        lastError ? {cause: lastError} : undefined,
    );
    if (lastError && lastError.code) {
        finalErr.code = lastError.code;
    }
    throw finalErr;
}

export function cleanupStaleChromeProfiles({
    platform = process.platform,
    profilePrefix = 'primal-webgpu-chrome-',
    execFileSyncFn = execFileSync,
    killFn = process.kill,
    currentPid = process.pid,
    timeoutMs = 5000,
} = {}) {
    const result = {attempted: true, killedPids: [], error: null};
    if (!profilePrefix || typeof profilePrefix !== 'string') {
        return result;
    }
    try {
        if (platform === 'win32') {
            const safePrefix = profilePrefix.replace(/'/g, "''");
            const psScript = [
                `$procs = Get-CimInstance Win32_Process | Where-Object {`,
                `  ($_.Name -match '^(chrome|msedge)(\\.exe)?$') -and`,
                `  $_.CommandLine -and`,
                `  ($_.CommandLine -like '*--user-data-dir=*') -and`,
                `  ($_.CommandLine -like '*${safePrefix}*')`,
                `};`,
                `foreach ($p in $procs) {`,
                `  Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue;`,
                `  Write-Output $p.ProcessId`,
                `}`,
            ].join(' ');
            const out = execFileSyncFn(
                'powershell.exe',
                ['-NoProfile', '-NonInteractive', '-Command', psScript],
                {encoding: 'utf8', timeout: timeoutMs, stdio: ['ignore', 'pipe', 'ignore']},
            );
            for (const line of String(out || '').split(/\r?\n/)) {
                const pid = Number(line.trim());
                if (Number.isInteger(pid) && pid > 0 && pid !== currentPid) {
                    result.killedPids.push(pid);
                }
            }
            return result;
        }

        const out = execFileSyncFn(
            'ps',
            ['-eo', 'pid=,args='],
            {encoding: 'utf8', timeout: timeoutMs, stdio: ['ignore', 'pipe', 'ignore']},
        );
        for (const line of String(out || '').split(/\r?\n/)) {
            const match = /^\s*(\d+)\s+(.*)$/.exec(line);
            if (!match) continue;
            const pid = Number(match[1]);
            const cmd = match[2] || '';
            if (!Number.isInteger(pid) || pid <= 0 || pid === currentPid) continue;
            if (!cmd.includes('--user-data-dir=') || !cmd.includes(profilePrefix)) continue;
            try {
                killFn(pid, 'SIGKILL');
                result.killedPids.push(pid);
            } catch {
                // Process may have already exited; never block startup.
            }
        }
    } catch (err) {
        result.error = err && err.message ? String(err.message) : String(err);
    }
    return result;
}

export async function shutdownVerifierResources({
    server = null,
    sockets = [],
    chromeProcesses = [],
    exitCode = 0,
    hardTimeoutMs = 5000,
    sigkillGraceMs = 3000,
    serverCloseTimeoutMs = 2000,
    exitFn = (code) => process.exit(code),
    setTimeoutFn = setTimeout,
} = {}) {
    const finalExitCode = Number.isInteger(exitCode) ? exitCode : (exitCode ? 1 : 0);
    const boundedHardTimeoutMs = Math.max(0, Number(hardTimeoutMs) || 0);
    const hardTimer = setTimeoutFn(() => {
        exitFn(finalExitCode);
    }, boundedHardTimeoutMs);
    if (hardTimer && typeof hardTimer.unref === 'function') {
        hardTimer.unref();
    }

    let closedSockets = 0;
    const socketList = Array.from(sockets || []);
    for (const sock of socketList) {
        if (!sock) continue;
        try {
            if (typeof sock.readyState !== 'number' || sock.readyState < 3) {
                if (typeof sock.close === 'function') {
                    sock.close();
                    closedSockets++;
                } else if (typeof sock.terminate === 'function') {
                    sock.terminate();
                    closedSockets++;
                }
            }
        } catch {
            try {
                if (typeof sock.terminate === 'function') {
                    sock.terminate();
                    closedSockets++;
                }
            } catch {
                // Best-effort socket shutdown.
            }
        }
    }
    if (sockets && typeof sockets.clear === 'function') {
        sockets.clear();
    }

    let killedProcesses = 0;
    const procList = Array.from(chromeProcesses || []);
    for (const proc of procList) {
        if (!proc) continue;
        try { proc.stdin?.destroy?.(); } catch {}
        try { proc.stdout?.destroy?.(); } catch {}
        try { proc.stderr?.destroy?.(); } catch {}

        if (proc.exitCode === null || proc.exitCode === undefined) {
            killedProcesses++;
            const exitedPromise = typeof proc.once === 'function'
                ? new Promise(res => proc.once('exit', res))
                : Promise.resolve();
            try { proc.kill?.('SIGTERM'); } catch {}

            let graceTimer;
            await Promise.race([
                exitedPromise,
                new Promise(res => {
                    graceTimer = setTimeout(res, Math.max(0, Number(sigkillGraceMs) || 0));
                }),
            ]);
            if (graceTimer) clearTimeout(graceTimer);

            if (proc.exitCode === null || proc.exitCode === undefined) {
                try { proc.kill?.('SIGKILL'); } catch {}
            }
        }
        try { proc.unref?.(); } catch {}
    }
    if (chromeProcesses && typeof chromeProcesses.clear === 'function') {
        chromeProcesses.clear();
    }

    let serverClosed = false;
    if (server) {
        try { server.closeIdleConnections?.(); } catch {}
        try { server.closeAllConnections?.(); } catch {}
        if (typeof server.close === 'function') {
            let closeTimer;
            await Promise.race([
                new Promise(res => {
                    try {
                        server.close(() => {
                            serverClosed = true;
                            res();
                        });
                    } catch {
                        res();
                    }
                }),
                new Promise(res => {
                    closeTimer = setTimeout(res, Math.max(0, Number(serverCloseTimeoutMs) || 0));
                }),
            ]);
            if (closeTimer) clearTimeout(closeTimer);
        }
    }

    return {
        hardTimer,
        closedSockets,
        killedProcesses,
        serverClosed,
    };
}

export const DEFAULT_ALLOWED_ASSET_HOSTS = ['.r2.dev'];

export const WEB_BROWSER_CORS_HEADERS = Object.freeze({
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
    'Access-Control-Allow-Headers': 'Range, Content-Type',
    'Access-Control-Expose-Headers': 'Content-Length, Content-Range, Accept-Ranges',
});

const ASSET_MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.wasm': 'application/wasm',
    '.json': 'application/json; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.svg': 'image/svg+xml',
    '.css': 'text/css; charset=utf-8',
    '.hdr': 'application/octet-stream',
    '.model': 'application/octet-stream',
    '.cache': 'application/octet-stream',
    '.gz': 'application/gzip',
};

export function isAllowedRemoteAssetUrl(rawUrl, {
    allowedHosts = DEFAULT_ALLOWED_ASSET_HOSTS,
    allowHttpLoopback = false,
} = {}) {
    if (typeof rawUrl !== 'string' || !rawUrl.trim()) {
        return false;
    }
    let parsed;
    try {
        parsed = new URL(rawUrl);
    } catch {
        return false;
    }
    const hostname = parsed.hostname.toLowerCase();
    if (parsed.protocol === 'http:') {
        return Boolean(allowHttpLoopback && (hostname === '127.0.0.1' || hostname === 'localhost'));
    }
    if (parsed.protocol !== 'https:') {
        return false;
    }
    return allowedHosts.some(pattern => {
        const p = String(pattern || '').toLowerCase().trim();
        if (!p) return false;
        if (p.startsWith('.')) {
            return hostname === p.slice(1) || hostname.endsWith(p);
        }
        return hostname === p;
    });
}

function resolveSafePathWithinRoot(rootDir, relPath) {
    const rootAbs = resolve(rootDir);
    const cleaned = String(relPath || '').replace(/^\/+/, '');
    if (!cleaned || cleaned.includes('\0')) {
        return null;
    }
    const candidate = resolve(rootAbs, cleaned);
    if (candidate !== rootAbs && !candidate.startsWith(rootAbs + sep)) {
        return null;
    }
    return candidate;
}

function resolveLocalAssetPath(fsPath, localAssetRoots = [], expectedSize = null) {
    if (typeof fsPath !== 'string' || !fsPath) {
        return null;
    }
    for (const root of localAssetRoots) {
        if (!root) continue;
        const candidate = resolveSafePathWithinRoot(root, fsPath);
        if (!candidate) continue;
        try {
            const st = fs.statSync(candidate);
            if (st.isFile() && (expectedSize === null || expectedSize === undefined || st.size === expectedSize)) {
                return candidate;
            }
        } catch {
            // File not present under this root.
        }
    }
    return null;
}

export function rewriteDawnAssetsManifest(sourceText, {
    localAssetRoots = [],
    allowedHosts = DEFAULT_ALLOWED_ASSET_HOSTS,
    allowHttpLoopback = false,
    proxyPath = '/__asset_proxy',
    localPathPrefix = '/__local_asset',
} = {}) {
    if (typeof sourceText !== 'string' || !sourceText) {
        return sourceText;
    }
    const urlOpts = {allowedHosts, allowHttpLoopback};
    const toProxyUrl = (remoteUrl) => `${proxyPath}?url=${encodeURIComponent(remoteUrl)}`;

    const rewriteItem = (item) => {
        if (!item || typeof item !== 'object') {
            return item;
        }
        const next = {...item};
        if (typeof next.fsPath === 'string') {
            const localFile = resolveLocalAssetPath(next.fsPath, localAssetRoots, next.size);
            if (localFile) {
                const normalizedFsPath = next.fsPath.startsWith('/') ? next.fsPath : `/${next.fsPath}`;
                next.url = `${localPathPrefix}${normalizedFsPath}`;
                delete next.gzip;
                return next;
            }
        }
        if (typeof next.url === 'string' && isAllowedRemoteAssetUrl(next.url, urlOpts)) {
            next.url = toProxyUrl(next.url);
        }
        if (next.gzip && typeof next.gzip === 'object') {
            next.gzip = {...next.gzip};
            if (typeof next.gzip.url === 'string' && isAllowedRemoteAssetUrl(next.gzip.url, urlOpts)) {
                next.gzip.url = toProxyUrl(next.gzip.url);
            }
        }
        return next;
    };

    return sourceText.replace(
        /(window\.(?:DAWN_ASSETS|DAWN_GI_INPUTS)\s*=\s*)(\[[\s\S]*?\])(\s*;)/g,
        (fullMatch, prefix, jsonArray, suffix) => {
            try {
                const parsed = JSON.parse(jsonArray);
                if (!Array.isArray(parsed)) {
                    return fullMatch;
                }
                const rewritten = parsed.map(rewriteItem);
                return `${prefix}${JSON.stringify(rewritten, null, 2)}${suffix}`;
            } catch {
                return fullMatch;
            }
        },
    );
}

async function serveFileWithRange(req, res, filePath) {
    const st = await stat(filePath);
    if (!st.isFile()) {
        res.writeHead(404, WEB_BROWSER_CORS_HEADERS);
        res.end('Not found');
        return;
    }
    const contentType = ASSET_MIME_TYPES[extname(filePath).toLowerCase()] || 'application/octet-stream';
    const rangeHeader = req.headers.range;
    if (rangeHeader) {
        const match = /^bytes=(\d+)-(\d*)$/.exec(String(rangeHeader).trim());
        if (match) {
            const start = Number(match[1]);
            const end = match[2] ? Math.min(Number(match[2]), st.size - 1) : st.size - 1;
            if (Number.isFinite(start) && Number.isFinite(end) && start >= 0 && start <= end && start < st.size) {
                const chunkSize = end - start + 1;
                res.writeHead(206, {
                    ...WEB_BROWSER_CORS_HEADERS,
                    'Content-Type': contentType,
                    'Content-Length': String(chunkSize),
                    'Content-Range': `bytes ${start}-${end}/${st.size}`,
                    'Accept-Ranges': 'bytes',
                });
                if (req.method === 'HEAD') {
                    res.end();
                    return;
                }
                createReadStream(filePath, {start, end}).pipe(res);
                return;
            }
            res.writeHead(416, {
                ...WEB_BROWSER_CORS_HEADERS,
                'Content-Range': `bytes */${st.size}`,
            });
            res.end();
            return;
        }
    }
    res.writeHead(200, {
        ...WEB_BROWSER_CORS_HEADERS,
        'Content-Type': contentType,
        'Content-Length': String(st.size),
        'Accept-Ranges': 'bytes',
    });
    if (req.method === 'HEAD') {
        res.end();
        return;
    }
    createReadStream(filePath).pipe(res);
}

export function createWebGPUBrowserServer({
    deployDir,
    localAssetRoots = [deployDir],
    allowedHosts = DEFAULT_ALLOWED_ASSET_HOSTS,
    allowHttpLoopback = false,
    fetchImpl = globalThis.fetch,
} = {}) {
    const resolvedDeployDir = resolve(deployDir);
    const resolvedRoots = localAssetRoots.filter(Boolean).map(r => resolve(r));
    const urlOpts = {allowedHosts, allowHttpLoopback};
    const assetIssues = [];
    const recordAssetIssue = (issue) => {
        if (assetIssues.length < 200) {
            assetIssues.push(issue);
        }
    };

    const server = http.createServer(async (req, res) => {
        try {
            if (req.method === 'OPTIONS') {
                res.writeHead(204, WEB_BROWSER_CORS_HEADERS);
                res.end();
                return;
            }

            const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
            const cleanPath = decodeURIComponent(reqUrl.pathname);

            if (cleanPath === '/favicon.ico') {
                res.writeHead(204, WEB_BROWSER_CORS_HEADERS);
                res.end();
                return;
            }

            if (cleanPath === '/__probe.html') {
                res.writeHead(200, {
                    ...WEB_BROWSER_CORS_HEADERS,
                    'Content-Type': 'text/html; charset=utf-8',
                });
                res.end('<!doctype html><html><head><meta charset="utf-8"><link rel="icon" href="data:,"><title>WebGPU Probe</title></head><body></body></html>');
                return;
            }

            if (cleanPath === '/__asset_proxy') {
                const targetUrl = reqUrl.searchParams.get('url');
                if (!targetUrl) {
                    res.writeHead(400, WEB_BROWSER_CORS_HEADERS);
                    res.end('Missing url parameter');
                    return;
                }
                if (!isAllowedRemoteAssetUrl(targetUrl, urlOpts)) {
                    res.writeHead(403, WEB_BROWSER_CORS_HEADERS);
                    res.end('Forbidden asset origin');
                    return;
                }
                const upstreamHeaders = {
                    'Accept-Encoding': 'identity',
                };
                if (req.headers.range) {
                    upstreamHeaders.Range = String(req.headers.range);
                }
                try {
                    const upstreamRes = await fetchImpl(targetUrl, {
                        method: req.method === 'HEAD' ? 'HEAD' : 'GET',
                        headers: upstreamHeaders,
                    });
                    if (upstreamRes.status >= 400) {
                        recordAssetIssue({
                            type: 'remote_asset_error',
                            url: targetUrl,
                            status: upstreamRes.status,
                            message: `Upstream returned HTTP ${upstreamRes.status}`,
                        });
                    }
                    const responseHeaders = {...WEB_BROWSER_CORS_HEADERS};
                    for (const headerName of ['content-type', 'content-length', 'content-range', 'accept-ranges', 'etag', 'cache-control']) {
                        const value = upstreamRes.headers.get(headerName);
                        if (value !== null) {
                            responseHeaders[headerName] = value;
                        }
                    }
                    res.writeHead(upstreamRes.status, responseHeaders);
                    if (req.method === 'HEAD' || !upstreamRes.body) {
                        res.end();
                        return;
                    }
                    const nodeStream = Readable.fromWeb(upstreamRes.body);
                    res.on('close', () => nodeStream.destroy());
                    nodeStream.on('error', () => {
                        if (!res.writableEnded) res.end();
                    });
                    nodeStream.pipe(res);
                } catch (err) {
                    const msg = err && err.message ? err.message : String(err);
                    recordAssetIssue({
                        type: 'remote_asset_error',
                        url: targetUrl,
                        status: 502,
                        message: msg,
                    });
                    res.writeHead(502, {
                        ...WEB_BROWSER_CORS_HEADERS,
                        'Content-Type': 'text/plain; charset=utf-8',
                    });
                    res.end(`Asset proxy error: ${msg}`);
                }
                return;
            }

            if (cleanPath.startsWith('/__local_asset/')) {
                const assetFsPath = cleanPath.slice('/__local_asset'.length);
                const localFile = resolveLocalAssetPath(assetFsPath, resolvedRoots);
                if (!localFile) {
                    recordAssetIssue({
                        type: 'local_asset_404',
                        url: cleanPath,
                        status: 404,
                        message: `Local asset not found: ${assetFsPath}`,
                    });
                    res.writeHead(404, WEB_BROWSER_CORS_HEADERS);
                    res.end('Not found');
                    return;
                }
                await serveFileWithRange(req, res, localFile);
                return;
            }

            if (cleanPath === '/dawn_assets_manifest.js') {
                const manifestPath = resolveSafePathWithinRoot(resolvedDeployDir, 'dawn_assets_manifest.js');
                if (!manifestPath) {
                    res.writeHead(404, WEB_BROWSER_CORS_HEADERS);
                    res.end('Not found');
                    return;
                }
                try {
                    const rawManifest = await readFile(manifestPath, 'utf8');
                    const rewritten = rewriteDawnAssetsManifest(rawManifest, {
                        localAssetRoots: resolvedRoots,
                        allowedHosts,
                        allowHttpLoopback,
                    });
                    res.writeHead(200, {
                        ...WEB_BROWSER_CORS_HEADERS,
                        'Content-Type': 'application/javascript; charset=utf-8',
                    });
                    res.end(req.method === 'HEAD' ? undefined : rewritten);
                } catch {
                    recordAssetIssue({
                        type: 'local_asset_404',
                        url: cleanPath,
                        status: 404,
                        message: 'dawn_assets_manifest.js not found',
                    });
                    res.writeHead(404, WEB_BROWSER_CORS_HEADERS);
                    res.end('Not found');
                }
                return;
            }

            const relTarget = cleanPath === '/' ? 'wasm.html' : cleanPath;
            const filePath = resolveSafePathWithinRoot(resolvedDeployDir, relTarget);
            if (!filePath) {
                res.writeHead(403, WEB_BROWSER_CORS_HEADERS);
                res.end('Forbidden');
                return;
            }
            try {
                await serveFileWithRange(req, res, filePath);
            } catch {
                recordAssetIssue({
                    type: 'local_asset_404',
                    url: cleanPath,
                    status: 404,
                    message: `Static file not found: ${relTarget}`,
                });
                res.writeHead(404, WEB_BROWSER_CORS_HEADERS);
                res.end('Not found');
            }
        } catch (err) {
            if (!res.headersSent) {
                res.writeHead(500, WEB_BROWSER_CORS_HEADERS);
            }
            res.end(err && err.message ? err.message : 'Internal server error');
        }
    });
    server.getAssetIssues = () => [...assetIssues];
    return server;
}
