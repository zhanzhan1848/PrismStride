// Real Chrome WebGPU (§7.4) verification of World GI (offscreen bounce, door close/reopen,
// rotating spotlight, 4-type multi-light workset, adapter limits & interactive frame time).
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {existsSync} from 'node:fs';
import {mkdtemp, mkdir, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {
    MODE_RUN_STATUS,
    buildAdapterProbeExpression,
    buildEngineAdapterObserver,
    buildChromeArgs,
    buildFailureSummary,
    buildModeRunUrl,
    buildUnavailableSummary,
    checkModeAdapter,
    checkEngineAdapter,
    classifyModeRunOutcome,
    classifyWebGPUAdapter,
    cleanupStaleChromeProfiles,
    computeWebGPUBrowserBudget,
    createWebGPUBrowserServer,
    detectFatalWebGPULog,
    finalizeAdapterVerificationSummary,
    formatDiagnosticsTail,
    getChromeExecutableCandidates,
    getModeTimeouts,
    parseVerifyBrowserArgs,
    planAdapterModeRuns,
    readDevToolsActivePort,
    resolveChromeExecutable,
    runIsolatedModeSessions,
    safeRemoveDirSync,
    shutdownVerifierResources,
    validateSessionAndReport,
} from './webgpu_browser_config.mjs';

const rawArgv = process.argv.slice(2);
const preflightOnly = rawArgv.includes('--preflight') || process.env.PRIMAL_WEBGPU_PREFLIGHT === '1';
const p4Wlg2 = process.env.PRIMAL_P4_WLG2 === '1';
const p5bFallback = process.env.PRIMAL_P5B_FALLBACK === '1';
const p6VT = process.env.PRIMAL_P6_VT === '1';
const p7Pressure = process.env.PRIMAL_P7_PRESSURE === '1';
const p7Seconds = p7Pressure ? Number(process.env.PRIMAL_P7_SECONDS ?? 600) : null;
const showWindow = p5bFallback || p6VT || p7Pressure;
const requireHardware = process.env.PRIMAL_WEBGPU_REQUIRE_HARDWARE === '1' || preflightOnly || p4Wlg2 || showWindow;
const p1Lifecycle = !p4Wlg2 && !showWindow && process.env.PRIMAL_WEBGPU_P1_LIFECYCLE === '1';
const observeEngine = p1Lifecycle || p4Wlg2 || showWindow;
const probeOptions = {allowFallback: !requireHardware && !observeEngine, highPerformance: observeEngine};
const positionalArgv = rawArgv.filter(arg => arg !== '--preflight');
const parsedArgs = parseVerifyBrowserArgs(positionalArgv);
const deployDir = resolve(parsedArgs.deployDir);
const outDir = resolve(parsedArgs.outDir);
const tiers = parsedArgs.tiers;
const modes = parsedArgs.modes;
const resolution = parsedArgs.resolution;
const sppOverride = parsedArgs.sppOverride;
if (p5bFallback && (p4Wlg2 || modes.some(mode => mode !== 12))) {
    throw new Error('P5B receiver fallback uses mode 12 alone');
}
if (p6VT && (p4Wlg2 || p5bFallback || sppOverride != null || modes.some(mode => mode !== 12))) {
    throw new Error('P6 VT verification uses mode 12 alone without GI settings');
}
if (p7Pressure && (p4Wlg2 || p5bFallback || p6VT || sppOverride != null ||
    modes.join() !== '12' || tiers.join() !== 'constrained' ||
    !Number.isInteger(p7Seconds) || p7Seconds < 1)) {
    throw new Error('P7 pressure requires constrained mode 12 alone and positive integer seconds');
}
const diagnosticConfig = p4Wlg2 || showWindow
    ? {...parsedArgs.diagnosticConfig, enabled: true, tiers, modes, note: p7Pressure ? 'P7 engine pool pressure' : p6VT ? 'P6 VT page sampling' : p5bFallback ? 'P5B receiver fallback' : 'P4.3 WLG2 hardware functionality'}
    : parsedArgs.diagnosticConfig;
const strictAdapter = process.env.PRIMAL_WEBGPU_STRICT === '1' || requireHardware;

if (!preflightOnly) {
    await mkdir(outDir, {recursive: true});
}
if (diagnosticConfig) {
    console.log(`[verify_webgpu_browser] diagnostic config (not P0 spec): ${JSON.stringify(diagnosticConfig)}`);
}

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const server = createWebGPUBrowserServer({
    deployDir,
    localAssetRoots: [deployDir, join(repoRoot, 'EngineTest')],
});

await new Promise(r => server.listen(0, '127.0.0.1', r));
const httpPort = server.address().port;
const baseUrl = `http://127.0.0.1:${httpPort}`;
const executable = resolveChromeExecutable();
const activeChromeProcesses = new Set();
const activeSockets = new Set();
const TIMED_OUT_SENTINEL = Symbol('TIMED_OUT');

if (!executable || !existsSync(executable)) {
    const searched = getChromeExecutableCandidates();
    const msg = `Chrome executable not found (resolved: '${executable || 'none'}', CHROME_BIN='${process.env.CHROME_BIN || ''}', platform='${process.platform}', searched: [${searched.join(', ')}]). Install Chrome or set CHROME_BIN; refusing to silently fall back.`;
    console.error(`[verify_webgpu_browser] PREFLIGHT FAILED: ${msg}`);
    if (!preflightOnly) {
        const summary = {
            ...buildFailureSummary({
                platform: process.platform,
                userAgent: '',
                adapterInfo: null,
                reason: msg,
                failedRun: 'preflight',
                consoleLogs: [],
                pageErrors: [msg],
                validationErrors: [],
                runs: {},
            }),
            assetIssues: server.getAssetIssues(),
        };
        await writeFile(join(outDir, 'browser-webgpu-summary.json'), JSON.stringify(summary, null, 2) + '\n');
    }
    await shutdownVerifierResources({
        server,
        sockets: activeSockets,
        chromeProcesses: activeChromeProcesses,
        exitCode: 1,
        hardTimeoutMs: computeWebGPUBrowserBudget().shutdownTimeoutMs,
    });
    process.exit(1);
}

async function withIsolatedChromeSession(sessionTag, fn) {
    const profile = await mkdtemp(join(tmpdir(), `primal-webgpu-chrome-${sessionTag}-`));
    const chrome = spawn(executable, buildChromeArgs({
        profile,
        visible: showWindow,
        windowSize: showWindow ? '800,560' : parsedArgs.windowSize,
    }), {stdio: ['ignore', 'ignore', 'pipe']});
    activeChromeProcesses.add(chrome);
    let chromeStderr = '';
    chrome.stderr.on('data', d => { chromeStderr += d.toString(); });
    const exited = once(chrome, 'exit');

    async function until(check, description, timeout = 30000) {
        const end = Date.now() + timeout;
        while (Date.now() < end) {
            if (chrome.exitCode !== null) {
                throw new Error(`Chrome exited prematurely (${sessionTag}): ${chrome.exitCode}\n${chromeStderr.slice(-1000)}`);
            }
            const remaining = end - Date.now();
            if (remaining <= 0) break;
            const ac = new AbortController();
            let val;
            try {
                val = await Promise.race([
                    Promise.resolve().then(() => check()),
                    delay(remaining, TIMED_OUT_SENTINEL, {signal: ac.signal}),
                ]);
            } finally {
                ac.abort();
            }
            if (val === TIMED_OUT_SENTINEL) break;
            if (val) return val;
            const sleepMs = Math.min(150, Math.max(0, end - Date.now()));
            if (sleepMs > 0) await delay(sleepMs);
        }
        throw new Error('Timed out waiting for ' + description);
    }

    let socket;
    const pending = new Map();
    let seq = 0;
    const consoleLines = [];
    const validationErrors = [];
    const pageExceptions = [];
    const fatalErrors = [];

    try {
        const dbgPort = await readDevToolsActivePort(join(profile, 'DevToolsActivePort'), {
            timeoutMs: 30000,
            maxAttempts: 200,
            retryDelayMs: 150,
            onBeforeAttempt: () => {
                if (chrome.exitCode !== null) {
                    throw new Error(`Chrome exited prematurely (${sessionTag}): ${chrome.exitCode}\n${chromeStderr.slice(-1000)}`);
                }
            },
        });

        const targets = await (await fetch(`http://127.0.0.1:${dbgPort}/json/list`)).json();
        const pageTarget = targets.find(t => t.type === 'page');
        if (!pageTarget) {
            throw new Error(`No DevTools page target available (${sessionTag})`);
        }
        socket = new WebSocket(pageTarget.webSocketDebuggerUrl);
        activeSockets.add(socket);
        await once(socket, 'open');

        socket.addEventListener('close', () => {
            for (const {reject: rej} of pending.values()) {
                rej(new Error(`DevTools WebSocket closed (${sessionTag})`));
            }
            pending.clear();
        });

        socket.addEventListener('message', event => {
            const msg = JSON.parse(event.data);
            if (msg.method === 'Runtime.consoleAPICalled') {
                const text = (msg.params.args || []).map(a => a.value ?? a.description ?? '').join(' ');
                consoleLines.push(`[${msg.params.type}] ${text}`);
                if (/Device error \(Validation\)|WebGPU validation error|\[Invalid /i.test(text)) {
                    validationErrors.push(text);
                }
                const fatal = detectFatalWebGPULog(text);
                if (fatal) {
                    fatalErrors.push(fatal);
                }
            } else if (msg.method === 'Runtime.exceptionThrown') {
                const txt = msg.params.exceptionDetails?.exception?.description || msg.params.exceptionDetails?.text || 'exception';
                pageExceptions.push(txt);
            } else if (msg.method === 'Log.entryAdded') {
                const entry = msg.params.entry || {};
                const urlSuffix = entry.url ? ` (${entry.url})` : '';
                const line = `[log:${entry.level || 'info'}:${entry.source || 'browser'}] ${entry.text || ''}${urlSuffix}`;
                consoleLines.push(line);
                if (entry.level === 'error') {
                    pageExceptions.push(line);
                }
                if (/Device error \(Validation\)|WebGPU validation error|\[Invalid /i.test(entry.text || '')) {
                    validationErrors.push(entry.text || line);
                }
                const fatal = detectFatalWebGPULog(entry.text || '');
                if (fatal) {
                    fatalErrors.push(fatal);
                }
            }
            if (pending.has(msg.id)) {
                const {resolve: res, reject: rej} = pending.get(msg.id);
                pending.delete(msg.id);
                if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
            }
        });

        const command = (method, params = {}) => new Promise((res, rej) => {
            const id = ++seq;
            pending.set(id, {resolve: res, reject: rej});
            socket.send(JSON.stringify({id, method, params}));
        });
        const evaluate = async (expression) => {
            const r = await command('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
            if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
            return r.result.value;
        };

        await command('Runtime.enable');
        await command('Page.enable');
        if (showWindow) await command('Page.bringToFront');
        await command('Log.enable');

        return await fn({
            command,
            evaluate,
            until,
            consoleLines,
            validationErrors,
            pageExceptions,
            fatalErrors,
        });
    } finally {
        if (socket) {
            try {
                if (socket.readyState < WebSocket.CLOSING) socket.close();
            } catch {}
            activeSockets.delete(socket);
        }
        try { chrome.stderr?.destroy(); } catch {}
        if (chrome.exitCode === null) {
            try { chrome.kill('SIGTERM'); } catch {}
            const killAc = new AbortController();
            try {
                await Promise.race([
                    exited,
                    delay(3000, undefined, {signal: killAc.signal}).catch(() => {}),
                ]);
            } finally {
                killAc.abort();
            }
            if (chrome.exitCode === null) {
                try { chrome.kill('SIGKILL'); } catch {}
            }
        }
        try { chrome.unref?.(); } catch {}
        activeChromeProcesses.delete(chrome);
        safeRemoveDirSync(profile);
    }
}

const allConsoleLines = [];
const allPageExceptions = [];
const allValidationErrors = [];
let shutdownTimeoutMs = computeWebGPUBrowserBudget().shutdownTimeoutMs;

try {
    cleanupStaleChromeProfiles();
    const initialTimeouts = getModeTimeouts();
    const initialProbe = await withIsolatedChromeSession('probe', async ({
        command,
        evaluate,
        until,
        consoleLines,
        validationErrors,
        pageExceptions,
    }) => {
        const ua = await evaluate('navigator.userAgent');
        await command('Page.navigate', {url: `${baseUrl}/__probe.html`});
        await until(() => evaluate('document.readyState === "complete"'), 'probe page load', initialTimeouts.probeTimeoutMs);
        const probe = await evaluate(buildAdapterProbeExpression(initialTimeouts.probeTimeoutMs, probeOptions));
        return {ua, probe, consoleLines, validationErrors, pageExceptions};
    });

    allConsoleLines.push(...initialProbe.consoleLines);
    allPageExceptions.push(...initialProbe.pageExceptions);
    allValidationErrors.push(...initialProbe.validationErrors);

    const ua = initialProbe.ua;
    const probe = initialProbe.probe;

    if (!probe || !probe.available || !probe.adapter) {
        const reason = probe?.reason || 'navigator.gpu.requestAdapter() returned null';
        if (strictAdapter) {
            throw new Error(`Chrome WebGPU adapter unavailable on 127.0.0.1: ${reason}`);
        }
        const summary = {
            ...buildUnavailableSummary({
                platform: process.platform,
                userAgent: ua,
                reason,
                consoleLogs: allConsoleLines,
                pageErrors: allPageExceptions,
                validationErrors: allValidationErrors,
                runs: {},
            }),
            assetIssues: server.getAssetIssues(),
        };
        await writeFile(join(outDir, 'browser-webgpu-summary.json'), JSON.stringify(summary, null, 2) + '\n');
        console.log(JSON.stringify(summary, null, 2));
    } else {
        const adapterInfo = probe.adapter;
        const adapterClass = classifyWebGPUAdapter(adapterInfo);
        if (requireHardware && adapterClass.adapterKind !== 'hardware') {
            throw new Error(
                `Hardware WebGPU adapter required, got ${adapterClass.adapterKind} adapter '${adapterClass.adapterName}' ` +
                `(isFallbackAdapter=${Boolean(adapterInfo.isFallbackAdapter)}). Refusing to silently fall back to software.`
            );
        }
        if (preflightOnly) {
            const preflightReport = {
                ok: true,
                executable,
                platform: process.platform,
                userAgent: ua,
                adapterKind: adapterClass.adapterKind,
                adapterName: adapterClass.adapterName,
                qualificationStatus: adapterClass.qualificationStatus,
                browserAdapter: adapterInfo,
            };
            console.log(JSON.stringify(preflightReport, null, 2));
        } else {
        const timeouts = getModeTimeouts({adapterClass});
        const {runs: modeRuns, allowSoftwareCompatBoundary} = planAdapterModeRuns({
            adapterClass,
            modes,
            tiers,
            sppOverride,
            resolution,
        });
        if (p6VT || p7Pressure) {
            for (const run of modeRuns) {
                run.scene = p7Pressure ? 'vt-pressure' : 'vt';
                run.expectedSpp = null;
            }
        }
        const runBudget = computeWebGPUBrowserBudget({
            modeCount: modeRuns.length,
            adapterClass,
        });
        shutdownTimeoutMs = runBudget.shutdownTimeoutMs;

        const results = await runIsolatedModeSessions({
            modeRuns, p1Lifecycle,
            totalBudgetMs: runBudget.totalModesBudgetMs,
            runSingleMode: async (runSpec, runKey) => {
                const {mode, tier} = runSpec;
                return await withIsolatedChromeSession(runKey, async ({
                    command,
                    evaluate,
                    until,
                    consoleLines,
                    validationErrors,
                    pageExceptions,
                    fatalErrors,
                }) => {
                    let record, modeAdapter, engineAdapter, deviceRequests;
                    try {
                        // Verify adapter availability inside this fresh isolated Chrome process.
                        await command('Page.navigate', {url: `${baseUrl}/__probe.html`});
                        await until(() => evaluate('document.readyState === "complete"'), `probe page (${runKey})`, timeouts.probeTimeoutMs);
                        const modeProbe = await evaluate(buildAdapterProbeExpression(timeouts.probeTimeoutMs, probeOptions));
                        if (!modeProbe || !modeProbe.available || !modeProbe.adapter) {
                            const reason = modeProbe?.reason || 'navigator.gpu.requestAdapter() returned null';
                            record = classifyModeRunOutcome({
                                runSpec,
                                adapterClass,
                                errorReason: reason,
                                consoleLogs: consoleLines,
                                pageErrors: pageExceptions,
                                validationErrors,
                                allowSoftwareCompatBoundary,
                            });
                        } else {
                            modeAdapter = checkModeAdapter(adapterInfo, modeProbe.adapter, requireHardware);
                            const url = buildModeRunUrl(baseUrl, runSpec, {
                                resolution, sppOverride, p1Lifecycle, p4Wlg2, p5bFallback, p6VT, p7Seconds,
                                sponzaWorldGI: process.env.PRIMAL_WEBGPU_SPONZA_WORLD_GI === '1',
                            });
                            if (observeEngine) {
                                await command('Page.addScriptToEvaluateOnNewDocument', {source: buildEngineAdapterObserver()});
                            }
                            await command('Page.navigate', {url});

                            const report = await until(async () => {
                                if (fatalErrors.length > 0) throw new Error('Fatal WebGPU init error: ' + fatalErrors.join('; '));
                                if (pageExceptions.length > 0) throw new Error('Browser exception: ' + pageExceptions.join('; '));
                                return await evaluate('window.__PRIMAL_WEBGPU_GI_REPORT || window.__PRIMAL_WEBGPU_REPORT || null');
                            }, `WebGPU report (mode=${mode}, tier=${tier})`, timeouts.reportTimeoutMs);

                            if (showWindow) {
                                await command('Page.bringToFront');
                                consoleLines.push('Visibility after publish: ' + await evaluate('document.visibilityState'));
                            }
                            const live = await until(async () => {
                                if (fatalErrors.length > 0) throw new Error('Fatal WebGPU init error: ' + fatalErrors.join('; '));
                                if (pageExceptions.length > 0) throw new Error('Browser exception: ' + pageExceptions.join('; '));
                                return await evaluate('window.__PRIMAL_WEBGPU_LIVE || null');
                            }, `WebGPU live frames (mode=${mode}, tier=${tier})`, timeouts.liveTimeoutMs);

                            if (observeEngine) {
                                deviceRequests = await evaluate('window.__PRIMAL_DEVICE_ADAPTERS || []');
                                engineAdapter = checkEngineAdapter(modeProbe.adapter, deviceRequests);
                            }
                            const sessionState = await evaluate(`(() => {
                                const c = document.querySelector('canvas');
                                return {
                                    visibilityState: document.visibilityState,
                                    canvasWidth: c ? c.width : 0,
                                    canvasHeight: c ? c.height : 0,
                                };
                            })()`);

                            const shot = await command('Page.captureScreenshot', {format: 'png'});
                            const shotPath = join(outDir, `browser-webgpu-mode${mode}-${tier}.png`);
                            await writeFile(shotPath, Buffer.from(shot.data, 'base64'));

                            const validation = validateSessionAndReport(runSpec, {
                                sessionState,
                                report,
                                validationErrors,
                                p1Lifecycle, p4Wlg2, p5bFallback, p6VT, p7Seconds,
                            });
                            record = classifyModeRunOutcome({
                                runSpec,
                                adapterClass: modeAdapter,
                                sessionState,
                                report,
                                live,
                                screenshot: shotPath,
                                validation,
                                consoleLogs: consoleLines,
                                pageErrors: pageExceptions,
                                validationErrors,
                                allowSoftwareCompatBoundary,
                            });
                        }
                    } catch (runErr) {
                        const runReason = runErr && runErr.message ? String(runErr.message) : String(runErr);
                        record = classifyModeRunOutcome({
                            runSpec,
                            adapterClass,
                            errorReason: runReason,
                            consoleLogs: consoleLines,
                            pageErrors: pageExceptions,
                            validationErrors,
                            allowSoftwareCompatBoundary,
                        });
                    }

                    if (modeAdapter) record.modeAdapter = modeAdapter;
                    if (engineAdapter) record.engineAdapter = engineAdapter;
                    else if (deviceRequests) record.deviceRequests = deviceRequests;
                    allConsoleLines.push(...consoleLines.map(line => `[${runKey}] ${line}`));
                    allPageExceptions.push(...pageExceptions.map(line => `[${runKey}] ${line}`));
                    allValidationErrors.push(...validationErrors.map(line => `[${runKey}] ${line}`));

                    if (record.status === MODE_RUN_STATUS.SOFTWARE_ONLY && record.softwareBoundaryExceeded) {
                        console.warn(`[verify_webgpu_browser] ${runKey} -> software_only (sync boundary): ${record.failureReason}`);
                    } else if (record.status === MODE_RUN_STATUS.UNAVAILABLE) {
                        console.warn(`[verify_webgpu_browser] ${runKey} -> unavailable: ${record.reason}`);
                    } else if (record.status === MODE_RUN_STATUS.FAILED) {
                        const diag = formatDiagnosticsTail({
                            consoleLogs: consoleLines,
                            pageErrors: pageExceptions,
                            validationErrors,
                        });
                        console.error(`[verify_webgpu_browser] ${runKey} -> failed: ${record.failureReason}\n${diag}`);
                    } else {
                        console.log(`[verify_webgpu_browser] ${runKey} -> ${record.status}`);
                    }

                    return record;
                });
            },
            onModeComplete: async (runKey, record, partialResults) => {
                // Persist per-mode result immediately so timeouts/crashes never lose diagnostics.
                await writeFile(
                    join(outDir, `browser-webgpu-${runKey}.json`),
                    JSON.stringify({runKey, ...record}, null, 2) + '\n',
                );
                await writeFile(
                    join(outDir, 'browser-webgpu-summary.partial.json'),
                    JSON.stringify({
                        platform: process.platform,
                        userAgent: ua,
                        adapterKind: adapterClass.adapterKind,
                        adapterName: adapterClass.adapterName,
                        assetIssues: server.getAssetIssues(),
                        runs: partialResults,
                    }, null, 2) + '\n',
                );
            },
        });

        try {
            const summary = finalizeAdapterVerificationSummary({
                platform: process.platform,
                userAgent: ua,
                adapterInfo,
                adapterClass,
                runs: results,
                allowSoftwareCompatBoundary,
                consoleLogs: allConsoleLines,
                pageErrors: allPageExceptions,
                validationErrors: allValidationErrors,
                assetIssues: server.getAssetIssues(),
                diagnosticConfig,
            });
            await writeFile(join(outDir, 'browser-webgpu-summary.json'), JSON.stringify(summary, null, 2) + '\n');
            console.log(JSON.stringify(summary, null, 2));
            if (summary.status === 'failed') {
                process.exitCode = 1;
            }
        } catch (err) {
            const reason = err && err.message ? String(err.message) : String(err);
            const diag = formatDiagnosticsTail({
                consoleLogs: allConsoleLines,
                pageErrors: allPageExceptions,
                validationErrors: allValidationErrors,
            });
            console.error(`[verify_webgpu_browser] FAILED during summary finalization: ${reason}\n${diag}`);
            const summary = {
                ...buildFailureSummary({
                    platform: process.platform,
                    userAgent: ua,
                    adapterInfo,
                    reason,
                    failedRun: null,
                    consoleLogs: allConsoleLines,
                    pageErrors: allPageExceptions,
                    validationErrors: allValidationErrors,
                    runs: results,
                }),
                assetIssues: server.getAssetIssues(),
            };
            await writeFile(join(outDir, 'browser-webgpu-summary.json'), JSON.stringify(summary, null, 2) + '\n');
            console.log(JSON.stringify(summary, null, 2));
            process.exitCode = 1;
        }
        }
    }
} catch (fatalErr) {
    const reason = fatalErr && fatalErr.message ? String(fatalErr.message) : String(fatalErr);
    console.error(`[verify_webgpu_browser] FATAL: ${reason}`);
    const summary = {
        ...buildFailureSummary({
            platform: process.platform,
            userAgent: '',
            adapterInfo: null,
            reason,
            failedRun: 'startup',
            consoleLogs: allConsoleLines,
            pageErrors: allPageExceptions,
            validationErrors: allValidationErrors,
            runs: {},
        }),
        assetIssues: server.getAssetIssues(),
    };
    if (!preflightOnly) {
        await writeFile(join(outDir, 'browser-webgpu-summary.json'), JSON.stringify(summary, null, 2) + '\n');
    }
    console.log(JSON.stringify(summary, null, 2));
    process.exitCode = 1;
} finally {
    await shutdownVerifierResources({
        server,
        sockets: activeSockets,
        chromeProcesses: activeChromeProcesses,
        exitCode: process.exitCode ?? 0,
        hardTimeoutMs: shutdownTimeoutMs,
    });
}
