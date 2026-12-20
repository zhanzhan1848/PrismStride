(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const canvas = byId('canvas');
  const loading = byId('loading');
  const bar = byId('loading-bar');
  const status = byId('message');
  const viewport = byId('viewport');
  const header = document.querySelector('header');
  const footer = byId('keys');
  const embedded = window.parent !== window;
  document.querySelector('.engine').hidden = embedded;
  let lastHeight = 0;
  const resize = new ResizeObserver(() => {
    const scene = viewport.parentElement;
    const bars = header.offsetHeight + footer.offsetHeight;
    const available = scene.clientHeight - bars;
    viewport.style.setProperty('--fitted-width', Math.max(0, Math.floor(available * 16 / 9)) + 'px');
    // Fit portrait pages to the canvas and the actual wrapped control rows.
    const height = Math.ceil(scene.clientWidth * 9 / 16) + bars;
    if (embedded && height !== lastHeight) {
      window.parent.postMessage({type: 'play-size', height}, location.origin);
      lastHeight = height;
    }
  });
  for (const element of [viewport.parentElement, header, footer]) resize.observe(element);

  let failed = false;
  function fail(reason) {
    if (failed) return;
    failed = true;
    loading.hidden = false;
    byId('hud').hidden = true;
    byId('retry').hidden = false;
    bar.hidden = true;
    status.textContent = String(reason);
  }
  byId('retry').onclick = () => location.reload();
  if (!navigator.gpu || !window.isSecureContext) {
    fail('需要支持 WebGPU 的浏览器，请通过 HTTPS 或 localhost 打开。');
    return;
  }

  const held = new Set();
  const actions = new Map([['Space', 0], ['KeyE', 0], ['KeyQ', 0], ['KeyR', 0]]);
  const movement = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD']);
  const sunKeys = new Map([
    ['KeyJ', {axis: 0, sign: -1}], ['KeyL', {axis: 0, sign: 1}],
    ['KeyI', {axis: 1, sign: 1}], ['KeyK', {axis: 1, sign: -1}]
  ]);
  const sunDelta = [0, 0]; // yaw and elevation, radians
  const tap = 5 * Math.PI / 180, speed = 45 * Math.PI / 180 / 1000;
  function advanceSun(key, now) {
    const turn = sunKeys.get(key);
    if (!turn || now <= turn.since) return;
    sunDelta[turn.axis] += turn.sign * (now - turn.since) * speed;
    turn.since = now;
  }
  let pointer = null, lastX = 0, lastY = 0, dx = 0, dy = 0;
  function clearInput() {
    held.clear();
    for (const key of actions.keys()) actions.set(key, 0);
    sunDelta.fill(0);
    dx = dy = 0;
    if (pointer !== null && canvas.hasPointerCapture(pointer)) canvas.releasePointerCapture(pointer);
    pointer = null;
  }
  // Store rising edges across render frames. A quick tap still counts on a slow GPU.
  window.addEventListener('keydown', event => {
    const code = event.code;
    if (!loading.hidden || event.altKey || event.ctrlKey || event.metaKey ||
        (!movement.has(code) && !actions.has(code) && !sunKeys.has(code))) return;
    event.preventDefault();
    if (event.repeat || held.has(code)) return;
    if (code === 'KeyR') clearInput();
    if (actions.has(code)) actions.set(code, Math.min(5, actions.get(code) + 1));
    const turn = sunKeys.get(code);
    if (turn) {
      // Give a tap an immediate step, then integrate only time beyond that step.
      sunDelta[turn.axis] += turn.sign * tap;
      turn.since = performance.now() + tap / speed;
    }
    held.add(code);
  });
  window.addEventListener('keyup', event => {
    if (held.delete(event.code)) advanceSun(event.code, performance.now());
  });
  window.addEventListener('blur', clearInput);
  document.addEventListener('visibilitychange', clearInput);
  canvas.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    canvas.focus({preventScroll: true});
    pointer = e.pointerId;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(pointer);
  });
  function drag(e) {
    if (e.pointerId !== pointer) return;
    // A busy renderer can coalesce moves. Include the release position too.
    dx += e.clientX - lastX;
    dy += e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
  }
  canvas.addEventListener('pointermove', drag);
  canvas.addEventListener('pointerup', drag);
  canvas.addEventListener('lostpointercapture', () => { pointer = null; });

  function take(key) {
    const count = actions.get(key);
    if (count) actions.set(key, count - 1);
    return Number(count > 0);
  }
  function gauge(id, value) {
    const meter = byId(id);
    if (meter.value === value) return;
    meter.value = value;
    meter.nextElementSibling.textContent = String(value);
  }
  window.primalPlay = {
    takeInput() {
      if (take('KeyR')) return [0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
      const now = performance.now();
      for (const key of held) advanceSun(key, now);
      const input = [held.has('KeyW') - held.has('KeyS'), held.has('KeyD') - held.has('KeyA'),
        -dx * .003, -dy * .003, take('Space'), take('KeyE'), take('KeyQ'), ...sunDelta, 0];
      dx = dy = 0;
      sunDelta.fill(0);
      return input;
    },
    frame(health, mana, lamp, count, x, y, z, grounded, sunYaw, sunElevation) {
      if (failed) return;
      const previous = this.state;
      this.state = {health, mana, lamp, count, x, y, z, grounded, sunYaw, sunElevation,
                    frame: (previous?.frame || 0) + 1};
      gauge('hp', health);
      gauge('mp', mana);
      if (previous?.count !== count) byId('charges').textContent = (5 - count) + ' / 5';
      if (previous?.lamp !== lamp) byId('lamp').textContent = ['灯光已关', '灯光 · 一级', '灯光 · 二级'][lamp];
      if (!previous) {
        loading.hidden = true;
        byId('hud').hidden = byId('lamp').hidden = false;
        if (embedded) window.parent.postMessage({type: 'play-loaded'}, location.origin);
        else canvas.focus({preventScroll: true});
      }
    },
    fail
  };

  if (!window.DAWN_PLAY_ROBOT || !window.DawnAssetLoader || !window.DAWN_GI_INPUTS) {
    fail('资源清单读取失败，请刷新页面。');
    return;
  }
  // Match Dynamic GI's tangent-frame geometry and global SDF for the probe passes.
  const modelPath = '/assets/SponzaTangentFrames.model';
  const items = window.DAWN_ASSETS.filter(item => item.fsPath !== '/assets/Sponza.model')
    .concat(window.DAWN_GI_INPUTS, window.DAWN_PLAY_ROBOT);
  let mount;
  const fs = new Promise(resolve => { mount = resolve; });
  const ready = DawnAssetLoader.stageAssets(items, {
    modelPath, fs, fetch: window.fetch.bind(window), crypto: window.crypto, cacheStorage: window.caches,
    progress(done, total, bytes, size) {
      if (failed) return;
      bar.value = 95 * bytes / size;
      status.textContent = '正在载入中庭与机器人  ' + (bytes / 1e6).toFixed(1) + ' / ' + (size / 1e6).toFixed(1) + ' MB';
    }
  }).then(() => true, reason => { fail('场景加载失败 · ' + reason.message); return false; });
  window.Module = {
    canvas,
    preRun: [() => {
      addRunDependency('play-assets');
      mount(FS);
      ready.then(ok => {
        if (!ok) return;
        FS.mkdirTree('/EngineTest');
        FS.symlink('/assets', '/EngineTest/assets');
        bar.removeAttribute('value');
        status.textContent = '正在初始化物理与动态全局光照…';
        removeRunDependency('play-assets');
      }).catch(reason => fail(reason.message));
    }],
    onAbort: reason => fail('引擎已停止 · ' + reason)
  };
  const script = document.createElement('script');
  script.src = 'TestDawnWASM.js';
  script.onerror = () => fail('无法载入 WebAssembly 引擎。');
  document.body.appendChild(script);
})();
