// Optional end-to-end test with actual WebGPU and Sponza. Use Node 22+ with
// Playwright installed, then pass a staged Pages directory and a screenshot folder.
const assert = require('node:assert/strict');
const {createServer} = require('node:http');
const {createReadStream} = require('node:fs');
const {stat, mkdir} = require('node:fs/promises');
const {join, extname, resolve, sep} = require('node:path');
const {chromium} = require('playwright');

async function test() {
  const root = resolve(process.argv[2]);
  const output = resolve(process.argv[3]);
  await mkdir(output, {recursive: true});
  const types = {'.html':'text/html; charset=utf-8', '.js':'text/javascript', '.css':'text/css', '.wasm':'application/wasm'};
  const server = createServer(async (req, res) => {
    const {pathname} = new URL(req.url, 'http://localhost');
    const path = join(root, decodeURIComponent(pathname === '/' ? '/index.html' : pathname));
    if (pathname === '/favicon.ico') return res.writeHead(204).end();
    const info = await stat(path).catch(() => null);
    if (!path.startsWith(root + sep) || !info?.isFile()) return res.writeHead(404).end();
    res.writeHead(200, {'Content-Type': types[extname(path)] || 'application/octet-stream', 'Content-Length':info.size});
    createReadStream(path).pipe(res);
  });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  let browser;
  try {
    browser = await chromium.launch({channel: 'chrome', headless: true,
      args: process.platform === 'darwin' ? ['--use-angle=metal'] : []});
    const page = await browser.newPage({viewport: {width: 1440, height: 940}});
    // Read the existing per-ray audit buffer without changing the shader or
    // the ray budget. A visible animated mesh alone doesn't prove GI sees it.
    await page.addInitScript(() => {
      if (!location.pathname.endsWith('/play.html') || !window.GPUDevice) return;
      const create = GPUDevice.prototype.createBindGroup;
      let measured;
      GPUDevice.prototype.createBindGroup = function(desc) {
        const r = [];
        for (const entry of desc.entries) r[entry.binding] = entry.resource;
        // Play measured radiance uses 96-byte hits, 16-byte audit records,
        // a ShadowParameters uniform and four cascades.
        if (r.length === 14 && r[9]?.size === 432 && r[1]?.size === 6 * r[5]?.size)
          measured = {device: this, audit: r[5], robot: r[3].size / 48};
        return create.call(this, desc);
      };
      window.dynamicHits = async () => {
        if (!measured) throw Error('Missing Play measured radiance pass');
        const {device, audit, robot} = measured;
        const buffer = device.createBuffer({size: audit.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        const cmd = device.createCommandEncoder();
        cmd.copyBufferToBuffer(audit.buffer, audit.offset || 0, buffer, 0, audit.size);
        device.queue.submit([cmd.finish()]);
        await buffer.mapAsync(GPUMapMode.READ);
        const data = new Uint32Array(buffer.getMappedRange());
        const hits = {cloth: 0, robot: 0};
        for (let i = 0; i < data.length; i += 4) if (data[i] === 5) {
          if (data[i+1] < robot) hits.cloth++;
          if (data[i+1] === robot) hits.robot++;
        }
        buffer.unmap();
        buffer.destroy();
        return hits;
      };
    });
    const faults = [];
    page.on('pageerror', error => { faults.push(error.message); console.error(error); });
    page.on('console', message => {
      const text = message.text();
      if (/validation error|device error|invalid (bind|command|render|compute|shader)|compilation error|uncaptured error/i.test(text))
        faults.push(text);
      if (faults.length || /DawnPlay|WorldLights|Initialized|error|fail|fps/i.test(text)) console.log(text.slice(0, 1400));
    });
    await page.goto('http://127.0.0.1:' + server.address().port + '/');
    assert.equal(await page.locator('#tabs .tab').first().getAttribute('data-tab'), 'play');
    const brand = page.locator('.masthead h1');
    assert.ok(await brand.isVisible());
    assert.match(await brand.innerText(), /PrismStride\s*棱跃引擎/);
    const tab = page.locator('[data-tab=play]');
    assert.equal(await tab.getAttribute('aria-pressed'), 'true');
    const frame = page.frame({url: /play\.html/});
    assert.ok(frame, 'no play iframe, check WebGPU availability');
    console.log('WebGPU', await frame.evaluate(async () => {
      const adapter = await navigator.gpu.requestAdapter();
      return [adapter?.info?.vendor, adapter?.info?.architecture, adapter?.info?.isFallbackAdapter];
    }));
    const wait = (fn, arg) => frame.waitForFunction(fn, arg, {timeout: 180000});
    const state = () => frame.evaluate(() => window.primalPlay.state);
    const advance = async frames => wait(n => window.primalPlay.state.frame >= n, (await state()).frame + frames);
    const shot = async name => {
      console.log(name, await state());
      await page.screenshot({path: join(output, name + '.png')});
    };
    // Compare low-resolution blocks of the presented image. WebGPU releases
    // the canvas's current texture on presentation, so sample a screenshot.
    const lighting = async () => {
      const png = await frame.locator('#canvas').screenshot();
      return page.evaluate(async encoded => {
        const bitmap = await createImageBitmap(new Blob([Uint8Array.from(atob(encoded), c => c.charCodeAt(0))]));
        const ctx = new OffscreenCanvas(64, 36).getContext('2d');
        ctx.drawImage(bitmap, 0, 0, 64, 36);
        bitmap.close();
        return Array.from(ctx.getImageData(0, 0, 64, 36).data);
      }, png.toString('base64'));
    };
    await wait(() => window.primalPlay?.state?.frame >= 5 || !document.getElementById('retry').hidden);
    assert.equal(await frame.locator('#retry').isVisible(), false, await frame.locator('#message').textContent());
    assert.equal((await state()).lamp, 1);
    assert.equal((await state()).mana, 100);
    await shot('spawn');
    let cloth = 0, robot = 0;
    for (let i = 0; i < 6 && !(cloth && robot); ++i) {
      await advance(1);
      const hits = await frame.evaluate(() => window.dynamicHits());
      cloth += hits.cloth;
      robot += hits.robot;
    }
    assert.ok(cloth && robot, 'DDGI must hit both the deformed cloth and the skinned robot');
    const start = await state();
    assert.ok(Number.isFinite(start.sunYaw) && Number.isFinite(start.sunElevation));
    await page.waitForTimeout(2500);
    console.log('Idle FPS', ((await state()).frame - start.frame) / 2.5);
    const resetScene = async () => {
      const before = await state();
      await page.keyboard.press('r');
      await wait(() => window.primalPlay.state.lamp === 1 && window.primalPlay.state.count === 0 &&
                       window.primalPlay.state.grounded);
      await advance(3);
      const after = await state();
      assert.ok(after.frame > before.frame, 'reset should keep the renderer running');
      for (const field of ['lamp', 'count', 'health', 'mana']) assert.equal(after[field], start[field], field);
      for (const field of ['x', 'y', 'z', 'sunYaw', 'sunElevation'])
        assert.ok(Math.abs(after[field] - start[field]) < .001, field + ' should return to its initial value');
      assert.equal(await frame.locator('#hp').evaluate(e => e.value), 100);
      assert.equal(await frame.locator('#mp').evaluate(e => e.value), 100);
      assert.equal(await frame.locator('#charges').textContent(), '5 / 5');
    };
    await shot('sun-before');
    const baseline = await lighting();
    const difference = pixels => pixels.reduce((sum, v, i) => sum + Math.abs(v - baseline[i]), 0) / baseline.length;
    for (const [key, field, sign, delay] of [
      ['j', 'sunYaw', -1, 500], ['l', 'sunYaw', 1, 0],
      ['i', 'sunElevation', 1, 0], ['k', 'sunElevation', -1, 500]
    ]) {
      const before = (await state())[field];
      await page.keyboard.press(key, {delay});
      await advance(2);
      const delta = sign * ((await state())[field] - before);
      assert.ok(delta > (delay ? .25 : .05), key + ' changed the sun by ' + delta + ' rad');
    }
    await advance(6);
    await shot('sun-after');
    await page.keyboard.press('i', {delay: 1900});
    await advance(25);
    const noon = difference(await lighting());
    await resetScene();
    await advance(24);
    const restored = difference(await lighting());
    console.log('Lighting difference from spawn', {noon, restored});
    assert.ok(noon > 5 && restored < noon / 2, 'old sunlight should not persist after R');
    for (const level of [2, 0, 1]) {
      await page.keyboard.press('e');
      await wait(level => window.primalPlay.state.lamp === level, level);
    }
    await page.keyboard.down('s');
    await wait(() => window.primalPlay.state.x < -.1);
    await page.keyboard.up('s');
    await page.keyboard.press('e');
    await wait(() => window.primalPlay.state.lamp === 2);
    await shot('headlights');
    await page.keyboard.down('e');
    await page.keyboard.down('e'); // Chrome auto-repeat must not re-toggle.
    await wait(() => window.primalPlay.state.lamp === 0);
    await page.keyboard.up('e');
    await shot('lights-off');
    await page.keyboard.press('e');
    await wait(() => window.primalPlay.state.lamp === 1);
    await page.keyboard.press('Space');
    await wait(() => window.primalPlay.state.y > .3);
    await wait(() => window.primalPlay.state.grounded);
    for (let i = 1; i <= 6; ++i) {
      const before = (await state()).frame;
      await page.keyboard.press('q');
      await wait(n => window.primalPlay.state.frame >= n + 2, before);
      assert.equal((await state()).count, Math.min(5, i));
      assert.equal(await frame.locator('#mp').evaluate(e => e.value), Math.max(100 - 20*i, 0));
    }
    await shot('orbs');
    await page.keyboard.down('d');
    await wait(() => window.primalPlay.state.z >= 1.9);
    await page.keyboard.up('d');
    await shot('curtain');
    await page.keyboard.down('a');
    await wait(() => window.primalPlay.state.z <= .1);
    await page.keyboard.up('a');
    await page.keyboard.down('w');
    await wait(() => window.primalPlay.state.x >= .3);
    await page.keyboard.up('w');
    await advance(2);
    const beforeTurn = await state();
    await page.mouse.move(420, 480);
    await page.mouse.down();
    await page.mouse.move(944, 480, {steps: 6});
    await page.mouse.up();
    await page.keyboard.down('w');
    await wait(z => window.primalPlay.state.z > z + .25, beforeTurn.z);
    await page.keyboard.up('w');
    assert.ok(Math.abs((await state()).x - beforeTurn.x) < .1, 'W should follow the rotated camera');
    assert.equal((await state()).mana, 0);
    await page.keyboard.press('e');
    await wait(() => window.primalPlay.state.lamp === 2);
    await resetScene();
    await shot('reset');
    await page.keyboard.press('q');
    await wait(() => window.primalPlay.state.count === 1);
    assert.equal((await state()).mana, 80, 'reset should restore the orb charges');
    await page.setViewportSize({width: 420, height: 780});
    await page.waitForTimeout(200);
    const bounds = await frame.evaluate(() => {
      const box = id => document.getElementById(id).getBoundingClientRect();
      return [box('canvas').bottom <= box('keys').top + 1, box('hud').left > box('canvas').left,
              box('hud').bottom < box('canvas').bottom, document.body.scrollWidth <= innerWidth];
    });
    assert.ok(bounds.every(Boolean), 'HUD and external controls should fit a narrow viewport');
    assert.deepEqual(faults, []);
  } finally {
    await browser?.close();
    server.close();
  }
}
test().catch(error => { console.error(error); process.exitCode = 1; });
