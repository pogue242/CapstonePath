// Opens the map in headless Chrome and hands it files from disk by intercepting its requests, so no web server is needed.
import { spawn } from 'node:child_process'; import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os';
export async function open(root, { w = 1280, h = 850, mobile = false, tiles = false } = {}) {
  const prof = fs.mkdtempSync(path.join(os.tmpdir(), 'cp-')), port = 9300 + Math.floor(Math.random() * 600);
  const ch = spawn('google-chrome', ['--headless=new', '--remote-debugging-port=' + port, '--user-data-dir=' + prof, '--no-first-run', `--window-size=${w},${h}`, 'about:blank'], { stdio: 'ignore' });
  let t; for (let i = 0; i < 60 && !t; i++) { await new Promise(r => setTimeout(r, 250)); try { t = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x => x.type === 'page'); } catch {} }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const wait = new Map(), logs = [];
  const send = (method, params = {}) => new Promise((ok, no) => { wait.set(++id, [ok, no]); ws.send(JSON.stringify({ id, method, params })); });
  const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
  ws.onmessage = m => { const d = JSON.parse(m.data);
    if (d.id) { const [ok, no] = wait.get(d.id); d.error ? no(new Error(d.error.message)) : ok(d.result); return; }
    if (d.method === 'Runtime.exceptionThrown') logs.push('EXC ' + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
    if (d.method === 'Runtime.consoleAPICalled' && ['warning', 'error'].includes(d.params.type)) logs.push(d.params.args.map(a => a.value ?? a.description).join(' '));
    if (d.method === 'Fetch.requestPaused') { const u = new URL(d.params.request.url), r = d.params.requestId;
      if (u.host !== 'local.test') return tiles ? send('Fetch.continueRequest', { requestId: r }) : send('Fetch.failRequest', { requestId: r, errorReason: 'Aborted' });
      const f = path.join(root, decodeURIComponent(u.pathname)); const ok = fs.existsSync(f);
      send('Fetch.fulfillRequest', { requestId: r, responseCode: ok ? 200 : 404, responseHeaders: [{ name: 'Content-Type', value: types[path.extname(f)] || 'application/octet-stream' }], body: ok ? fs.readFileSync(f).toString('base64') : '' }).catch(() => {}); } };
  await send('Runtime.enable'); await send('Page.enable'); await send('Fetch.enable', { patterns: [{ urlPattern: '*' }] });
  if (mobile) await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 2, mobile: true });
  await send('Page.navigate', { url: 'https://local.test/pedestrian-map.html' });
  const ev = async e => { const r = await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description); return r.result.value; };
  for (let i = 0; i < 200; i++) { await new Promise(r => setTimeout(r, 250)); if (await ev(`document.getElementById('status')?.textContent.startsWith('Ready')`).catch(() => 0)) break; }
  return { ev, logs, shot: async f => fs.writeFileSync(f, Buffer.from((await send('Page.captureScreenshot')).data, 'base64')),
    close: async () => { await send('Browser.close').catch(() => {}); setTimeout(() => fs.rmSync(prof, { recursive: true, force: true }), 500); } };
}
