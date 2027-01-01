"use strict";
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { runInNewContext } = require("node:vm");
const { script, processor } = JSON.parse(readFileSync(0, "utf8"));
const settle = () => new Promise(resolve => setImmediate(resolve));

// Model committed IDB requests, including a write that aborts after request creation.
function storage() {
  const recordings = new Map();
  const blocks = new Map();
  const database = {
    recordings, blocks, removals: new Map(),
    transaction(name, mode, options) {
      assert.equal(options.durability, "strict");
      const transaction = {
        objectStore() {
          function request(operation) {
            const result = {};
            queueMicrotask(() => {
              if (name === "blocks" && mode === "readwrite" && database.full) {
                transaction.onabort();
                return;
              }
              result.result = operation();
              transaction.oncomplete();
            });
            return result;
          }
          if (name === "recordings") return {
            add: record => request(() => {
              assert(!recordings.has(record.id));
              recordings.set(record.id, structuredClone(record));
              blocks.set(record.id, []);
            }),
            getAll: () => request(() => structuredClone([...recordings.values()])),
            delete: id => request(() => recordings.delete(id)),
            put: record => request(() => recordings.set(record.id, structuredClone(record)))
          };
          return {
            add: (samples, [id, index]) => request(() => {
              assert.equal(blocks.get(id).length, index);
              blocks.get(id).push(samples.slice());
            }),
            get: ([id,index]) => request(() => blocks.get(id)?.[index]),
            delete: ([[id]]) => request(() => blocks.delete(id)),
            count: ([[id]]) => request(() => blocks.get(id).length),
            getAll: ([[id, first], [, last]]) => request(() => blocks.get(id).slice(first, last + 1))
          };
        }
      };
      return transaction;
    }
  };
  return database;
}

class Element {
  style = { setProperty() {} };
  textContent = "";
  paused = true;
  pause() { this.paused = true; }
  async play() { this.played = true; this.paused = false; }
  showPopover() { this.ontoggle({ newState: "open" }); }
  hidePopover() { this.ontoggle({ newState: "closed" }); }
  click() { this.clicked = true; }
  attributes = new Map();
  setAttribute(name, text) { this.attributes.set(name, text); if (this.constructor.observedAttributes?.includes(name)) this.attributeChangedCallback(); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  removeAttribute(name) { this.attributes.delete(name); }
  hasAttribute(name) { return this.attributes.has(name); }
  toggleAttribute(name, wanted) { if (wanted) this.attributes.set(name, ""); else this.attributes.delete(name); }
  checkVisibility() { return true; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 28, height: 28 }; }
  remove() { this.removed = true; if (this.parent) this.parent.children = this.parent.children.filter(child => child !== this); }
  children = [];
  append(...items) { for (const item of items) item.parent = this; this.children.push(...items); }
  replaceChildren(...items) { this.children = []; this.append(...items); }
  replaceWith(item) { item.parent = this.parent; this.parent.children = this.parent.children.map(child => child === this ? item : child); }
  contains(item) { return this === item || this.children.some(child => child.contains(item)); }
  querySelector(wanted) { return find(this, wanted.match(/data-icon=(\w+)/)[1]); }
  focus() { this.focused = true; }
  get lastChild() { return this.children.at(-1); }
  get parentElement() { return this.parent; }
  closest() { return null; }
}

// The first part below an element with this icon or class.
function find(element, wanted) {
  for (const child of element.children) {
    if (child.getAttribute("data-icon") === wanted || child.className === wanted) return child;
    const inside = find(child, wanted);
    if (inside) return inside;
  }
}
const doubleClick = button => { button.onclick(); button.onclick(); };
const rowState = row => find(row, "t3-recordings-state").textContent;

function makeWindow(database, locks = new Set(), sampleRate = 16000) {
  const harness = { requests: [], locks, status: 201, stopped: false, root: new Element(), passed: 0 };
  let Processor;
  runInNewContext(processor, {
    Float32Array, sampleRate,
    registerProcessor(name, implementation) {
      assert.equal(name, "t3-pcm-capture");
      Processor = implementation;
    },
    AudioWorkletProcessor: class {
      port = { postMessage: data => harness.node.port.onmessage({ data }) };
    }
  });
  const track = {
    readyState: "live",
    stop() { harness.stopped = true; },
    addEventListener(event, callback) { if (event === "ended") harness.unplug = callback; }
  };
  harness.track = track;
  harness.stored = () => [...database.blocks.values()].flat().length;
  runInNewContext(script, {
    localStorage: {
      getItem: key => database.removals.get(key) || null,
      setItem: (key,value) => database.removals.set(key,value),
      removeItem: key => database.removals.delete(key)
    },
    URL: {createObjectURL(blob) { harness.wav = blob; return "blob:test"; }, revokeObjectURL() {}},
    Blob, AbortSignal, crypto, performance: { now: () => performance.now() + harness.passed }, history: { pushState: (state, title, path) => { harness.path = path; } }, Promise, Float32Array, setTimeout: (callback, ms) => setTimeout(callback, ms).unref(), clearTimeout, queueMicrotask,
    setInterval(callback, duration) {
      if (duration === 30000) harness.retry = callback;
      if (duration === 1000) harness.watchdog = callback;
    },
    clearInterval() {},
    window: { addEventListener(type, callback) { if (type === "online") harness.online = callback; else harness[type] = callback; } },
    location: { protocol: "t3code:", hostname: "app" },
    ResizeObserver: class { observe() {} disconnect() {} },
    HTMLElement: Element, document: {
      createElement: tag => tag === "a" ? (harness.link = new Element()) : new Element(), documentElement: harness.root, elementFromPoint: () => null,
      body: { prepend(button) { harness.fallback = button; } }
    },
    customElements: { define(name, constructor) { harness.Control = constructor; } },
    IDBKeyRange: { bound: (first, last) => [first, last] },
    indexedDB: { open() {
      const request = { result: database };
      queueMicrotask(() => request.onsuccess());
      return request;
    } },
    navigator: {
      storage: { estimate: async () => ({ quota: 1e9, usage: 0 }), persist: async () => true },
      mediaDevices: {
        enumerateDevices: async () => [{ kind: "audioinput", deviceId: "external" }],
        getUserMedia: async constraints => {
        harness.constraints = constraints;
        await harness.permission;
        return { getAudioTracks: () => [track], getTracks: () => [track] };
      } },
      locks: { async request(name, options, callback) {
        if (locks.has(name)) return callback(null);
        locks.add(name);
        try { return await (callback || options)({ name }); }
        finally { locks.delete(name); }
      } }
    },
    AudioContext: class {
      audioWorklet = { addModule: async url => assert.match(url, /^\/assets\/pcmWorklet-[\w-]+\.js$/) };
      createMediaStreamSource() { return { connect() {} }; }
      resume() {}
      close() {}
    },
    AudioWorkletNode: class {
      constructor() {
        harness.node = this;
        harness.processor = new Processor();
      }
      connect() {}
      disconnect() {}
      port = { postMessage: data => harness.processor.port.onmessage({ data }), close() {} };
    },
    fetch: async (url, options) => {
      if (url.endsWith("/discard")) {
        harness.removing = JSON.parse(options.body).mode;
        if (harness.status === 0) throw Error("offline");
        return {ok:true, json:async () => ({state:"removed"})};
      }
      if (url.endsWith("/status") || url.endsWith("/retry")) {
        if (url.endsWith("/retry")) harness.retried = true;
        return {ok:true, json:async () => ({threadTitle:"First chat", projectTitle:"Project", ...harness.server, ...harness.servers?.[url.split("/").at(-2)]})};
      }
      harness.requests.push({ url, ...options });
      if (harness.status === 0) throw Error("offline");
      return { ok: harness.status >= 200 && harness.status < 300, status: harness.status };
    }
  });
  harness.mount = (thread = "original") => {
    const control = new harness.Control();
    control.setAttribute("environment-id", "00000000-0000-0000-0000-000000000000");
    control.microphones = [{ deviceId: "unavailable" }, { deviceId: "external" }, { kind: "default" }];
    control.setAttribute("thread-id", thread);
    control.setAttribute("project-id", "project");
    control.setAttribute("mic-busy", "no");
    control.connectedCallback();
    return control;
  };
  return harness;
}

async function start(harness, thread) {
  const control = harness.mount(thread);
  await settle();
  const environment = control.getAttribute("environment-id");
  control.setAttribute("environment-id", "other-environment");
  assert(control.button.disabled);
  assert.match(control.button.title, /your-server/);
  control.setAttribute("environment-id", environment);
  control.setAttribute("mic-busy", "yes");
  assert(control.button.disabled);
  assert.match(control.button.title, /Dictation/);
  control.setAttribute("mic-busy", "no");
  assert(!control.button.disabled);
  assert.equal(control.getAttribute("data-phase"), "idle");
  assert(control.time.hidden && control.meter.hidden && control.pause.hidden && control.discard.hidden && control.target.hidden);
  assert.equal(control.button.getAttribute("aria-label"), "Record conversation");
  assert.equal(control.children.at(-2), control.button);
  doubleClick(control.button);
  await settle();
  assert.equal(control.getAttribute("data-phase"), "recording");
  assert.equal(control.button.getAttribute("aria-label"), "Stop and transcribe");
  assert(control.target.hidden && control.toggle.hidden);
  harness.passed += 1000;
  assert.equal(harness.constraints.audio.deviceId.exact, "external");
  assert(harness.root.hasAttribute("data-t3-recording"));
  return control;
}

async function verify() {
  const database = storage();
  const first = makeWindow(database);
  const original = await start(first);
  original.disconnectedCallback();
  await settle();
  assert.match(first.fallback.textContent, /Stop/);
  const switched = first.mount("different");
  await settle();
  assert(first.fallback.removed);
  switched.setAttribute("project-id", "other-project");
  const audio = new Float32Array(1600).fill(0.5);
  const quiet = new Float32Array(1600);
  first.status = 0;
  for (let index = 0; index < 300; index++) first.processor.process([[audio, quiet]]);
  await settle();
  assert.equal(first.requests.length, 1);
  assert.equal(switched.time.textContent, "0:30");
  assert(!switched.target.hidden && /First chat/.test(switched.target.textContent));
  const second = makeWindow(database, first.locks);
  second.status = 204;
  await settle();
  assert.deepEqual(second.requests.map(request => request.method), ["PUT"]);
  first.status = 503;
  first.processor.process([[new Float32Array([0.75, -0.125])]]);
  switched.button.onclick();
  await settle();
  assert(first.stopped);
  assert(!first.root.hasAttribute("data-t3-recording"));
  assert.equal(first.requests.length, 2);
  const [id] = database.recordings.keys();
  assert.match(id, /^[a-f\d-]{36}$/);
  assert.equal(database.blocks.get(id).length, 301);
  const reopened = makeWindow(database);
  reopened.status = 202;
  await settle();
  assert.deepEqual(reopened.requests.map(request => request.method), ["PUT", "POST"]);
  const base = "https://recorder.example.test:8447/recordings/" + id;
  const [part, finish] = reopened.requests;
  assert.equal(part.url, base + "/1");
  assert.equal(finish.url, base + "/finish");
  assert.deepEqual(JSON.parse(finish.body), { count: 2, threadId: "original", projectId: "project" });
  const firstPart = first.requests[0];
  assert.equal(firstPart.url, base + "/0");
  assert.equal(firstPart.body.size, 1920000);
  assert.equal(Buffer.from(await firstPart.body.arrayBuffer()).readFloatLE(), 0.25);
  const tail = Buffer.from(await part.body.arrayBuffer());
  assert.equal(tail.length, 8);
  assert.equal(tail.readFloatLE(), 0.75);
  assert.equal(tail.readFloatLE(4), -0.125);
  for (const request of [...first.requests, ...second.requests, ...reopened.requests]) {
    assert.equal(request.headers.Authorization, "Bearer test-only");
    assert.equal(request.redirect, "error");
    assert.equal(request.credentials, "omit");
  }
  await reopened.online();
  assert.equal(reopened.requests.length, 2);
  assert.equal(database.blocks.get(id).length, 301);
  await first.retry();
  assert.doesNotMatch(switched.status.textContent, /Retrying/);
  console.log("PASS worklet stereo mix, LE samples, short tail, target binding, offline retry, second window, reload, 2xx");

  const crashStorage = storage();
  const crash = makeWindow(crashStorage, new Set(), 48000);
  await start(crash, "");
  for (let index = 0; index < 76; index++) crash.processor.process([[audio.subarray(0, 128)]]);
  await settle();
  const afterCrash = makeWindow(crashStorage);
  await settle();
  assert.equal(afterCrash.requests[0].body.size, 2 * 1600 * 4);
  assert.equal(JSON.parse(afterCrash.requests[1].body).threadId, null);
  assert.match(afterCrash.mount().status.textContent, /cut off/);
  const draft = crash.mount("");
  assert(draft.target.hidden);
  draft.setAttribute("project-id", "another");
  assert(!draft.target.hidden);
  console.log("PASS 48 kHz resampling, abrupt close before Stop, draft recovery");

  const disk = storage();
  const interrupted = makeWindow(disk);
  const button = await start(interrupted);
  interrupted.processor.process([[audio]]);
  await settle();
  disk.full = true;
  interrupted.processor.process([[audio]]);
  await settle();
  assert(interrupted.stopped);
  assert.match(button.status.textContent, /Storage failed/);
  assert.equal(interrupted.requests[0].body.size, 6400);
  console.log("PASS failed commit stops mic and sends only the durable prefix");

  const cancel = makeWindow(storage());
  const permission = Promise.withResolvers();
  cancel.permission = permission.promise;
  const waiting = cancel.mount();
  await settle();
  waiting.button.onclick();
  await settle();
  assert.equal(waiting.button.getAttribute("aria-label"), "Cancel");
  assert(!waiting.button.disabled);
  cancel.passed += 1000;
  waiting.button.onclick();
  await settle();
  assert(!cancel.root.hasAttribute("data-t3-recording"));
  permission.resolve();
  await settle();
  assert(cancel.stopped);
  assert.equal(cancel.requests.length, 0);
  console.log("PASS cancelling a pending microphone request releases the late stream");

  const muted = makeWindow(storage());
  const visible = await start(muted);
  muted.track.muted = true;
  muted.watchdog();
  assert.match(visible.status.textContent, /No microphone audio/);
  assert(!muted.stopped);
  muted.track.muted = false;
  muted.processor.process([[audio]]);
  muted.watchdog();
  assert.match(visible.status.textContent, /resumed/);
  muted.unplug();
  await settle();
  assert(muted.stopped);
  assert.match(visible.status.textContent, /interrupted/);
  assert.equal(muted.requests[0].body.size, 6400);
  console.log("PASS environment guard, preferred input, hidden composer, mute and resume, unplug");

  const capture = makeWindow(storage());
  const recorder = await start(capture);
  capture.processor.process([[audio]]);
  await settle();
  assert(recorder.bars.some(bar => parseFloat(bar.style.height) > 2));
  const next = capture.mount("elsewhere");
  assert.match(next.target.textContent, /First chat/);
  const storedBefore = capture.stored();
  next.pause.onclick();
  assert(!capture.track.enabled);
  for (let index = 0; index < 5; index++) capture.processor.process([[audio]]);
  await settle();
  assert.equal(capture.stored(), storedBefore + 1);
  assert.equal(next.pause.getAttribute("aria-label"), "Resume");
  assert.equal(next.getAttribute("data-phase"), "paused");
  assert(!next.pause.hidden && !next.discard.hidden);
  capture.watchdog();
  assert.doesNotMatch(next.status.textContent, /No microphone/);
  recorder.pause.onclick();
  assert(capture.track.enabled);
  capture.processor.process([[audio]]);
  await settle();
  assert.equal(capture.stored(), storedBefore + 2);
  recorder.pause.onclick();
  capture.server = {state:"transcribing", processedSeconds:720, totalSeconds:2040};
  next.button.onclick();
  await settle();
  assert(capture.stopped);
  assert.equal(next.progress.textContent, "Transcribing 35%");
  assert.match(next.toggle.title, /First chat · Transcribing · 12:00 of 34:00/);
  assert.equal(next.toggle.getAttribute("data-state"), "working");
  assert(next.status.hidden);
  next.panel.showPopover();
  await settle();
  assert.equal(next.list.children.length, 1);
  for (const [state, label] of [["waiting","Waiting for the agent to finish"],["checking","Checking delivery"],["failed","Transcription failed"],["delivered","Delivered"]]) {
    capture.server = {state, retryable:state === "failed", threadId:"mcp:launch:1"};
    await capture.retry();
    await settle();
    const row = next.list.children[0];
    assert.equal(rowState(row), label);
    assert.equal(next.toggle.getAttribute("data-state"), {waiting:"working",checking:"working",failed:"",delivered:"done"}[state]);
    assert.equal(next.progress.textContent, {waiting:"Waiting for agent",checking:"Checking delivery",failed:"",delivered:"Delivered"}[state]);
    assert.equal(Boolean(find(row, "retry")), state === "failed");
    if (state === "failed") { await find(row, "retry").onclick(); assert(capture.retried); }
  }
  find(next.list.children[0], "t3-recordings-name").onclick();
  assert.equal(capture.path, "/00000000-0000-0000-0000-000000000000/mcp%3Alaunch%3A1");
  assert(!next.open);
  next.panel.showPopover();
  let stopped = 0;
  const press = key => capture.keydown({ key, preventDefault() {}, stopImmediatePropagation() { stopped++; } });
  press("a"); press("Escape"); press("Escape");
  assert(!next.open && stopped === 1);
  const speechless = storage(), silent = makeWindow(speechless);
  const quietControl = await start(silent);
  silent.processor.process([[audio]]);
  silent.server = {state:"silent"};
  quietControl.button.onclick();
  await settle();
  assert.equal(quietControl.toggle.getAttribute("data-state"), "attention");
  assert(quietControl.status.hidden && !quietControl.open);
  assert.equal(quietControl.progress.textContent, "No speech heard");
  quietControl.panel.showPopover();
  await settle();
  assert.equal(quietControl.toggle.getAttribute("data-state"), "");
  assert.equal(rowState(quietControl.list.children[0]), "No speech detected");
  console.log("PASS Esc closes only an open library, no-speech result shows on the icon and never as a bar");
  console.log("PASS level, pause, resume, stop paused, original title, measured progress, history, retry and delivery");
  const files = storage();
  const saved = makeWindow(files);
  const panel = await start(saved);
  saved.server = {state:"delivered"};
  saved.processor.process([[new Float32Array([0.25,-0.5,1,-1])]]);
  panel.button.onclick();
  await settle();
  panel.panel.showPopover();
  await settle();
  assert.match(panel.storage.textContent,/1 recording/);
  const savedRow = panel.list.children[0];
  await find(savedRow, "play").onclick();
  assert(panel.player.played);
  assert.equal(panel.position.max, 8 / 32000);
  await find(savedRow, "pause").onclick();
  assert(panel.player.paused);
  const wav = Buffer.from(await saved.wav.arrayBuffer());
  assert.equal(wav.toString("ascii",0,4),"RIFF");
  assert.equal(wav.readUInt32LE(24),16000);
  assert.equal(wav.readUInt32LE(40),8);
  assert.deepEqual([...new Int16Array(wav.buffer,wav.byteOffset+44,4)],[8192,-16384,32767,-32768]);
  await find(savedRow, "download").onclick();
  assert(saved.link.clicked);
  assert.match(saved.link.download, /^Recording-.*[.]wav$/);
  assert.deepEqual(Buffer.from(await saved.wav.arrayBuffer()), wav);
  const remove = find(savedRow, "trash");
  doubleClick(remove);
  await settle();
  assert.equal(remove.textContent, "Remove?");
  assert.equal(files.recordings.size,1);
  saved.passed += 1000;
  remove.onclick();
  await settle();
  assert.equal(saved.removing,"remove");
  assert.equal(files.recordings.size,0);
  assert.equal(files.blocks.size,0);
  const pending = storage(), offline = makeWindow(pending);
  const live = await start(offline);
  for (let i=0;i<300;i++) offline.processor.process([[audio]]);
  await settle();
  assert.equal(offline.requests.length,1);
  offline.status = 0;
  doubleClick(live.discard);
  await settle();
  assert(!offline.stopped);
  offline.passed += 1000;
  let held = 0;
  offline.keydown({ key: "Enter", repeat: true, target: { closest: () => live }, preventDefault() { held++; } });
  assert.equal(held, 1);
  live.discard.onclick();
  assert.equal(live.time.textContent, "Discarding…");
  await settle();
  assert(offline.stopped);
  assert.equal(offline.removing,"discard");
  assert.equal(pending.removals.size,1);
  assert(!offline.requests.some(request => request.url.endsWith("/finish")));
  const reconnected = makeWindow(pending);
  await settle();
  assert.equal(reconnected.removing,"discard");
  assert.equal(pending.recordings.size,0);
  assert.equal(pending.blocks.size,0);
  assert.equal(pending.removals.size,0);
  assert.equal(reconnected.requests.length,0);
  console.log("PASS playback PCM samples, storage, confirm removal, discard after upload, reconnect without delivery");
  const archive = storage();
  for (let i=0; i<13; i++) {
    const id = crypto.randomUUID();
    archive.recordings.set(id,{id,closed:true,accepted:true,started:i,projectId:"project"});
    archive.blocks.set(id,[new Float32Array(1600), new Float32Array(50)]);
  }
  const old = makeWindow(archive);
  old.server = {state:"delivered"};
  const library = old.mount();
  await settle();
  library.panel.showPopover();
  await settle();
  assert.match(library.storage.textContent,/13 recordings · 86 KB/);
  const older = library.list.children.at(-1);
  assert.equal(older.textContent,"Show older recordings");
  older.onclick();
  await settle();
  assert.equal(library.list.children.length,13);
  assert(find(library.list.children.at(-1), "play"));
  console.log("PASS WAV download, exact history size including short tails, older recordings");
  // An older problem must not hide behind newer good recordings, and an open question survives progress elsewhere.
  const mixed = storage();
  for (const [id, started] of [["old", 1], ["middle", 2], ["new", 3]]) {
    mixed.recordings.set(id, {id, closed:true, accepted:true, started, projectId:"project", threadId:"thread"});
    mixed.blocks.set(id, [new Float32Array(1600)]);
  }
  const several = makeWindow(mixed);
  several.servers = {old:{state:"silent"}, middle:{state:"delivered"}, new:{state:"delivered"}};
  const shelf = several.mount();
  await settle();
  assert.equal(shelf.toggle.getAttribute("data-state"), "attention");
  several.servers.new = {state:"transcribing", processedSeconds:1, totalSeconds:10};
  const reopenedShelf = makeWindow(mixed);
  reopenedShelf.servers = several.servers;
  const list = reopenedShelf.mount();
  await settle();
  assert.equal(list.progress.textContent, "Transcribing 10%");
  list.panel.showPopover();
  await settle();
  const question = find(list.list.children[1], "trash");
  question.onclick();
  assert(!list.toggle.hasAttribute("data-problem"));
  several.servers.new.processedSeconds = 5;
  await reopenedShelf.retry();
  await settle();
  assert.equal(list.progress.textContent, "Transcribing 50%");
  assert.equal(find(list.list.children[1], "trash"), question);
  assert.equal(question.textContent, "Remove?");
  list.panel.hidePopover();
  assert.equal(question.textContent, "");
  console.log("PASS older problem stays visible, open question survives progress, double clicks never discard, remove or stop");

  const deaf = makeWindow(storage());
  const talker = await start(deaf);
  const nothing = new Float32Array(1600);
  const hear = async (samples, seconds) => { deaf.passed += seconds * 1000; for (let index = 0; index < 4; index++) deaf.processor.process([[samples]]); deaf.watchdog(); await settle(); };
  await hear(nothing, 15);
  assert(talker.status.hidden);
  await hear(nothing, 6);
  assert.match(talker.status.textContent, /No sound from/);
  assert(!deaf.stopped);
  await hear(audio, 1);
  assert(talker.status.hidden);
  deaf.track.muted = true;
  deaf.watchdog();
  deaf.track.muted = false;
  await hear(audio, 1);
  assert.match(talker.status.textContent, /gap/);
  for (let second = 0; second < 6; second++) await hear(nothing, 1);  // The level fades for two seconds.
  await hear(nothing, 21);
  assert.match(talker.status.textContent, /No sound from/);
  await hear(audio, 1);
  assert.match(talker.status.textContent, /gap/);
  talker.status.onclick();
  await hear(nothing, 5);
  talker.pause.onclick();
  await hear(nothing, 60);
  talker.pause.onclick();
  await hear(nothing, 1);
  assert(talker.status.hidden);
  console.log("PASS a silent microphone is named after 20 seconds, speech or a pause clears it");
  const long = makeWindow(storage());
  const control = await start(long);
  for (let minute = 0; minute < 30; minute++) {
    for (let index = 0; index < 600; index++) long.processor.process([[audio]]);
    await settle();
  }
  assert.equal(long.requests.length, 60);
  assert.equal(long.requests.reduce((total, part) => total + part.body.size, 0), 115200000);
  long.status = 500;
  control.button.onclick();
  await settle();
  assert.equal(long.requests.at(-1).method, "POST");
  long.status = 200;
  await long.retry();
  assert.equal(long.requests.length, 62);
  assert.equal(long.requests[60].body, long.requests[61].body);
  assert.equal(JSON.parse(long.requests[61].body).count, 60);
  console.log("PASS 30 synthetic minutes, 18,000 commits, 60 parts, retried finish without reupload");
}
verify().catch(error => { console.error(error); process.exitCode = 1; });
