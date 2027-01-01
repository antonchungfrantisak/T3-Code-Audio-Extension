function installConversationRecorder(configuration) {
  "use strict";
  const { baseUrl, token, worklet, environmentId, environmentName } = configuration;
  document.currentScript?.remove();
  if (location.protocol !== "t3code:" || location.hostname !== "app") return;

  const blocksPerPart = 300;
  const doublePress = 500;
  const controls = new Set();
  let database;
  let active;
  let warning = "";
  let scanning = false;
  let rescan = false;
  let fallback;

  const audioSizes = new Map();
  let historyLimit = 12;
  let storedBytes = 0;
  let recordingCount = 0;
  let historyChanged = false;
  const removalKey = id => "t3-audio-removal:" + id;
  const removalMode = id => localStorage.getItem(removalKey(id));
  const blockRange = id => IDBKeyRange.bound([id, 0], [id, Number.MAX_SAFE_INTEGER]);
  const sizeLabel = bytes => bytes >= 1000000000 ? (bytes / 1e9).toFixed(2) + " GB"
    : bytes >= 1000000 ? (bytes / 1e6).toFixed(1) + " MB" : Math.ceil(bytes / 1000) + " KB";

  async function measureAudio(recording) {
    if (recording.closed && audioSizes.has(recording.id)) return;
    const id = recording.id;
    const count = await transaction("blocks", "readonly", store => store.count(blockRange(id)));
    const tail = count ? await transaction("blocks", "readonly", store => store.get([id, count - 1])) : null;
    // The PCM worklet fills 1600-sample blocks except for the final flush.
    const bytes = count ? (count - 1) * 6400 + (tail?.byteLength || 0) : 0;
    if (recording.closed) audioSizes.set(id, bytes);
    recording.bytes = bytes;
  }

  async function wavFile(recording) {
    const id = recording.id;
    const count = await transaction("blocks", "readonly", store => store.count(blockRange(id)));
    if (!count) throw Error("No saved audio");
    const chunks = [];
    let bytes = 0;
    for (let first = 0; first < count; first += blocksPerPart) {
      const end = Math.min(first + blocksPerPart, count);
      const range = IDBKeyRange.bound([id, first], [id, end - 1]);
      const blocks = await transaction("blocks", "readonly", store => store.getAll(range));
      if (blocks.length !== end - first) throw Error("Incomplete audio");
      const samples = new Int16Array(blocks.reduce((sum, block) => sum + block.length, 0));
      let offset = 0;
      for (const block of blocks) {
        for (const value of block) samples[offset++] = Math.max(-32768, Math.min(32767, Math.round(value * 32768)));
      }
      chunks.push(new Blob([samples]));
      bytes += samples.byteLength;
    }
    if (bytes > 0xffffffff - 36) throw Error("WAV size limit");
    const header = new DataView(new ArrayBuffer(44));
    for (const [position, text] of [[0, "RIFF"], [8, "WAVEfmt "], [36, "data"]])
      for (let i = 0; i < text.length; i++) header.setUint8(position + i, text.charCodeAt(i));
    for (const [position, value] of [[4, 36 + bytes], [16, 16], [24, 16000], [28, 32000], [40, bytes]])
      header.setUint32(position, value, true);
    for (const [position, value] of [[20, 1], [22, 1], [32, 2], [34, 16]])
      header.setUint16(position, value, true);
    return new Blob([header, ...chunks], {type: "audio/wav"});
  }

  function releaseAudio(control) {
    control.playingId = null;
    control.player.pause();
    control.player.removeAttribute("src");
    if (control.audioUrl) URL.revokeObjectURL(control.audioUrl);
    control.audioUrl = null;
    paintPlayback(control);
  }

  function paintPlayback(control) {
    const loaded = Boolean(control.audioUrl);
    for (const [id, row] of control.rows) {
      const chosen = id === control.playingId;
      if (chosen && !loaded) setIcon(row.play, "spinner", "Preparing the audio…");
      else if (chosen && !control.player.paused) setIcon(row.play, "pause", "Pause playback");
      else setIcon(row.play, "play", "Play");
      if (loaded && chosen && row.lastChild !== control.position) row.append(control.position);
    }
    if (!loaded || !control.rows.has(control.playingId)) control.position.remove();
  }

  function paintPosition(control) {
    const { player, position } = control;
    position.value = player.currentTime;
    position.style.setProperty("--played", 100 * player.currentTime / position.max + "%");
  }

  async function playAudio(control, item) {
    if (control.playingId === item.id) {
      if (!control.audioUrl) return;
      if (control.player.paused) await control.player.play().catch(() => {});
      else control.player.pause();
      return;
    }
    releaseAudio(control);
    control.playingId = item.id;
    paintPlayback(control);
    try {
      const wav = await wavFile(item);
      if (removalMode(item.id) || control.playingId !== item.id) return;
      control.audioUrl = URL.createObjectURL(wav);
      control.player.src = control.audioUrl;
      control.position.max = (wav.size - 44) / 32000;
      paintPosition(control);
      await control.player.play().catch(() => {});
      paintPlayback(control);
    } catch {
      if (control.playingId === item.id) releaseAudio(control);
      warning = "Could not prepare the saved audio";
      refresh();
    }
  }

  async function downloadAudio(item, button) {
    button.disabled = true;
    try {
      const wav = await wavFile(item);
      if (removalMode(item.id)) return;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(wav);
      link.download = "Recording-" + new Date(item.started).toISOString().replace(/[:.]/g, "-") + ".wav";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    } catch {
      warning = "Could not prepare the saved audio";
      refresh();
    } finally { button.disabled = false; }
  }

  // The icon turns into a worded question for six seconds. A double click or key press only asks.
  function confirmAction(button, question, perform) {
    const ask = button.onclick;
    const timer = setTimeout(() => button.withdrawQuestion(), 6000);
    button.withdrawQuestion = () => {
      clearTimeout(timer);
      button.textContent = "";
      button.onclick = ask;
      button.withdrawQuestion = undefined;
    };
    button.textContent = question;
    const asked = performance.now();
    button.onclick = () => {
      if (performance.now() - asked < doublePress) return;
      button.withdrawQuestion();
      perform();
    };
  }

  function requestRemoval(item, mode) {
    if (mode === "discard" && (!item || active !== item || item.phase)) return;
    try { localStorage.setItem(removalKey(item.id), mode); }
    catch { warning = "Cannot save removal request. Recording kept."; refresh(); return; }
    for (const control of controls) if (control.playingId === item.id) releaseAudio(control);
    if (mode === "discard") stopCapture(item);
    else void scanUploads();
    refresh();
  }

  async function removeAudio(id, mode) {
    const response = await send(id, "discard", "POST", JSON.stringify({mode}), "application/json");
    if ((await response.json()).state !== "removed") throw Error("Removal pending");
    // A durable intent blocks finish across reloads until both copies have been handled.
    await transaction("blocks", "readwrite", store => store.delete(blockRange(id)));
    await transaction("recordings", "readwrite", store => store.delete(id));
    localStorage.removeItem(removalKey(id));
    audioSizes.delete(id);
    states.delete(id);
    failedUploads.delete(id);
    recent = recent.filter(item => item.id !== id);
  }


  const failedUploads = new Set();
  const states = new Map();
  let recent = [];
  let refreshing = false;
  const labels = {
    uploading: "Uploading", queued: "Queued", transcribing: "Transcribing",
    waiting: "Waiting for the agent to finish", retrying: "Retrying automatically", paused: "Waiting for live recording", connecting: "Waiting for server", silent: "No speech detected", delivered: "Delivered",
    failed: "Transcription failed", checking: "Checking delivery", unknown: "Status unavailable"
  };
  function duration(seconds) {
    const minutes = Math.floor(seconds / 60);
    return (minutes < 60 ? minutes : Math.floor(minutes / 60) + ":" + String(minutes % 60).padStart(2, "0"))
      + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
  }
  function destination(recording) {
    const info = states.get(recording.id);
    return info?.threadTitle || (!recording.threadId ? "New chat" + (info?.projectTitle ? " · " + info.projectTitle : "")
      : "Chat " + recording.threadId.slice(-8));
  }
  function description(recording) {
    if (removalMode(recording.id)) return "Removing";
    const info = states.get(recording.id);
    if (info?.offline && recording.closed) return "Status unavailable · reconnecting";
    if (!recording.closed) return failedUploads.has(recording.id) ? "Upload paused, retrying" : "Uploading";
    if (info?.state === "waiting" && !info.projectTitle) return "Project is archived";
    const elapsed = info?.processedSeconds;
    const total = info?.totalSeconds;
    if (info?.state === "transcribing" && Number.isFinite(elapsed) && total > 0)
      return "Transcribing · " + duration(Math.min(elapsed, total)) + " of " + duration(total);
    return labels[info?.state] || "Sent for transcription";
  }
  async function readStatus(recording, retry = false) {
    const {id, threadId, projectId} = recording;
    try {
      const response = await send(id, retry ? "retry" : "status", "POST",
        JSON.stringify({threadId, projectId}), "application/json");
      const info = await response.json();
      if (info.state === "delivered") info.deliveredAt = states.has(id) ? Date.now() : 0;
      states.set(id, info);
    } catch {
      states.set(id, {...states.get(id), offline: true});
    }
  }
  async function refreshHistory() {
    if (!database) return;
    if (refreshing) { historyChanged = true; return; }
    refreshing = true;
    try {
      const records = await transaction("recordings", "readonly", store => store.getAll());
      const saved = records.filter(item => item.id !== active?.id && (!item.closed || item.accepted || removalMode(item.id)));
      await Promise.all(saved.map(measureAudio));
      storedBytes = saved.reduce((sum,item) => sum + (audioSizes.get(item.id) ?? item.bytes ?? 0), 0);
      recordingCount = saved.length;
      recent = saved
        .sort((a,b) => b.started - a.started).slice(0, historyLimit);
      const pending = recent.filter(item => {
        const info = states.get(item.id);
        return !removalMode(item.id) && !["delivered","silent"].includes(info?.state) && (item.closed || !info?.threadTitle);
      });
      if (active && (active.samples >= 480000 || !states.get(active.id)?.projectTitle)) pending.push(active);
      await Promise.all(pending.map(item => readStatus(item)));
    } catch {
      warning = "Cannot read recording history";
    } finally {
      refreshing = false;
      refresh();
      if (historyChanged) { historyChanged = false; void refreshHistory(); }
    }
  }

  function setText(element, text) {
    if (element.textContent !== text) element.textContent = text;
  }
  function setIcon(button, icon, label) {
    button.setAttribute("data-icon", icon);
    button.setAttribute("aria-label", label);
    button.title = label;
  }
  function iconButton(icon, label, click) {
    const button = document.createElement("button");
    button.type = "button";
    button.onclick = click;
    setIcon(button, icon, label);
    return button;
  }
  function part(tag, className) {
    const element = document.createElement(tag);
    element.className = className;
    return element;
  }

  // The audio system keeps running while paused: after AudioContext.suspend() the sound sometimes never
  // came back (check_pauses.cjs). The muted microphone delivers silence, and nothing of it is saved.
  function togglePause() {
    const session = active;
    if (!session || session.phase) return;
    session.paused = !session.paused;
    session.microphone.enabled = !session.paused;
    session.unfinishedBlock = session.paused;
    session.lastSound = performance.now();
    if (warning.startsWith("No ")) warning = "";
    session.levels = [];
    refresh();
  }

  async function retryRecording(item, button) {
    button.disabled = true;
    try { if (!item.closed) await scanUploads(); else await readStatus(item, true); }
    finally { button.disabled = false; refresh(); }
  }

  function buildControl(control) {
    // While recording, these surround the record button and form one capsule.
    control.time = part("span", "t3-recorder-time");
    control.meter = part("span", "t3-recorder-meter");
    control.meter.setAttribute("aria-hidden", "true");
    control.bars = Array.from({ length: 14 }, () => document.createElement("i"));
    control.meter.append(...control.bars);
    control.target = part("span", "t3-recorder-target");
    control.pause = iconButton("pause", "Pause", togglePause);
    control.discard = iconButton("trash", "Discard recording", () => {
      const recording = active;
      confirmAction(control.discard, "Discard?", () => requestRemoval(recording, "discard"));
    });

    control.panel = part("div", "t3-recordings dropdown-glass");
    control.panel.setAttribute("popover", "auto");
    control.panel.setAttribute("role", "dialog");
    control.panel.setAttribute("aria-label", "Recordings");
    control.panel.ontoggle = event => {
      control.open = event.newState === "open";
      if (control.open) void refreshHistory();
      else {
        releaseAudio(control);
        for (const row of control.rows.values()) row.removal?.withdrawQuestion?.();
      }
      control.render();
    };
    const heading = part("header", "t3-recordings-heading");
    const title = document.createElement("strong");
    title.textContent = "Recordings";
    control.storage = document.createElement("span");
    heading.append(title, control.storage);
    control.list = part("div", "t3-recordings-list");
    control.panel.append(heading, control.list);

    control.rows = new Map();
    control.position = document.createElement("input");
    control.position.type = "range";
    control.position.min = 0;
    control.position.step = 0.1;
    control.position.setAttribute("aria-label", "Playback position");
    control.position.oninput = () => {
      control.player.currentTime = Number(control.position.value);
      paintPosition(control);
    };
    control.player = document.createElement("audio");
    control.player.onplay = control.player.onpause = () => paintPlayback(control);
    control.player.ontimeupdate = () => paintPosition(control);

    control.toggle = iconButton("recordings", "Recordings");
    control.progress = document.createElement("span");
    control.toggle.append(control.progress);
    control.toggle.popoverTargetElement = control.panel;
  }

  function paintLevels(control) {
    const levels = active?.levels || [];
    control.bars.forEach((bar, index) => {
      bar.style.height = (2 + Math.round(14 * Math.sqrt(levels[index] || 0))) + "px";
    });
  }

  function renderCapsule(control) {
    const phase = !active ? "idle" : active.phase === "Saving…" ? "saving"
      : active.phase ? "starting" : active.paused ? "paused" : "recording";
    control.setAttribute("data-phase", phase);
    const capturing = phase === "recording" || phase === "paused";
    control.time.hidden = !active;
    control.meter.hidden = phase !== "recording";
    control.pause.hidden = control.discard.hidden = !capturing;
    if (!capturing) control.discard.withdrawQuestion?.();
    if (active) {
      setText(control.time, capturing ? (active.paused ? "Paused " : "") + recordedTime() : phase === "saving" ? (removalMode(active.id) ? "Discarding…" : "Saving…") : "Starting…");
      control.time.title = "The transcript goes to " + destination(active) + (active.device ? " · " + active.device : "");
    }
    // Name the chat only where he could mistake it: in every chat but the recorded one.
    const elsewhere = Boolean(active) && ((active.threadId || "") !== control.getAttribute("thread-id")
      || active.projectId !== control.getAttribute("project-id"));
    control.target.hidden = !elsewhere || Boolean(warning);
    setText(control.target, elsewhere ? "to " + destination(active) : "");
    control.target.title = control.target.textContent;
    setIcon(control.pause, phase === "paused" ? "resume" : "pause", phase === "paused" ? "Resume" : "Pause");
    paintLevels(control);

    const label = { idle: "Record conversation", starting: "Cancel", saving: "Please wait" }[phase] || "Stop and transcribe";
    const icon = { idle: "record", starting: "cancel", saving: "spinner" }[phase] || "stop";
    setIcon(control.button, icon, label);
    const obstacle = active ? "" : control.obstacle();
    control.button.disabled = phase === "saving" || Boolean(obstacle);
    if (obstacle) control.button.title = obstacle;
  }

  // Problems he has already read in the open library. Only those still listed are kept.
  let seenProblems = [];
  try { seenProblems = JSON.parse(localStorage.getItem("t3-recordings-seen")) || []; } catch {}
  const isProblem = item => ["failed", "silent"].includes(states.get(item.id)?.state);
  function rememberSeenProblems() {
    const listed = recent.filter(isProblem).map(item => item.id);
    if (listed.join() === seenProblems.join()) return;
    seenProblems = listed;
    localStorage.setItem("t3-recordings-seen", JSON.stringify(listed));
  }

  function progressOf(item) {
    const info = states.get(item.id);
    if (removalMode(item.id)) return ["working", "Removing…"];
    if (failedUploads.has(item.id)) return ["attention", "Upload paused"];
    if (isProblem(item)) return !seenProblems.includes(item.id)
      ? ["attention", info.state === "silent" ? "No speech heard" : "Not transcribed"] : ["", ""];
    if (info?.state === "delivered") return Date.now() - info.deliveredAt < 15000 ? ["done", "Delivered"] : ["", ""];
    if (info?.offline) return ["working", "Reconnecting…"];
    if (!item.closed) return ["working", "Sending…"];
    // The server names the project only while it can still receive a message.
    if (info?.state === "waiting") return info.projectTitle ? ["working", "Waiting for agent"] : ["attention", "Project is archived"];
    const words = { connecting: "Waiting for server", retrying: "Trying again", paused: "Waiting for a recording", checking: "Checking delivery" }[info?.state];
    if (words) return ["working", words];
    if (info?.state === "transcribing" && info.totalSeconds > 0 && Number.isFinite(info.processedSeconds))
      return ["working", "Transcribing " + Math.min(100, Math.round(100 * info.processedSeconds / info.totalSeconds)) + "%"];
    return ["working", "Transcribing…"];
  }

  function renderLibrary(control) {
    control.toggle.hidden = Boolean(active) || !recent.length || control.getAttribute("environment-id") !== environmentId;
    if (!recent.length) {
      if (control.open) control.panel.hidePopover();
      return;
    }
    if (control.open) rememberSeenProblems();
    // Work under way comes first, then a problem in any recording, then what has just arrived.
    const progress = recent.map(item => [item, ...progressOf(item)]);
    const [item, state, words] = ["working", "attention", "done", ""].map(wanted =>
      progress.find(([, found]) => found === wanted)).find(Boolean);
    control.toggle.setAttribute("data-state", state);
    // A problem elsewhere keeps its dot while the words follow the work.
    control.toggle.toggleAttribute("data-problem", state === "working" && progress.some(([, found]) => found === "attention"));
    setText(control.progress, words);
    setIcon(control.toggle, "recordings", state ? "Recordings · " + destination(item) + " · " + description(item) : "Recordings");
    if (!control.open) return;
    setText(control.storage, recordingCount + (recordingCount === 1 ? " recording · " : " recordings · ") + sizeLabel(storedBytes));
    // A row stays the same element while only its words change, so an open question, the keyboard focus
    // and the scroll position survive progress in any recording.
    const listed = recent.map(item => {
      const key = JSON.stringify([audioSizes.get(item.id) ?? item.bytes, destination(item), states.get(item.id)?.threadId,
        states.get(item.id)?.state, item.closed, states.get(item.id)?.retryable, failedUploads.has(item.id), removalMode(item.id)]);
      let row = control.rows.get(item.id);
      if (row?.key !== key) {
        const focused = row?.contains(document.activeElement) && document.activeElement;
        const replacement = recordingRow(control, item);
        replacement.key = key;
        row?.replaceWith(replacement);
        if (focused) replacement.querySelector(focused.hasAttribute("data-icon")
          ? "[data-icon=" + focused.getAttribute("data-icon") + "]" : ".t3-recordings-name")?.focus();
        row = replacement;
        control.rows.set(item.id, row);
      }
      setText(row.state, description(item));
      row.state.parentElement.title = description(item) + " · " + sizeLabel(audioSizes.get(item.id) ?? item.bytes ?? 0);
      return row;
    });
    for (const [id, row] of control.rows) if (!listed.includes(row)) { row.remove(); control.rows.delete(id); }
    if (recent.length < recordingCount) {
      if (!control.older) {
        control.older = part("button", "t3-recordings-older");
        control.older.type = "button";
        control.older.textContent = "Show older recordings";
        control.older.onclick = () => {
          historyLimit += 12;
          void refreshHistory();
        };
      }
      listed.push(control.older);
    } else control.older?.remove();
    if (listed.some((element, index) => control.list.children[index] !== element)) control.list.replaceChildren(...listed);
    paintPlayback(control);
  }

  function recordingRow(control, item) {
    const info = states.get(item.id);
    const bytes = audioSizes.get(item.id) ?? item.bytes ?? 0;
    const removing = removalMode(item.id);
    const failed = !removing && (failedUploads.has(item.id) || info?.retryable);
    const row = part("div", "t3-recordings-row");
    row.setAttribute("data-state", failed ? "failed" : removing ? "pending" : info?.state || "pending");
    row.play = iconButton("play", "Play", () => playAudio(control, item));
    row.play.disabled = !item.closed || !bytes || Boolean(removing);
    const name = part(info?.threadId ? "button" : "span", "t3-recordings-name");
    name.textContent = destination(item);
    name.title = (info?.threadId ? "Open " : "") + destination(item);
    if (info?.threadId) {
      name.type = "button";
      name.onclick = () => {
        control.panel.hidePopover();
        history.pushState(null, "", "/" + environmentId + "/" + encodeURIComponent(info.threadId));
      };
    }
    const detail = part("span", "t3-recordings-detail");
    detail.textContent = new Date(item.started).toLocaleString(undefined,
      { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) + " · " + duration(bytes / 64000);
    row.state = part("span", "t3-recordings-state");
    detail.append(row.state);
    const actions = part("span", "t3-recordings-actions");
    if (failed) {
      const retry = iconButton("retry", "Retry", () => retryRecording(item, retry));
      actions.append(retry);
    }
    if (item.closed && bytes && !removing) {
      const download = iconButton("download", "Download", () => downloadAudio(item, download));
      actions.append(download);
      if (["delivered", "silent", "failed"].includes(info?.state)) {
        const remove = iconButton("trash", info.state === "delivered" ? "Remove audio, keep the transcript" : "Remove recording",
          () => confirmAction(remove, "Remove?", () => requestRemoval(item, "remove")));
        actions.append(remove);
        row.removal = remove;
      }
    }
    row.append(row.play, name, detail, actions);
    return row;
  }

  function recordedTime() { return duration(active.samples / 16000); }

  // Settings and Usage lie over the chat, whose message box then still counts as visible.
  function covered(control) {
    const box = control.button.getBoundingClientRect();
    const front = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
    return Boolean(front) && !control.contains(front) && !front.contains(control);
  }

  function showFallback() {
    const composerVisible = active && [...controls].some(control =>
      control.button.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && !covered(control));
    if (!active || composerVisible) {
      fallback?.remove();
      fallback = undefined;
      return;
    }
    if (!fallback) {
      fallback = document.createElement("button");
      fallback.id = "t3-conversation-stop";
      fallback.type = "button";
      fallback.title = "Stop and transcribe";
      fallback.onclick = () => { if (active) stopCapture(active); };
      document.body.prepend(fallback);
    }
    fallback.toggleAttribute("data-paused", Boolean(active.paused));
    setText(fallback, [active.phase || (active.paused ? "Paused " : "") + recordedTime() + " · Stop", warning].filter(Boolean).join(" · "));
  }

  function refresh() {
    for (const control of controls) control.render();
    showFallback();
  }

  // T3 also listens for Esc, where it can stop a running agent. An open library takes it first.
  window.addEventListener("keydown", event => {
    // A key held down presses a button again and again.
    if (event.repeat && ["Enter", " "].includes(event.key) && event.target.closest?.("t3-conversation")) return event.preventDefault();
    if (event.key !== "Escape") return;
    const opened = [...controls].find(control => control.open);
    if (!opened) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    opened.panel.hidePopover();
  }, true);

  class ConversationControl extends HTMLElement {
    static observedAttributes = ["thread-id", "project-id", "mic-busy", "environment-id"];
    microphones = [];
    legacyMicrophone = "";

    connectedCallback() {
      if (!this.button) {
        this.status = document.createElement("span");
        this.status.setAttribute("role", "status");
        this.status.className = "t3-recorder-notice";
        this.status.onclick = () => { warning = ""; refresh(); };
        this.button = iconButton("record", "Record conversation", () => {
          // The second half of a double click on Record would stop what the first half started.
          if (active && performance.now() - active.pressed < doublePress) return;
          if (active) return stopCapture(active);
          if (this.obstacle()) return;
          const session = {
            id: crypto.randomUUID(),
            projectId: this.getAttribute("project-id"),
            threadId: this.getAttribute("thread-id") || null,
            order: this.microphones?.length ? this.microphones :
              this.legacyMicrophone ? [{ deviceId: this.legacyMicrophone }] : [],
            phase: "Starting… Cancel", pressed: performance.now(), samples: 0, writes: Promise.resolve(),
            stopped: Promise.withResolvers(), drained: Promise.withResolvers()
          };
          active = session;
          session.levels = [];
          void readStatus(session).then(refresh);
          document.documentElement.setAttribute("data-t3-recording", session.id);
          warning = "";
          refresh();
          void capture(session);
        });
        buildControl(this);
        // Record stays last: Stop then appears under the pointer, never the trash.
        this.append(this.time, this.meter, this.target, this.status, this.pause, this.discard, this.toggle, this.button, this.panel);
      }
      controls.add(this);
      this.render();
      const footer = this.closest("[data-chat-composer-footer]");
      this.widthObserver = new ResizeObserver(() => this.toggleAttribute("data-compact", footer.clientWidth < 560));
      if (footer) this.widthObserver.observe(footer);
      if (active) queueMicrotask(showFallback);
    }

    disconnectedCallback() {
      this.open = false;
      this.widthObserver.disconnect();
      releaseAudio(this);
      controls.delete(this);
      if (active) queueMicrotask(showFallback);
    }
    attributeChangedCallback() { if (this.button) this.render(); }
    obstacle() {
      if (this.getAttribute("environment-id") !== environmentId) return "Recording works in chats on " + (environmentName || "the configured server");
      if (!database) return "Recording storage is not ready";
      if (this.getAttribute("mic-busy") !== "no") return "Dictation is using the microphone";
      return this.getAttribute("project-id") && this.hasAttribute("thread-id") ? "" : "Open a project to record";
    }

    render() {
      renderCapsule(this);
      renderLibrary(this);
      // Only what he has to know now, inside the row of icons: the message box never grows.
      setText(this.status, warning);
      this.status.title = this.status.textContent + " · Click to dismiss";
      this.status.hidden = !this.status.textContent;
    }
  }

  // Request success can precede a failed commit. Advance counters only on completion.
  function transaction(storeName, mode, operation) {
    return new Promise((resolve, reject) => {
      const change = database.transaction(storeName, mode, { durability: "strict" });
      change.onabort = () => reject(change.error);
      const request = operation(change.objectStore(storeName));
      change.oncomplete = () => resolve(request.result);
    });
  }

  async function send(id, endpoint, method, body, contentType) {
    const response = await fetch(baseUrl + "/recordings/" + id + "/" + endpoint, {
      method, body, headers: { Authorization: "Bearer " + token, "Content-Type": contentType },
      redirect: "error", credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer",
      signal: AbortSignal.timeout(endpoint === "status" ? 6000 : 45000)
    });
    if (!response.ok) throw new Error("HTTP " + response.status);
    return response;
  }

  // A capture owns its UUID until the final write. Other windows may send durable
  // full parts, but only a lock holder may send a short part or finish a recording.
  async function upload(recording, closed) {
    const { id, threadId, projectId } = recording;
    const range = (start, end) => IDBKeyRange.bound([id, start], [id, end]);
    const blocks = await transaction("blocks", "readonly", store =>
      store.count(range(0, Number.MAX_SAFE_INTEGER)));
    const count = closed ? Math.ceil(blocks / blocksPerPart) : Math.floor(blocks / blocksPerPart);
    while (recording.sent < count) {
      const first = recording.sent * blocksPerPart;
      const end = Math.min(blocks, first + blocksPerPart);
      const parts = await transaction("blocks", "readonly", store => store.getAll(range(first, end - 1)));
      if (parts.length !== end - first) throw new Error("Missing audio block");
      if (removalMode(id)) return;
      await send(id, recording.sent, "PUT", new Blob(parts), "application/octet-stream");
      recording.sent++;
      await transaction("recordings", "readwrite", store => store.put(recording));
    }
    if (!closed || removalMode(id)) return;
    if (count) {
      await send(id, "finish", "POST", JSON.stringify({ count, threadId, projectId }), "application/json");
    }
    // A 2xx means accepted, not delivered to a chat. Keep the audio and target.
    recording.accepted = Boolean(count);
    recording.closed = true;
    await transaction("recordings", "readwrite", store => store.put(recording));
    if (!count) warning = "No audio saved";
  }

  function recordingLock(id) { return "t3-conversation:" + id; }

  async function scanUploads() {
    if (!database) return;
    if (scanning) { rescan = true; return; }
    scanning = true;
    try {
      await navigator.locks.request("t3-conversation-uploads", { ifAvailable: true }, async (owner) => {
        if (!owner) return;
        const records = await transaction("recordings", "readonly", store => store.getAll());
        for (const recording of records) {
          if (recording.closed && !removalMode(recording.id)) continue;
          try {
            await navigator.locks.request(recordingLock(recording.id), { ifAvailable: true }, async lock => {
              const mode = removalMode(recording.id);
              if (mode) {
                if (lock) await removeAudio(recording.id, mode);
                return;
              }
              if (lock && localStorage.getItem("t3-recording-live") === recording.id) {
                localStorage.removeItem("t3-recording-live");
                warning = "Recording was cut off. Saved part sent.";
                refresh();
              }
              await upload(recording, Boolean(lock));
              failedUploads.delete(recording.id);
            });
          } catch (error) {
            failedUploads.add(recording.id);
            // A refused discard stays pending: clearing it would send what he threw away.
            if (removalMode(recording.id) === "remove" && error?.message === "HTTP 409") {
              localStorage.removeItem(removalKey(recording.id));
              warning = "The server kept this recording";
            }
          }
        }
      });
    } catch {
      warning = "Cannot read saved recordings";
    } finally {
      scanning = false;
      void refreshHistory();
      refresh();
      if (rescan) { rescan = false; void scanUploads(); }
    }
  }

  function stopCapture(session, problem) {
    if (session !== active) return;
    if (problem) warning = problem;
    if (session.phase === "Saving…") return;
    session.phase = "Saving…";
    refresh();
    session.stopped.resolve();
  }

  function saveAudio(session, samples) {
    session.writes = session.writes.then(async () => {
      if (session.failed) return;
      // Intel and Apple Silicon use little-endian Float32Array storage.
      await transaction("blocks", "readwrite", store => store.add(samples, [session.id, session.blocks]));
      session.blocks++;
      session.samples += samples.length;
      if (session.blocks % 10 === 0) refresh();
      if (session.blocks % blocksPerPart === 0) void scanUploads();
    }).catch(() => {
      session.failed = true;
      stopCapture(session, "Storage failed. Saved part is sent.");
    });
  }

  async function requestMicrophone(session) {
    const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    if (session.phase === "Saving…") return;
    const inputs = devices.filter(device => device.kind === "audioinput" && device.deviceId);
    const preferred = session.order.find(entry => entry.kind === "default" || !inputs.length ||
      inputs.some(device => device.deviceId === entry.deviceId));
    if (preferred?.deviceId) {
      try {
        return await navigator.mediaDevices.getUserMedia({ audio: { deviceId: { exact: preferred.deviceId } } });
      } catch (error) {
        if (session.phase === "Saving…" || !["NotFoundError", "OverconstrainedError"].includes(error.name)) throw error;
      }
    }
    return navigator.mediaDevices.getUserMedia({ audio: true });
  }

  async function record(session) {
    const { id, threadId, projectId } = session;
    const estimate = await navigator.storage.estimate();
    const remaining = estimate.quota - estimate.usage;
    if (remaining < 16 * 1024 * 1024) {
      warning = "Not enough space to record";
      return;
    }
    // A refusal is no reason to alarm him: each part is on the server after 30 seconds.
    await navigator.storage.persist().catch(() => false);
    // 64 KB a second; the warning covers the two hours a talk may last.
    if (remaining < 500e6) warning = "Space for about " + Math.floor(remaining / 64000 / 60) + " minutes";
    if (session.phase === "Saving…") return;
    const permission = requestMicrophone(session);
    const media = await Promise.race([permission, session.stopped.promise]);
    if (!media) {
      void permission.then(stream => stream.getTracks().forEach(track => track.stop()), () => {});
      return;
    }
    let context, processor, watchdog;
    try {
      const interrupted = () => stopCapture(session, "Recording interrupted");
      const microphone = media.getAudioTracks()[0];
      session.microphone = microphone;
      session.device = microphone.label;
      microphone.addEventListener("ended", interrupted);
      context = session.context = new AudioContext();
      await Promise.race([context.audioWorklet.addModule(worklet), session.stopped.promise]);
      if (session.phase === "Saving…") return;
      processor = new AudioWorkletNode(context, "t3-pcm-capture", { channelCount: 1 });
      processor.onprocessorerror = interrupted;
      context.createMediaStreamSource(media).connect(processor);
      processor.connect(context.destination);
      await Promise.race([context.resume(), session.stopped.promise]);
      if (session.phase === "Saving…") return;
      if (microphone.readyState !== "live") return interrupted();
      session.blocks = 0;
      await transaction("recordings", "readwrite", store =>
        store.add({ id, threadId, projectId, sent: 0, started: Date.now() }));
      localStorage.setItem("t3-recording-live", id);
      if (session.phase === "Saving…") return;
      let lastBlock = session.lastSound = performance.now();
      processor.port.onmessage = ({ data }) => {
        if (typeof data === "number") {
          if (session.paused) return;
          if (data > 0.0004) session.lastSound = performance.now();
          session.levels.push(Math.min(1, Math.max(0, data)));
          if (session.levels.length > 14) session.levels.shift();
          for (const control of controls) paintLevels(control);
        } else if (data === "stopped") session.drained.resolve();
        else if (data instanceof Float32Array && data.length) {
          lastBlock = performance.now();
          // The block that was being filled at the click still holds his last words.
          if (session.paused && !session.unfinishedBlock) return;
          session.unfinishedBlock = false;
          saveAudio(session, data);
        }
      };
      let gap = false;
      watchdog = setInterval(() => {
        if (session.paused) return showFallback();
        const silent = performance.now() - lastBlock > 5000 || microphone.muted;
        if (silent) {
          gap = true;
          warning = "No microphone audio";
          if (context.state === "suspended") void context.resume().catch(() => {});
        } else if (gap && warning === "No microphone audio") {
          warning = "Audio resumed. There may be a gap.";
        }
        // Blocks arrive but hold nothing: a muted or wrong microphone, which a two-hour talk must not find out at the end.
        const soundless = "No sound from " + (session.device || "the microphone");
        if (!silent && performance.now() - session.lastSound > 20000) {
          if (warning !== soundless) session.earlierWarning = warning;
          warning = soundless;
        } else if (warning === soundless) warning = session.earlierWarning;
        refresh();
      }, 1000);
      processor.port.postMessage("start");
      session.phase = "";
      refresh();
      await session.stopped.promise;
      clearInterval(watchdog);
      processor.port.postMessage("stop");
      if (context.state === "suspended") void context.resume().catch(() => {});
      const deadline = setTimeout(() => {
        warning = "Interrupted. The end may be missing.";
        session.drained.resolve();
      }, 5000);
      await session.drained.promise;
      clearTimeout(deadline);
    } finally {
      clearInterval(watchdog);
      processor?.port.close();
      processor?.disconnect();
      media.getTracks().forEach(track => track.stop());
      void context?.close();
      await session.writes;
      localStorage.removeItem("t3-recording-live");
    }
  }

  async function capture(session) {
    try {
      await navigator.locks.request("t3-conversation-mic", { ifAvailable: true }, async lock => {
        if (!lock) { warning = "Recording in another window"; return; }
        await navigator.locks.request(recordingLock(session.id), () => record(session));
      });
    } catch (error) {
      warning = error?.name === "NotAllowedError" ? "Allow T3 to use the microphone in macOS"
        : ["NotFoundError", "NotReadableError"].includes(error?.name) ? "The microphone cannot be opened" : "Cannot record. Check the storage.";
    } finally {
      active = undefined;
      document.documentElement.removeAttribute("data-t3-recording");
      refresh();
      void refreshHistory();
      void scanUploads();
    }
  }

  customElements.define("t3-conversation", ConversationControl);
  try {
    if (!navigator.locks) throw new Error("Recorder requires Web Locks");
    const request = indexedDB.open("t3-conversations", 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("recordings", { keyPath: "id" });
      request.result.createObjectStore("blocks");
    };
    request.onerror = request.onblocked = () => { warning = "Recording storage unavailable"; refresh(); };
    request.onsuccess = () => {
      database = request.result;
      refresh();
      void scanUploads();
      window.addEventListener("online", scanUploads);
      setInterval(scanUploads, 30000);
      setInterval(() => {
        if (active || recent.some(item => !["delivered", "failed", "silent"].includes(states.get(item.id)?.state))) void refreshHistory();
        else if (recent.length) refresh();
      }, 5000);
    };
  } catch {
    warning = "Recording storage unavailable";
    refresh();
  }
}
