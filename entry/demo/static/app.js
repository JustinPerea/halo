// The demo page. Talks only to the local server's API (demo/SPEC.md).
(function () {
  const $ = (id) => document.getElementById(id);
  const THUMB = 16; // the range thumb's width in px, close enough across engines to place the words
  const state = { meta: null, character: null, seed: null, feeling: null, strength: 2, draw: 0, busy: false };

  async function get(path) {
    const r = await fetch(path);
    const body = await r.json();
    if (!r.ok) throw new Error(body.error || r.statusText);
    return body;
  }

  // A radio group of buttons with arrow-key movement, as a native radio group behaves.
  function radios(container, items, label, onPick, chosen) {
    container.textContent = "";
    items.forEach((item, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "radio");
      b.className = container.classList.contains("chips") ? "chip" : "option";
      const on = chosen === item.value;
      b.setAttribute("aria-checked", on ? "true" : "false");
      b.tabIndex = on || (chosen == null && i === 0) ? 0 : -1;
      label(b, item);
      b.addEventListener("click", () => pick(i));
      b.addEventListener("keydown", (e) => {
        const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (!d) return;
        e.preventDefault();
        const j = (i + d + items.length) % items.length;
        pick(j);
        container.children[j].focus();
      });
      container.appendChild(b);
    });
    function pick(i) {
      [...container.children].forEach((c, j) => {
        c.setAttribute("aria-checked", j === i ? "true" : "false");
        c.tabIndex = j === i ? 0 : -1;
      });
      onPick(items[i].value);
    }
  }

  function strengthWord() { return state.meta.strengths[state.strength]; }

  function ready() {
    const ok = state.character && state.seed != null && state.feeling && !state.busy;
    $("write").disabled = !ok;
    $("again").disabled = !ok || state.draw === null;
  }

  async function refreshNote() {
    if (!(state.character && state.seed != null && state.feeling)) return;
    const q = new URLSearchParams({ character: state.character, seed: state.seed, feeling: state.feeling,
                                    strength: strengthWord() });
    try {
      const n = await get("/api/note?" + q);
      $("note").textContent = n.note;
      $("from-scene").textContent = n.from_scene;
    } catch (e) { $("note").textContent = e.message; }
  }

  async function pickCharacter(id) {
    state.character = id; state.seed = null; ready();
    $("scenes").innerHTML = '<p class="muted">Loading scenes…</p>';
    const scenes = await get("/api/scenes?character=" + encodeURIComponent(id));
    radios($("scenes"), scenes.map((s) => ({ value: s.seed, s })),
      (b, it) => { b.innerHTML = ""; b.append(`With ${it.s.listener}`);
                   const sm = document.createElement("small"); sm.textContent = `${it.s.place} · scene ${it.s.seed}`;
                   b.append(sm); },
      (seed) => { state.seed = seed; ready(); refreshNote(); });
    Spring.arrive($("scenes"));
  }

  function showStrength() {
    const w = strengthWord();
    $("strength").setAttribute("aria-valuetext", w);
    $("strength-now").textContent = w;
    [...$("strength-words").children].forEach((s, i) => (s.dataset.on = String(i === state.strength)));
  }

  function setBusy(on) {
    state.busy = on; ready();
    if (on) {
      $("base-line").innerHTML = '<span class="skeleton"></span><span class="skeleton short"></span>';
      $("base-line").classList.remove("muted");
      $("base-meta").textContent = "Writing…";
    }
  }

  async function write(nextDraw) {
    state.draw = nextDraw ? state.draw + 1 : 0;
    setBusy(true);
    try {
      const r = await fetch("/api/line", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ character: state.character, seed: state.seed, feeling: state.feeling,
                               strength: strengthWord(), draw: state.draw }) });
      const body = await r.json();
      if (!r.ok) throw new Error(body.error || r.statusText);
      $("base-line").textContent = body.base.line || "(empty reply)";
      $("base-meta").textContent = `${body.request.speaker} to ${body.request.listener} · ${state.feeling} ` +
        `${body.request.set} · ${body.base.seconds} s`;
      $("note").textContent = body.note;
      $("tuned-line").textContent = body.tuned.status === "not_trained" ? "Not trained yet." : body.tuned.line;
    } catch (e) {
      $("base-line").textContent = "No line: " + e.message;
      $("base-line").classList.add("muted");
      $("base-meta").textContent = "";
    }
    Spring.arrive($("base-line"));
    setBusy(false);
  }

  async function start() {
    state.meta = await get("/api/meta");
    $("placeholder").hidden = !state.meta.bank.placeholder;
    $("model-meta").textContent = `Base: ${state.meta.base.model} at ${state.meta.base.revision.slice(0, 8)}. ` +
      `Sampling as the eval: temperature ${state.meta.generation.temperature}, top-p ${state.meta.generation.top_p}.`;
    const words = state.meta.strengths;
    $("strength").max = String(words.length - 1);
    words.forEach((w, i) => {
      const o = document.createElement("option"); o.value = String(i); o.label = w; $("ticks").appendChild(o);
      const s = document.createElement("span"); s.textContent = w;
      const p = (100 * i) / (words.length - 1);
      s.style.left = `calc(${p}% + ${(0.5 - p / 100) * THUMB - 8 * (1 - 2 * p / 100)}px)`;
      $("strength-words").appendChild(s);
    });
    showStrength();
    $("strength").addEventListener("input", (e) => { state.strength = Number(e.target.value); showStrength(); });
    $("strength").addEventListener("change", () => { Spring.settle($("strength-now")); refreshNote(); });

    const chars = await get("/api/characters");
    radios($("characters"), chars.map((c) => ({ value: c.id, c })),
      (b, it) => { b.textContent = it.c.name; const sm = document.createElement("small");
                   sm.textContent = it.c.role; b.append(sm); },
      pickCharacter);
    radios($("feelings"), state.meta.feelings.map((f) => ({ value: f })),
      (b, it) => (b.textContent = it.value),
      (f) => { state.feeling = f; ready(); refreshNote(); });
    $("write").addEventListener("click", () => write(false));
    $("again").addEventListener("click", () => write(true));
    state.draw = null;
    ready();
  }

  start().catch((e) => { document.querySelector("header").insertAdjacentHTML("beforeend",
    `<p class="badge">Could not load: ${e.message.replace(/</g, "&lt;")}</p>`); });
})();
