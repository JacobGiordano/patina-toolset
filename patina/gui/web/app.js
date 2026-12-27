// The page of `patina gui`. The recipe on disk is the truth: this page shows it, and what is changed here is written into it.
import { ModelViewer } from "/model.js";
import { Viewer } from "/viewer.js";

const key = new URLSearchParams(location.search).get("key") || "", $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const url = (p, more = "") => `/api/${p}?key=${encodeURIComponent(key)}${more}`;
const make = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k.startsWith("on") ? e.addEventListener(k.slice(2), v) : k in e && k !== "list" ? e[k] = v : e.setAttribute(k, v);
    e.append(...kids.filter(x => x != null)); return e;
};
let blind = "", st = null, viewer = null, viewers = {}, shown = null, other = null, held = null, built = "", spoken = 0, turned = null, back = null;

// ---------------------------------------------------------------- talking to Patina
async function send(what, body = {}) {
    const raw = body instanceof Blob;
    try {
        const r = await fetch(raw ? url(what, `&name=${encodeURIComponent(body.name || "")}`) : `/api/${what}`,
            { method: "POST", headers: { "X-Patina-Key": key, "Content-Type": raw ? "application/octet-stream" : "application/json" }, body: raw ? body : JSON.stringify(body) });
        const d = await r.json();
        if (d.error) say(d.error);
        return d.error ? false : d;
    } catch { gone(); return false; }
}
function say(text) { const t = $("#toast"); t.textContent = text; t.classList.add("on"); clearTimeout(say.t); say.t = setTimeout(() => t.classList.remove("on"), 1800 + 45 * text.length); }
function gone() { status("error", "Patina is not running any more. Start it again with: patina gui"); }

let asking = false, again = false;
async function load() {
    if (asking) { again = true; return; }
    asking = true;
    try {
        do { again = false; const r = await fetch(url("state")); if (r.ok) show(await r.json()); } while (again);
    } catch (e) { if (e instanceof TypeError) gone(); else throw e; } finally { asking = false; }
}
function listen() {
    const ev = new EventSource(url("events"));
    ev.onmessage = load;
    ev.onerror = () => { gone(); ev.close(); setTimeout(listen, 1500); };
}

// ---------------------------------------------------------------- the picture
const model = () => viewer === viewers.model;
function which() {                                       // a material is drawn by the browser, a model by Patina: each has a canvas of its own
    const to = st.file?.model ? viewers.model : viewers.material;
    if (to === viewer) return;
    viewer.free("now"); viewer.free("other"); viewer.draw(); to.wipe = viewer.wipe; viewer = to; shown = other = null;
    $("#view").hidden = model(); $("#model").hidden = !model(); document.body.classList.toggle("model", model());
    $("#map option[value=lit]").textContent = model() ? "finished model" : "finished material";
    for (const o of $$("#map option")) if (o.value !== "lit") o.hidden = model() !== (o.value === "clay");
    $("#how span").firstChild.textContent = model() ? "Drag to turn it, hold Shift to move along, scroll to zoom. " : "Drag to move, scroll to zoom. ";
    controls();
}
async function drawn(id, view, frames) {                 // a picture of a model from Patina
    const r = await fetch(url(`drawn/${id}`, `&frames=${frames}&view=${encodeURIComponent(JSON.stringify(view))}`)).catch(gone);
    return r?.ok ? { image: await createImageBitmap(await r.blob()), frames: +r.headers.get("X-Patina-Frames") } : null;
}
function next() {                                        // the newest picture that is not here yet; what came and went meanwhile is left out
    const f = st.frame, v = st.versus;
    if (f && f.id !== shown) return async () => {
        shown = f.id;
        if (f.kind === "model") { viewer.setModel("now", f); wipe(); now(st); return; }
        const r = await fetch(url(`frame/${f.id}`));
        if (r.ok) { viewer.setFrame("now", await r.arrayBuffer()); chooseMaps(f); wipe(); now(st); }
    };
    if (!f && shown) { shown = null; viewer.free("now"); viewer.draw(); }
    const want = !v ? null : v.kind === "original" ? `original ${st.file?.path} ${st.original}` : v.frame || null;
    if (want === other) return null;
    if (!want) { other = null; viewer.free("other"); viewer.draw(); wipe(); return null; }
    return async () => {
        other = want;
        if (model()) { viewer.setModel("other", v.info); wipe(); return; }
        const r = await fetch(url(v.kind === "original" ? "original" : `frame/${want}`));
        if (r.ok && v.kind === "original") viewer.setPicture("other", await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" }));
        else if (r.ok) viewer.setFrame("other", await r.arrayBuffer());
        wipe();
    };
}
function frames() { wipe(); if (!blind || model()) viewer.feed(next).then(tell).catch(gone); }
function chooseMaps(f) {
    const need = { glow: f.glow, opacity: f.opacity, metal: f.metal };
    for (const [k, on] of Object.entries(need)) { const o = $(`#map option[value=${k}]`); o.hidden = !on; if (!on && $("#map").value === k) { $("#map").value = "lit"; viewer.map = "lit"; viewer.draw(); } }
}
function wipe() {
    const v = st?.versus, w = $("#wipe"), plain = v?.kind === "original";
    w.hidden = !v || !viewer.sets.other || (plain && viewer.mode !== "flat");
    w.style.setProperty("--x", `${viewer.wipe * 100}%`);
    $("#left").textContent = plain ? "Original" : `Version ${v?.version ?? ""}`;
}

// ---------------------------------------------------------------- everything around it
function status(kind, text, more = "") { const p = $("#status"); p.className = kind; if (p.lastElementChild.textContent !== text) p.lastElementChild.textContent = text; p.title = more ? `${text}\n${more}` : text; }
const ago = t => { const s = Date.now() / 1e3 - t; return s < 50 ? "just now" : s < 3000 ? `${Math.round(s / 60)} min ago` : s < 80000 ? `${Math.round(s / 3600)} h ago` : new Date(t * 1e3).toLocaleDateString(); };
const who = v => v.about ? "The agent" : { you: "You", file: "In the file", start: "Start" }[v.who] || "";
const what = v => v.about || v.what.join(", ") || "changed";
const deed = v => !v.about && v.who === "start" ? "This is how it was opened" : `${what(v)[0].toUpperCase()}${what(v).slice(1)} (${{ You: "you", "The agent": "the agent" }[who(v)] || "in the file"}, ${ago(v.time)})`;
function now(s) {                                                    // one plain sentence about what is happening
    const v = s.versions.find(x => x.id === s.current), k = s.status.kind;
    if (!s.file) return status("", "No recipe is open");
    if (k === "idle" || !v) return status(k, s.status.text);
    if (s.problems.length) return status("error", `Version ${v.id} has a mistake, so there is no picture of it`);
    if (k === "error") return status(k, s.status.text);
    if (s.status.draft) return status("working", "You are trying this out. Let go to keep it");
    if (s.status.starting) return status("working", "Patina is starting. The first picture takes a moment longer");
    const here = blind && !model() || viewer.sets.now?.info.id === s.frame?.id;       // finished is what can be seen, not what has been made
    if (k === "working" || !here) return status("working", `Making the picture of version ${v.id} ... ${deed(v)}`, s.status.text);
    status(k, `Version ${v.id}${v.id === s.newest ? " is finished" : `, not the newest one (${s.newest})`}. ${deed(v)}`, s.status.text);
}

function show(s) {
    const first = !st, moved = st?.file?.path !== s.file?.path;
    st = s; which(); viewer.full = s.size;
    const dark = blind && !model();
    now(s);
    $("#name").textContent = s.file?.name || "No recipe";
    document.title = s.file ? `${s.file.name.split(/[\\/]/).pop()} - Patina` : "Patina";
    if (moved) { if (!first) say(`Now showing ${s.file?.name}`); built = ""; closeSpot(); turned = s.turn?.id ?? null; viewer.look("fit"); $("#export-folder").value = $("#export-key input").value = ""; $("#export-as").replaceChildren(); }
    $("#empty").hidden = !dark && (!!s.frame || s.problems.length > 0);
    $("#empty h1").textContent = dark ? "The picture cannot be shown" : "No picture yet";
    $("#empty p").textContent = dark ? blind : (s.file ? "It comes in a moment." : `As soon as a recipe (.pat, or .asset for a model) is saved in ${s.root}, it shows up here.`);
    const i = s.versions.findIndex(v => v.id === s.current);
    $("#undo").disabled = i <= 0; $("#redo").disabled = i < 0 || i >= s.versions.length - 1;
    $("#export").disabled = !s.frame;
    $("#with-original").setAttribute("aria-pressed", s.versus?.kind === "original"); $("#with-original").textContent = s.original ? "original" : "a picture ...";
    $("#with-original").title = s.original ? `The original: ${s.original}. Drag the line.` : "Choose the picture this material is made after, or drop it on the page";
    $("#with-before").setAttribute("aria-pressed", s.versus?.kind === "version"); $("#with-before").disabled = i <= 0 && s.versus?.kind !== "version";
    if (s.versus?.text && spoken !== s.serial) { spoken = s.serial; say(s.versus.text); }
    mistakes(s); undone(s); talk(s); versions(s); values(s); text(s); recipes(s); exported(s);
    if (first) turned = s.turn && Date.now() / 1e3 - (s.notes.find(n => n.id === s.turn.id)?.time || 0) < 20 ? null : s.turn?.id ?? null;
    if (s.turn && s.turn.id !== turned) { turned = s.turn.id; wanted(s.turn); }
    frames();
}

function mistakes(s) {
    const box = $("#mistake"), kept = s.frame?.version; box.hidden = !s.problems.length;
    box.replaceChildren(make("ul", {}, ...s.problems.slice(0, 6).map(p => make("li", {}, p.line ? `Line ${p.line}: ${p.text} ` : p.text + " ",
        p.line ? make("button", { className: "linky", textContent: "Show it", onclick: () => toLine(p.line) }) : null, p.hint ? make("small", { textContent: p.hint }) : null))),
        make("p", {}, kept ? make("span", { textContent: `The picture is still the one of version ${kept}, the last good one.` }) : "There is no good version to show yet.",
            s.good ? make("button", { textContent: `Go back to version ${s.good}`, onclick: () => send("go", { version: s.good }) }) : null));
}
function undone(s) {                                     // the agent wrote over what the person had set
    const box = $("#undone"); box.hidden = !s.undone.length;
    box.replaceChildren(...s.undone.slice(0, 4).map(u => make("p", {}, `The last change in the file put back what you had set: ${u.label} is ${u.was} again, you wanted ${u.now}. `,
        make("button", { textContent: `Set it to ${u.now} again`, onclick: () => send("back", { id: u.id, again: true }) }), " ", make("button", { className: "linky", textContent: "Leave it", onclick: () => send("back", { id: u.id, again: false }) }))));
}

// ---------------------------------------------------------------- you and the agent
function talk(s) {
    const box = $("#notes"), key = JSON.stringify(s.notes), a = s.agent, line = $("#say-text");
    if (talk.key !== key) {
        talk.key = key;
        box.replaceChildren(...s.notes.slice(-30).map(n => make("li", { className: n.who },
            n.at ? make("button", { className: "pin", textContent: n.id, title: "Show the spot", onclick: () => goTo(n) }) : null,
            make("b", { textContent: n.who === "you" ? "You" : "The agent" }), make("span", { textContent: n.text }),
            make("small", { textContent: n.who === "you" ? (n.seen ? "seen by the agent" : "not seen yet") : ago(n.time), title: new Date(n.time * 1e3).toLocaleString() }),
            make("button", { className: "linky", textContent: "\u00d7", title: "Remove this line", ariaLabel: "Remove this line", onclick: () => send("unnote", { id: n.id }) }))));
        box.scrollTop = box.scrollHeight; pins();
    }
    $("#talk").classList.toggle("waiting", a.waiting);
    line.placeholder = a.waiting ? "The agent is waiting for you: write to it, or change something" : "Write to the agent, or click a spot";
    $("#agent").textContent = a.waiting ? "" : a.looked ? `The agent last looked ${ago(a.looked)}${a.version && a.version !== s.newest ? `, at version ${a.version}` : ""}` : "No agent has looked yet";
    $("#agent").title = "An agent looks at this page with the command: patina look";
}
let spot = null;                                         // the place that was clicked
function pins() {                                        // the marks in the picture, wherever the view moves
    const box = $("#pins"), have = (st?.notes || []).filter(n => n.at).slice(-6), all = [...have.map(n => [n.id, n.at, n.who, n.text]), ...(spot ? [["", spot, "here", ""]] : [])];
    if (box.children.length !== all.length || pins.key !== JSON.stringify(all)) {
        pins.key = JSON.stringify(all);
        box.replaceChildren(...all.map(([id, , w, t]) => { const b = make("button", { className: `pin ${w}`, textContent: id, title: t, tabIndex: -1, onclick: () => { const n = st.notes.find(x => x.id === id); if (n) say(`${n.who === "you" ? "You" : "The agent"}: ${n.text}`); } }); return b; }));
    }
    const c = viewer.canvas || $("#view");
    all.forEach(([, at], i) => {
        const p = viewer.pixelOf(at), e = box.children[i];
        e.hidden = !p || p[0] < 0 || p[1] < 0 || p[0] > c.clientWidth || p[1] > c.clientHeight;
        if (p) { e.style.left = `${p[0]}px`; e.style.top = `${p[1]}px`; }
    });
}
function goTo(n) {
    if (n.view) viewer.turnTo(n.view); else if (n.at) viewer.turnTo({ shape: model() ? "model" : "flat", map: viewer.map, at: n.at, zoom: model() ? 6 : 1 });
    controls();
}
function wanted(t) {                                     // the agent turns the page, unless somebody is just using the picture
    if (!t.view) return void send("view", { turned: t.id });
    const busy = Date.now() - viewer.used < 6000 || !$("#spot").hidden || held, box = $("#offer"), note = st.notes.find(n => n.id === t.id);
    const go = () => { back = viewer.view(); closeSpot(); viewer.turnTo(t.view); controls(); offer("The agent turned the picture to show you this. ", "Back to my view", () => { viewer.turnTo(back); controls(); box.hidden = true; }); };
    const offer = (words, button, act) => { box.hidden = false; box.replaceChildren(make("p", {}, words, note ? make("b", { textContent: note.text + " " }) : null, make("button", { textContent: button, onclick: act }), " ",
        make("button", { className: "linky", textContent: "Close", onclick: () => { box.hidden = true; } }))); };
    if (busy) offer("The agent wants to show you something. ", "Show me", go); else go();
    send("view", { turned: t.id, offered: busy, ...(busy ? {} : { view: viewer.view() }) });
}
let told = "";
function tell() {                                        // the agent's picture is made for the view that is open here
    clearTimeout(tell.t);
    tell.t = setTimeout(() => {
        if (!viewer.sets.now || !viewer.canvas.clientWidth) return;
        const v = viewer.view(), key = JSON.stringify([v, st?.file?.path]);
        if (key !== told) { told = key; send("view", { view: v }); }
    }, 250);
}

const near = () => model() ? 0 : Math.min(7 / viewer.scale, 0.1);        // nobody clicks on a single pixel: a small area around it counts, in fractions of the tile
async function openSpot(x, y) {
    const c = viewer.canvas, hit = model() ? await send("under", { view: viewer.view(), at: [x / c.clientWidth, y / c.clientHeight] }) : null;
    const at = hit ? hit.at : model() ? null : viewer.placeAt(x, y), box = $("#spot"), stage = $("#stage"), is = $("#spot-is");
    if (!at) return closeSpot();
    spot = at; pins(); used();
    is.replaceChildren(make("p", { className: "dim", textContent: "Looking what lies here ..." }));
    box.hidden = false;
    const w = box.offsetWidth, h = 190;
    box.style.left = `${Math.max(8, x + 22 + w > stage.clientWidth ? x - w - 22 : x + 22)}px`; box.style.top = `${Math.max(8, Math.min(y - 40, stage.clientHeight - h))}px`;
    $("#spot-text").focus({ preventScroll: true });
    const d = hit || await send("spot", { at, near: near() });
    if (spot !== at) return;
    if (!d) return is.replaceChildren();
    const row = l => make("li", {}, make("span", {}, l.name, make("small", { textContent: l.share > 97 ? "" : ` ${l.share} %` })), l.group ? make("button", { className: "linky", textContent: "Change it", title: "Show its colours and sliders", onclick: () => toGroup(l.group) }) : null);
    is.replaceChildren(d.open ? make("p", { textContent: "A hole: nothing is here." }) : make("p", { className: "dim", textContent: d.layers.length > 1 ? "What you see here, most first:" : "What you see here:" }), ...(d.open ? [] : [make("ul", {}, ...d.layers.slice(0, 4).map(row)), ...(d.look ? [make("p", { className: "dim", textContent: `Its texture: ${d.look}` })] : [])]));
}
function closeSpot() { spot = null; $("#spot").hidden = true; $("#spot-text").value = ""; pins(); }
function toGroup(id) {
    tab("values"); $("#find").value = ""; find();
    const d = $(`#values [data-group="${CSS.escape(id)}"]`) || $('#values [data-group="material"]');
    if (!d) return say("It has no plain values that could be changed here. It is in the recipe text.");
    d.open = true; d.scrollIntoView({ block: "start", behavior: "smooth" }); d.classList.remove("found"); void d.offsetWidth; d.classList.add("found");
}
function used() { $("#how").hidden = true; try { localStorage.setItem("patina-used", "1"); } catch { /* a private window */ } }

let strip = "";
function versions(s) {
    const now = JSON.stringify([s.file?.path, s.current, s.versions.map(x => [x.id, x.picture, x.broken, x.time, x.about])]);
    if (now === strip) return;
    const ol = $("#versions"), end = ol.scrollLeft + ol.clientWidth > ol.scrollWidth - 120;
    strip = now;
    ol.replaceChildren(...s.versions.map(x => {
        const b = make("button", { className: "shot", title: `Version ${x.id}, ${ago(x.time)}\n${who(x)}: ${what(x)}${x.about ? `\n${x.what.join(", ")}` : ""}\nClick to go back to it. Nothing is lost.`, onclick: () => send("go", { version: x.id }) }),
            pic = make("i", {}), w = make("span", {}, make("b", { className: x.about ? "agent" : x.who, textContent: `${x.id} ${who(x)}` }), what(x) === "as it was opened" ? "as opened" : what(x));
        b.setAttribute("aria-current", x.id === s.current);
        if (x.broken) { pic.classList.add("broken"); pic.textContent = "mistake"; }
        if (x.picture) pic.style.backgroundImage = `url("${url(`picture/${x.id}`, `&t=${x.time}`)}")`;
        b.append(pic, w); return make("li", {}, b);
    }), ...(s.versions.length === 1 ? [make("li", { className: "none", textContent: "Every change is kept here, yours and the agent's. Click one to go back to it." })] : []));
    if (s.versions.length > 1 && (end || s.current === s.newest)) ol.scrollLeft = ol.scrollWidth;
}

// ---------------------------------------------------------------- the values
let flying = false, wish = null;
async function draft(id, value) {                       // while a slider moves: only the newest wish counts
    wish = [id, value];
    if (flying) return;
    flying = true;
    while (wish) { const [i, v] = wish; wish = null; await send("change", { changes: { [i]: v }, draft: true }); }
    flying = false;
}
async function commit(id, value) {
    wish = null; held = null;
    while (flying) await new Promise(r => setTimeout(r, 15));
    if (!await send("change", { changes: { [id]: value } })) { built = ""; load(); }
}

const step = s => s.kind === "whole" ? 1 : Math.pow(10, Math.floor(Math.log10(Math.max(s.hi - s.lo, 1e-9))) - 2);
const fill = r => r.style.setProperty("--at", `${100 * (r.value - r.min) / (r.max - r.min || 1)}%`);
const tip = s => [s.doc, `In the recipe: ${s.id.split("/").filter(x => !/^\d+$/.test(x)).pop()}, line ${s.line}${s.written ? "" : " (not written yet, this is the standard value)"}`].filter(Boolean).join("\n\n");

function colour(s, label = false) {
    const c = make("input", { type: "color", value: s.value, title: `${s.label}\n${tip(s)}`, oninput: e => { held = s.id; draft(s.id, e.target.value); }, onchange: e => commit(s.id, e.target.value) });
    c.dataset.id = s.id; if (!label) c.setAttribute("aria-label", s.label);
    return c;
}
function row(s) {
    const id = `f-${s.id}`, lab = make("label", { textContent: s.label, htmlFor: id, title: tip(s) });
    const el = make("div", { className: "field" + (s.written ? "" : " standard") });
    if (s.doc && s.id.startsWith("own/")) lab.append(make("small", { textContent: s.doc }));
    el.dataset.find = `${s.label} ${s.doc || ""} ${s.id}`.toLowerCase();
    if (s.kind === "colour") { const c = colour(s, true); c.id = id; el.classList.add("wide"); el.append(lab, c); }
    else if (s.kind === "switch") { const c = make("input", { type: "checkbox", className: "switch", id, checked: s.value, onchange: e => commit(s.id, e.target.checked) }); c.dataset.id = s.id; el.classList.add("wide"); el.append(lab, c); }
    else if (s.kind === "choice") {
        const c = make("select", { id, onchange: e => commit(s.id, e.target.value) }, ...s.choices.map(x => make("option", { value: x, textContent: x.replaceAll("_", " ") })));
        c.value = s.value; c.dataset.id = s.id; el.classList.add("wide"); el.append(lab, c);
    } else {
        const num = make("input", { type: "number", id, step: "any", value: s.value, onchange: e => { if (e.target.value !== "" && isFinite(e.target.value)) commit(s.id, +e.target.value); } });
        const r = make("input", { type: "range", min: s.lo, max: s.hi, step: step(s), value: s.value,
            oninput: e => { held = s.id; num.value = +(+e.target.value).toPrecision(4); fill(r); draft(s.id, +e.target.value); }, onchange: e => commit(s.id, +e.target.value) });
        r.setAttribute("aria-label", s.label); num.dataset.id = r.dataset.id = s.id; fill(r); el.append(lab, num, r);
    }
    return el;
}
const open = new Map();                                  // which groups the user opened or closed
function group(g, n) {
    const colours = g.settings.filter(s => s.kind === "colour"), main = g.settings.filter(s => s.kind !== "colour" && s.written && !s.fine), rest = g.settings.filter(s => s.kind !== "colour" && !(s.written && !s.fine));
    if (g.kind === "layer") { const k = rest.findIndex(s => s.id.endsWith("/opacity") && s.id.split("/").length === 3); if (k >= 0) main.unshift(...rest.splice(k, 1)); }
    const name = `${st.file.path} ${g.id}`, d = make("details", { className: "group", open: open.get(name) ?? (g.kind === "own" || n < 1) });
    d.dataset.group = g.id; if (g.on === false) d.classList.add("off");
    d.addEventListener("toggle", () => { if (!d.dataset.search) open.set(name, d.open); });
    const head = make("summary", { title: g.about && (g.kind === "step" || g.kind === "thing") ? `In the recipe: ${g.about}, line ${g.line}` : "" }, make("span", { textContent: g.title }, g.kind === "layer" ? make("small", { className: "covers" }) : null, g.note ? make("small", { textContent: g.note, title: g.note }) : null),
        colours.length ? make("div", { className: "chips", onclick: e => e.stopPropagation() }, ...colours.slice(0, 6).map(s => colour(s))) : null);
    if (g.on != null) {
        const c = make("input", { type: "checkbox", className: "switch", checked: g.on, title: g.on ? "Shown. Click to switch this layer off." : "Switched off. Click to show this layer again.",
            onclick: e => e.stopPropagation(), onchange: e => send("layer", { id: g.id, on: e.target.checked }).then(ok => { if (!ok) { built = ""; load(); } }) });
        c.setAttribute("aria-label", `Show the layer ${g.title}`); c.dataset.layer = g.id; head.append(c);
    }
    const more = [...colours.slice(6), ...rest];
    d.append(head, make("div", { className: "body" }, ...main.map(row), more.length ? make("details", { className: "more" }, make("summary", { textContent: `${more.length} more` }), ...more.map(row)) : null,
        g.kind === "own" ? null : make("button", { className: "linky", textContent: `Line ${g.line} of the recipe`, onclick: () => toLine(g.line) })));
    return d;
}
function values(s) {
    const shape = JSON.stringify([s.file?.path, !s.groups.length && s.problems.length > 0, s.groups.map(g => [g.id, g.title, g.line, g.settings.map(x => [x.id, x.written, x.kind, x.lo, x.hi, x.line])])]), box = $("#values");
    if (shape !== built && !held) {
        built = shape;
        const at = box.scrollTop, parts = [], names = { own: "", material: "", layer: "Layers, upper ones last, and how much shows", step: "How it is made", thing: "What it is made of" };
        let kind = "";
        s.groups.forEach((g, i) => { if (g.kind !== kind) { kind = g.kind; if (names[kind]) parts.push(make("h2", { textContent: names[kind] })); } parts.push(group(g, i)); });
        if (!parts.length) parts.push(make("p", { className: "none", textContent: !s.file ? "The values of the recipe show up here." : s.problems.length ? "The recipe has a mistake, so its values cannot be read. They come back as soon as it is right again." : "There are no plain values in this recipe that could be changed here." }));
        box.replaceChildren(...parts, make("div", { id: "hints" })); box.scrollTop = at; find();
    } else {
        for (const g of s.groups) {
            const c = box.querySelector(`[data-layer="${CSS.escape(g.id)}"]`);
            if (c) { c.checked = g.on; c.closest("details").classList.toggle("off", !g.on); }
            for (const x of g.settings) if (x.id !== held) for (const e of box.querySelectorAll(`[data-id="${CSS.escape(x.id)}"]`)) {
                if (e.type === "checkbox") e.checked = x.value; else if (e !== document.activeElement || e.type !== "number") e.value = x.value;
                if (e.type === "range") fill(e);
            }
        }
    }
    for (const l of s.frame?.layers || []) { const e = box.querySelector(`[data-group="${CSS.escape(`layer/${l.name}`)}"] .covers`); if (e) { e.textContent = `${l.top < 1 && l.top > 0 ? "under 1" : Math.round(l.top)} %`; e.title = `It is what you see on ${l.top} % of the surface, and covers ${l.covers} % in all.`; } }
    const h = $("#hints");
    if (h) h.replaceChildren(...(s.hints.length ? [make("h2", { textContent: `Patina noticed ${s.hints.length === 1 ? "something" : `${s.hints.length} things`}` }), make("ul", { className: "hints" }, ...s.hints.map(p =>
        make("li", {}, p.text + " ", p.line ? make("button", { className: "linky", textContent: `Line ${p.line}`, onclick: () => toLine(p.line) }) : null, p.hint ? make("small", { textContent: p.hint }) : null)))] : []));
}
function find() {
    const q = $("#find").value.trim().toLowerCase();
    for (const d of $$("#values details.group")) {
        const title = d.querySelector("summary span").firstChild.textContent.toLowerCase(), all = !q || title.includes(q);
        let hit = all;
        for (const f of d.querySelectorAll(".field")) { const on = all || f.dataset.find.includes(q); f.hidden = !on; hit ||= on; }
        d.hidden = !hit;
        if (q) { d.dataset.search = 1; d.open = hit; const m = d.querySelector(".more"); if (m) m.open = [...m.querySelectorAll(".field")].some(f => !f.hidden) && !title.includes(q); }
        else if (d.dataset.search) { const g = st.groups.findIndex(x => x.id === d.dataset.group); d.open = open.get(`${st.file.path} ${d.dataset.group}`) ?? (g < 1); setTimeout(() => delete d.dataset.search, 50); }
    }
    for (const h of $$("#values > h2")) h.hidden = !!q;
}

// ---------------------------------------------------------------- the text
function diff(a, b) {                                    // which lines are new, and what stood there before
    const n = a.length, m = b.length;
    if (n * m > 4e6) return { fresh: new Set(), was: new Map() };
    const t = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) t[i][j] = a[i] === b[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
    const fresh = new Set(), was = new Map();
    for (let i = 0, j = 0; i < n || j < m;) {
        if (i < n && j < m && a[i] === b[j]) { i++; j++; }
        else if (j < m && (i >= n || t[i][j + 1] > t[i + 1][j])) fresh.add(j++);
        else { if (!was.has(j)) was.set(j, []); was.get(j).push(a[i++]); }
    }
    return { fresh, was };
}
function coloured(line) {
    const out = [];
    for (const m of line.matchAll(/("[^"]*"|'[^']*')|(#.*$)|((?<![\w.])\d+(?:\.\d+)?)|([^"'#\d]+|.)/g)) out.push(m[1] ? make("span", { className: "s", textContent: m[1] }) : m[2] ? make("span", { className: "c", textContent: m[2] }) : m[3] ? make("span", { className: "n", textContent: m[3] }) : m[0]);
    return out;
}
function marked(line, beside) {                         // the part of a rewritten line that is different
    let a = 0, z = 0; const n = Math.min(line.length, beside.length);
    while (a < n && line[a] === beside[a]) a++;
    while (z < n - a && line.at(-1 - z) === beside.at(-1 - z)) z++;
    while (a > 0 && /[\w.#]/.test(line[a - 1])) a--;                     // whole words and numbers
    while (z > 0 && /[\w.#]/.test(line.at(-z))) z--;
    return [...coloured(line.slice(0, a)), make("mark", { textContent: line.slice(a, line.length - z) }), ...coloured(line.slice(line.length - z))];
}
let written = "";
function text(s) {
    const now = JSON.stringify([s.text, s.before, s.problems.map(p => p.line)]), box = $("#text");
    if (now === written) return;
    written = now;
    const b = s.text.split(/\r?\n/), { fresh, was } = s.before == null ? { fresh: new Set(), was: new Map() } : diff(s.before.split(/\r?\n/), b), bad = new Set(s.problems.map(p => p.line));
    if (b.at(-1) === "") b.pop();
    const out = [make("p", { className: "key", textContent: fresh.size || was.size ? "Green: new in this version. Red: what stood there before." : "The recipe as it is in the file." })];
    b.forEach((ln, i) => {
        const old = was.get(i) || [], pair = old.length === 1 && fresh.has(i) && !fresh.has(i + 1);
        for (const o of old) out.push(make("div", { className: "ln was" }, ...(pair ? marked(o, ln) : [o || " "])));
        const e = make("div", { className: `ln${fresh.has(i) ? " new" : ""}${bad.has(i + 1) ? " bad" : ""}` }, ...(pair ? marked(ln, old[0]) : coloured(ln || " "))); e.dataset.n = i + 1; out.push(e);
    });
    box.replaceChildren(...out);
}
function tab(name) {
    for (const t of ["values", "text"]) { $(`#tab-${t}`).setAttribute("aria-selected", t === name); $(`#${t}`).hidden = t !== name; }
    $("#find").style.visibility = name === "values" ? "" : "hidden";
}
function toLine(n) {
    tab("text");
    for (const e of $$("#text .here")) e.classList.remove("here");
    const e = $(`#text [data-n="${n}"]`); if (e) { e.classList.add("here"); e.scrollIntoView({ block: "center" }); }
}

// ---------------------------------------------------------------- recipes and export
let listed = "";
function recipes(s) {
    $("#follow").checked = s.follow;
    const now = JSON.stringify([s.recipes, s.file?.name, $("#find-recipe").value]);
    if (now === listed) return;
    listed = now;
    const q = $("#find-recipe").value.trim().toLowerCase(), hits = s.recipes.filter(r => r.toLowerCase().includes(q));
    $("#recipes ul").replaceChildren(...(hits.length ? hits.map(r => { const b = make("button", { textContent: r, title: r, onclick: () => { send("open", { name: r }); menu(false); } }); b.setAttribute("aria-current", r === s.file?.name); return make("li", {}, b); })
        : [make("li", { className: "none", textContent: "There is no such recipe in this folder." })]));
}
function menu(on) { const m = $("#recipes"); if (on === m.matches(":popover-open")) return; on ? m.showPopover() : m.hidePopover(); $("#recipe").setAttribute("aria-expanded", on); if (on) $("#find-recipe").focus(); }
function kind() {                                         // what this kind of export needs to know
    const as = $("#export-as").value;
    $("#export-normal").hidden = model() || as !== "png";
    $("#export-key").hidden = !st?.remix.includes(as);
    $("#export-key span").textContent = model() ? "Mesh of the game that it replaces (mesh_...)" : "Material of the game that it replaces (mat_...)";
}
function exported(s) {
    if (!$("#export-as").options.length) { $("#export-as").append(...Object.entries(s.profiles).map(([k, v]) => make("option", { value: k, textContent: v }))); kind(); }
    $("#export-size").parentElement.firstElementChild.textContent = model() ? "Size of its textures" : "Size";
    if (s.file && !$("#export-folder").value) $("#export-folder").value = s.file.path.replace(/\.pat$/, "-maps").replace(/\.asset$/, "-model");
    const e = s.exported, p = $("#export-news");
    p.className = e?.state || "";
    p.replaceChildren(...(!e ? [model() ? "The textures are made new at this size, not scaled up." : "The maps are made new at this size, not scaled up."] : e.state === "done" ? [`Done: ${e.text}, in `, make("b", { textContent: e.folder }), ...(e.notes || []).map(n => make("small", { textContent: n }))] : [e.text]));
    $("#export-go").disabled = e?.state === "working" || e?.state === "waiting";
}

// ---------------------------------------------------------------- hands
function hands() {
    const drag = (el, move, end) => el.addEventListener("pointerdown", e => {
        if (e.button > 1) return;
        el.setPointerCapture(e.pointerId); el.classList.add("held"); move(e, true);
        const m = x => move(x, false), up = () => { el.classList.remove("held"); el.removeEventListener("pointermove", m); end?.(); };
        el.addEventListener("pointermove", m); el.addEventListener("pointerup", up, { once: true }); el.addEventListener("pointercancel", up, { once: true });
    });
    let x = 0, y = 0, from = null, far = false;
    for (const c of [$("#view"), $("#model")]) { drag(c, (e, first) => {
        if (first) { from = [e.offsetX, e.offsetY]; far = false; }
        else { far ||= Math.hypot(e.offsetX - from[0], e.offsetY - from[1]) > 4; if (far) viewer.move(e.clientX - x, e.clientY - y, e.shiftKey); }
        if (first || far) { x = e.clientX; y = e.clientY; }
    }, () => { if (far) used(); else if (!$("#spot").hidden) closeSpot(); else openSpot(...from); });
    c.addEventListener("wheel", e => { e.preventDefault(); used(); viewer.zoomBy(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.0015)), e.offsetX, e.offsetY); }, { passive: false });
    c.addEventListener("dblclick", () => { closeSpot(); viewer.look("fit"); });
    c.addEventListener("keydown", e => { const d = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] }[e.key]; if (d) { e.preventDefault(); viewer.move(...d); } else if (e.key === "+" || e.key === "-") viewer.zoomBy(e.key === "+" ? 1.25 : 0.8); }); }
    drag($("#wipe i"), e => { const r = $("#stage").getBoundingClientRect(); viewer.wipe = Math.max(0.02, Math.min(0.98, (e.clientX - r.left) / r.width)); wipe(); viewer.touch(); });
    const pad = $("#pad"), light = (lx, ly) => {
        const l = Math.hypot(lx, ly), k = l > 0.93 ? 0.93 / l : 1; viewer.light = [lx * k, ly * k]; dot();
    }, dot = () => {
        const [lx, ly] = viewer.light, l = Math.hypot(lx, ly); pad.classList.toggle("behind", !!viewer.behind);
        pad.firstElementChild.style.left = `${50 + 50 * viewer.light[0]}%`; pad.firstElementChild.style.top = `${50 + 50 * viewer.light[1]}%`;
        pad.setAttribute("aria-valuetext", viewer.behind ? "from behind" : l < 0.15 ? "straight from the front" : `${ly < -0.25 ? "upper " : ly > 0.25 ? "lower " : ""}${lx < -0.25 ? "left" : lx > 0.25 ? "right" : "middle"}`);
    };
    controls.light = dot; dot();
    drag(pad, e => { const r = pad.getBoundingClientRect(); light(2 * (e.clientX - r.left) / r.width - 1, 2 * (e.clientY - r.top) / r.height - 1); viewer.touch(); });
    pad.addEventListener("keydown", e => { const d = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key]; if (d) { e.preventDefault(); light(viewer.light[0] + d[0], viewer.light[1] + d[1]); viewer.touch(); } });
    $("#bright").addEventListener("input", e => { viewer.bright = +e.target.value; fill(e.target); viewer.touch(); }); fill($("#bright"));
    for (const b of $$("[data-mode]")) b.addEventListener("click", () => {
        viewer.mode = b.dataset.mode; closeSpot(); controls(); viewer.draw();
        if (viewer.mode !== "flat" && st?.versus?.kind === "original") say("The original is compared in the flat view.");
    });
    $("#map").addEventListener("change", e => { viewer.map = e.target.value; viewer.draw(); });
    $("#in").onclick = () => viewer.zoomBy(1.4); $("#out").onclick = () => viewer.zoomBy(1 / 1.4);
    for (const b of $$("[data-look]")) b.addEventListener("click", () => viewer.look(b.dataset.look));
    for (const b of $$("[data-side]")) b.addEventListener("click", () => { closeSpot(); viewers.model.side(b.dataset.side.split(",").map(Number)); });
    viewers.model.onDraw = () => {
        if (!model()) return;
        $("#percent").textContent = `${Math.round(viewer.zoom * 100)}%`; $("#tile").hidden = true; $("[data-look=fit]").setAttribute("aria-pressed", viewer.whole);
        dot(); pins(); tell();
    };
    viewers.material.onDraw = () => {
        if (model()) return;
        const c = $("#view");
        const n = st?.size || 1024, m = viewer.mode, k = viewer.scale, r = $("#tile"), one = m === "flat" && viewer.map === "lit" && k <= viewer.fit() * 1.02 && !st?.versus, p = one && [c.clientWidth / 2 - viewer.at[0] * k, c.clientHeight / 2 - viewer.at[1] * k];
        $("#percent").textContent = m === "flat" ? `${Math.round(100 * k * viewer.dpr / n)}%` : `${Math.round(viewer[m].zoom * 100)}%`;
        r.hidden = !one; if (one) Object.assign(r.style, { left: `${p[0]}px`, top: `${p[1]}px`, width: `${k}px`, height: `${k}px` });
        $("[data-look=fit]").setAttribute("aria-pressed", viewer.whole);
        pins(); tell();
    };
    $("#spot").onsubmit = async e => { e.preventDefault(); const t = $("#spot-text").value; if (t.trim() && await send("note", { text: t, at: spot, near: near(), view: viewer.view() })) closeSpot(); };
    $("#spot-text").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#spot").requestSubmit(); } });
    $("#spot .close").onclick = closeSpot;
    $("#say").onsubmit = async e => { e.preventDefault(); const i = $("#say-text"), t = i.value; if (t.trim() && await send("note", { text: t, view: viewer.view() })) i.value = ""; };
    try { $("#how").hidden = !!localStorage.getItem("patina-used"); } catch { /* a private window */ }
    setInterval(() => { if (st) { now(st); talk(st); } }, 20000);                                  // "just now" grows older

    $("#with-original").onclick = () => st?.versus?.kind === "original" ? send("compare") : st?.original ? send("compare", { with: "original" }) : $("#file").click();
    $("#with-before").onclick = () => send("compare", st?.versus?.kind === "version" ? {} : { with: "version" });
    const picture = f => f && send("original", f);
    $("#file").onchange = e => { picture(e.target.files[0]); e.target.value = ""; };
    addEventListener("dragover", e => e.preventDefault());
    addEventListener("drop", e => { e.preventDefault(); picture(e.dataTransfer.files[0]); });
    $("#undo").onclick = () => send("go", { step: -1 }); $("#redo").onclick = () => send("go", { step: 1 });
    addEventListener("keydown", e => {
        if ((e.ctrlKey || e.metaKey) && !/^(text|textarea|search|number)$/.test(e.target.type || "") && /^[zy]$/i.test(e.key)) { e.preventDefault(); $(e.key.toLowerCase() === "y" || e.shiftKey ? "#redo" : "#undo").click(); }
        else if (e.key === "Escape") { menu(false); closeSpot(); }
    });
    $("#find").addEventListener("input", find);
    $("#tab-values").onclick = () => tab("values"); $("#tab-text").onclick = () => tab("text");
    $("#recipe").onclick = e => { e.stopPropagation(); menu(!$("#recipes").matches(":popover-open")); };
    addEventListener("click", e => { if (!e.target.closest("#recipes")) menu(false); });
    $("#follow").onchange = e => send("follow", { on: e.target.checked });
    $("#find-recipe").addEventListener("input", () => recipes(st));
    $("#export").onclick = () => $("#export-box").showModal();
    $("#export-as").onchange = kind;
    $("#export-go").onclick = e => {
        e.preventDefault();
        send("export", { size: +$("#export-size input:checked").value, profile: $("#export-as").value, normal: $("#export-normal select").value, folder: $("#export-folder").value.trim() || null, key: $("#export-key").hidden ? null : $("#export-key input").value.trim() || null })
            .then(ok => { if (!ok) $("#export-news").replaceChildren(make("span", { className: "bad", textContent: $("#toast").textContent })); });      // the window covers the message below it
    };
}

// ---------------------------------------------------------------- new versions
function inline(text) {                                  // **bold**, `code` and [links](address); everything else stays plain text
    return text.split(/(\*\*[^*]+\*\*|`[^`]+`|!?\[[^\]]*\]\([^)\s]+\))/).map(t => {
        const link = /^(!?)\[([^\]]*)\]\(([^)\s]+)\)$/.exec(t);
        if (link) return link[1] ? "" : link[3].startsWith("https:") ? make("a", { href: link[3], target: "_blank", rel: "noopener noreferrer", textContent: link[2] }) : link[2];
        return /^\*\*.+\*\*$/.test(t) ? make("b", {}, ...inline(t.slice(2, -2))) : /^`.+`$/.test(t) ? make("code", { textContent: t.slice(1, -1) }) : t;
    });
}
function notes(text) {                                   // the text of a release; pictures and the closing words, which this window has itself, are left out
    const out = []; let list = null;
    for (const line of text.split(/\r?\n/)) {
        const t = line.trim(), item = /^[-*] +(.*)$/.exec(t), head = /^#+ +(.*)$/.exec(t) || /^\*\*([^*]+)\*\*$/.exec(t);
        if (head && /^please support/i.test(head[1])) break;
        if (/^\*\*(New here|Updating)\?/.test(t) || /^!\[[^\]]*\]\([^)]*\)$/.test(t)) continue;
        if (item) { if (!list) out.push(list = make("ul")); list.append(make("li", {}, ...inline(item[1]))); continue; }
        list = null;
        if (head) out.push(make("h4", {}, ...inline(head[1]))); else if (t) out.push(make("p", {}, ...inline(t)));
    }
    return out;
}
async function news(asked) {
    let d; if (asked) { $("#news-line").textContent = "Asking GitHub ..."; for (const b of ["off", "skip", "later"]) $(`#news-${b}`).hidden = true; $("#news-list").replaceChildren(); $("#news-box").showModal(); }
    try { const r = await fetch(url("updates", asked ? "&asked" : "")); if (!r.ok) return; d = await r.json(); } catch { $("#news-line").textContent = "Patina does not answer."; return; }
    if (!asked && (!d.show || $("dialog[open]"))) return;
    const newest = d.newer[0], pop = !asked && !!newest;
    $("#news-title").textContent = pop ? `Patina ${newest} is here` : "What's new in Patina";
    $("#news-line").replaceChildren(...inline(newest ? `You have ${d.here}${pop ? "" : `, the newest is ${newest}`}. To update, run \`git pull\` and then \`uv sync --extra mcp\` in the folder of Patina, and start this page again.`
        : d.failed ? `You have ${d.here}. GitHub could not be reached, so there may be a newer version: see [the list of versions](${d.page}).` : `You have ${d.here}, the newest version.`));
    const list = pop ? d.releases.filter(r => d.newer.includes(r.version)) : d.releases;
    $("#news-list").replaceChildren(...list.flatMap(r => [make("h3", {}, `Patina ${r.version}`, make("small", { textContent: r.date + (r.version === d.here ? ", the one you have" : "") })), ...notes(r.notes)]));
    $("#news-daily").checked = d.daily; $("#news-daily").parentElement.hidden = pop;
    for (const b of ["off", "skip", "later"]) $(`#news-${b}`).hidden = !pop;
    $("#news-close").hidden = pop; $("#news-box").dataset.version = pop ? newest : "";
    $("#whats-new").classList.toggle("new", !!newest);
    if (pop) $("#news-box").showModal();
    $("#news-list").scrollTop = 0;
}
function newsButtons() {
    const box = $("#news-box"), done = choice => { send("updates", { choice, version: box.dataset.version }); box.dataset.version = ""; box.close(); };
    for (const b of ["off", "skip", "later"]) $(`#news-${b}`).onclick = e => { e.preventDefault(); done(b); if (b === "off") say("Patina will not look for new versions any more. You can switch it on again under What's new."); };
    box.addEventListener("close", () => { if (box.dataset.version) done("later"); });                    // Esc means later
    $("#news-daily").onchange = e => send("updates", { choice: e.target.checked ? "on" : "off" });
    $("#whats-new").onclick = () => news(true);
}

function controls() {                                    // the buttons show the view, also when the agent has turned it
    for (const o of $$("[data-mode]")) o.setAttribute("aria-pressed", o.dataset.mode === viewer.mode);
    for (const o of $$(".flat-only")) o.hidden = viewer.mode !== "flat";
    $("[data-look=fit]").textContent = model() ? "Whole model" : viewer.mode === "flat" ? "Whole tile" : "Reset the view";
    $("[data-look=fit]").title = model() ? "All of it. Once more: from where it started" : "One tile, inside the thin line; around it, how it goes on";
    $("#map").value = viewer.map; controls.light(); $("#bright").value = viewer.bright; fill($("#bright")); wipe();
}

async function begin() {
    try { viewer = new Viewer($("#view"), await (await fetch("/view.glsl")).text()); }
    catch (e) {                                                              // the values and versions still work
        console.warn(e.message); blind = `${e.message} Switch on hardware acceleration, or open the address in another browser. Everything else on this page works.`;
        const nothing = () => {}; viewer = { sets: {}, ball: { zoom: 1 }, light: [0, 0], at: [0.5, 0.5], used: 0, wipe: 0.5, mode: "flat", map: "lit", scale: 1, dpr: 1, view: nothing, turnTo: nothing, placeAt: nothing, pixelOf: nothing, setLight: nothing, setFrame: nothing, setPicture: nothing, free: nothing, move: nothing, zoomBy: nothing, look: nothing, touch: nothing, draw: nothing };
    }
    viewers = { material: viewer, model: new ModelViewer($("#model"), drawn) };
    viewer.onLost = () => { status("error", "The graphics card was reset. The page starts again."); setTimeout(() => location.reload(), 1200); };
    hands(); newsButtons();
    fetch(url("light")).then(r => r.arrayBuffer()).then(b => viewers.material.setLight(b)).catch(gone);
    await load(); listen(); news(false);
    window.patina = { get viewer() { return viewer; }, get state() { return st; } };              // for the tests, and for curious people
}
begin();
