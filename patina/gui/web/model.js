// A model in the page. Patina draws it (patina/gui/models.py) and this shows the pictures: a coarse one at once while something moves, and better and
// better ones of the same view as soon as it rests. It has the same handles as the Viewer of materials, so the rest of the page need not know which it has.
// World: metres, z up. turn: degrees round the model (0 from the front) and above it.

const TAN = Math.tan(Math.PI / 12), RAD = Math.PI / 180;
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export class ModelViewer {
    constructor(canvas, ask) {                          // ask(id, view, frames): a picture of that view with at least so many frames, as {image, frames}, or null
        this.canvas = canvas; this.ask = ask; this.pen = canvas.getContext("2d");
        this.sets = { now: null, other: null }; this.mode = "model"; this.map = "lit"; this.wipe = 0.5; this.bright = 0;
        this.turn = [25, 8]; this.at = null; this.zoom = 1; this.box = null; this.sun = [-52, 42];
        this.moving = 0; this.used = 0; this.coarse = 1; this.quick = 1; this.step = 4; this.onDraw = null; this.seen = null;
        new ResizeObserver(() => this.draw()).observe(canvas);
        document.addEventListener("visibilitychange", () => this.draw());
    }

    // ------------------------------------------------------------ what is shown

    setModel(slot, info) {
        this.sets[slot] = { info, image: slot === "now" ? this.sets.now?.image : null, frames: 0, of: "" };     // the old picture stays until the new one is here
        if (slot === "now") {
            const fits = this.box && [0, 1, 2].every(i => info.lo[i] >= this.box[0][i] - 0.02 && info.hi[i] <= this.box[1][i] + 0.02 && info.hi[i] - info.lo[i] > 0.5 * (this.box[1][i] - this.box[0][i]));
            if (!this.box) { this.turn = [...info.start.turn]; this.sun = [...info.start.sun]; }
            if (!fits) this.box = [info.lo, info.hi];                                                             // a little smaller than before is seen as smaller
        }
        this.draw();
    }
    free(slot) { this.sets[slot] = null; if (slot === "now") this.seen = null; }
    setLight() {}
    setPicture(slot) { this.free(slot); }
    async feed(next) {
        if (this.feeding) return;
        this.feeding = true;
        try { for (let job; (job = next());) await job(); } finally { this.feeding = false; }
    }

    // ------------------------------------------------------------ looking around

    get dpr() { return Math.min(window.devicePixelRatio || 1, 2); }
    get whole() { return !this.at && this.zoom === 1; }
    get light() {                                       // the pad: where the sun stands as seen from here
        const a = (this.sun[0] - this.turn[0]) * RAD, b = this.sun[1] * RAD; return [Math.sin(a) * Math.cos(b), -Math.sin(b)];
    }
    get behind() { return Math.cos((this.sun[0] - this.turn[0]) * RAD) < 0; }                                      // the sun shines from behind the model
    set light([x, y]) { this.sun = [this.turn[0] + Math.atan2(x, Math.max(Math.sqrt(Math.max(0, 1 - x * x - y * y)), 1e-6)) / RAD, Math.max(4, Math.asin(Math.max(-1, Math.min(1, -y))) / RAD)]; }

    eye(v = this) {                                     // the camera of patina/model/view.py
        const [a, b] = [v.turn[0] * RAD, v.turn[1] * RAD], out = [Math.sin(a) * Math.cos(b), -Math.cos(a) * Math.cos(b), Math.sin(b)], x = [Math.cos(a), Math.sin(a), 0], y = cross(out, x);
        const [lo, hi] = v.box || [[-1, -1, 0], [1, 1, 1]], mid = lo.map((l, i) => (l + hi[i]) / 2), w = this.canvas.clientWidth || 1, h = this.canvas.clientHeight || 1;
        let need = 1e-3;
        for (const p of [lo[0], hi[0]]) for (const q of [lo[1], hi[1]]) for (const r of [Math.max(lo[2], 0), hi[2]]) {
            const c = [p - mid[0], q - mid[1], r - mid[2]]; need = Math.max(need, 1.06 * (Math.abs(dot(c, x)) / (TAN * w / h) + dot(c, out)), 1.06 * (Math.abs(dot(c, y)) / TAN + dot(c, out)));
        }
        return { out, x, y, to: v.at || mid, far: need / v.zoom, w, h };
    }
    get scale() { const e = this.eye(); return e.h / (2 * TAN * e.far); }                                       // page pixels per metre, at the place looked at

    shift(px, py, k) { const e = this.eye(); this.at = e.to.map((t, i) => t + (e.x[i] * px - e.y[i] * py) * k); }
    move(dx, dy, slide = false) {
        if (slide) this.shift(-dx, -dy, 1 / this.scale);
        else { this.turn = [(this.turn[0] - dx * 0.4 + 360) % 360, Math.max(-85, Math.min(89, this.turn[1] + dy * 0.3))]; }
        this.touch();
    }
    zoomBy(f, x, y) {                                   // the place under the pointer stays where it is
        const c = this.canvas, was = 1 / this.scale, z = Math.max(0.4, Math.min(200, this.zoom * f)), k = was * this.zoom / z;
        this.shift((x ?? c.clientWidth / 2) - c.clientWidth / 2, (y ?? c.clientHeight / 2) - c.clientHeight / 2, was - k);
        this.zoom = z; this.touch();
    }
    look() {                                            // all of it; once more: from where it started
        const i = this.sets.now?.info;
        if (this.whole && i) this.turn = [...i.start.turn];
        this.at = null; this.zoom = 1; this.box = i ? [i.lo, i.hi] : null; this.used = Date.now(); this.draw();
    }
    side(turn) { this.turn = [...turn]; this.used = Date.now(); this.draw(); }

    view(size = this.dpr) {
        const c = this.canvas;
        return { shape: "model", map: this.map, at: this.at, zoom: this.zoom, box: this.box, turn: this.turn, canvas: [Math.max(16, Math.round(c.clientWidth * size)), Math.max(16, Math.round(c.clientHeight * size))], sun: this.sun, bright: this.bright };
    }
    turnTo(v) {
        if (!v.stay) {
            this.map = v.map || "lit"; this.at = v.at ? [...v.at] : null; this.zoom = v.zoom || 1;
            if (v.turn) this.turn = [...v.turn];
            if (v.box) this.box = v.box; else if (this.sets.now) this.box = [this.sets.now.info.lo, this.sets.now.info.hi];
        }
        if (v.sun) this.sun = [...v.sun]; else if (v.light) this.light = v.light;
        if (v.bright != null) this.bright = v.bright;
        this.draw();
    }
    pixelOf(p) {                                        // in the picture that is shown, which may be a moment older than the view
        const e = this.eye(this.seen || this), d = p.map((v, i) => v - e.to[i]), deep = e.far - dot(d, e.out), k = e.h / (2 * TAN * deep);
        return deep > 0.02 * e.far ? [e.w / 2 + dot(d, e.x) * k, e.h / 2 - dot(d, e.y) * k] : null;
    }

    // ------------------------------------------------------------ the pictures

    touch() {
        this.used = Date.now(); this.moving = 1; clearTimeout(this.rest);
        this.rest = setTimeout(() => { this.moving = 0; this.draw(); }, 140);
        this.draw();
    }
    draw() { if (!this.queued) { this.queued = true; requestAnimationFrame(() => { this.queued = false; this.paint(); this.run(); }); } }

    async run() {                                       // asks for one picture after the other until nothing is left to make better
        if (this.running) return;
        this.running = true;
        try { while (await this.more()) { /* go on */ } } finally { this.running = false; }
    }
    async more() {
        const { now, other } = this.sets, c = this.canvas;
        if (!now || !c.clientWidth || !c.clientHeight || document.hidden) return false;
        const fast = this.moving, v = this.view(this.dpr * (fast ? this.coarse : 1)), of = JSON.stringify(v), all = other ? [now, other] : [now], news = [];
        if (all.every(s => s.of === of && s.frames >= (fast ? this.quick : s.info.frames))) return false;
        const t = performance.now(), least = Math.min(...all.map(s => s.of === of ? s.frames : 0));
        for (const s of all) {                          // two that are compared get better together: the one that lags behind catches up first
            const had = s.of === of ? s.frames : 0, want = fast ? this.quick : Math.min(s.info.frames, least + this.step), enough = had >= want;
            const got = enough ? null : await this.ask(s.info.id, v, want);
            if (!got && !enough) return false;                                              // gone: there is a newer one, or Patina has ended
            if (got) news.push([s, got, had]);
        }
        if (this.sets.now !== now || this.sets.other !== other) { for (const [, got] of news) got.image.close(); return true; }     // meanwhile there is a newer model
        const ms = performance.now() - t;
        if (fast) {                                     // as fine as this machine can do in the time of a moment
            if (ms > 90 && this.quick > 1) this.quick--; else if (ms < 40 && this.coarse === 1) this.quick = Math.min(8, this.quick + 1);
            else this.coarse = Math.max(0.3, Math.min(1, this.coarse * (ms > 90 ? 0.75 : ms < 40 ? 1.25 : 1)));
        }
        else if (news.every(([, got, had]) => got.frames > had)) this.step = Math.max(1, Math.min(20, Math.ceil(this.step * Math.max(0.4, Math.min(2, 600 / ms)) - 0.3)));
        for (const [s, got] of news) { s.image?.close?.(); Object.assign(s, { image: got.image, frames: got.frames, of }); }
        this.seen = { turn: v.turn, at: v.at, zoom: v.zoom, box: v.box };
        this.paint();
        return true;
    }

    paint() {
        const c = this.canvas, { now, other } = this.sets, w = Math.round(c.clientWidth * this.dpr), h = Math.round(c.clientHeight * this.dpr);
        if (!w || !h) return;
        if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
        this.pen.clearRect(0, 0, w, h);
        if (now?.image) this.pen.drawImage(now.image, 0, 0, w, h);
        if (now?.image && other?.image) {
            const x = Math.round(this.wipe * w), k = other.image.width / w;
            if (x > 0) this.pen.drawImage(other.image, 0, 0, x * k, other.image.height, 0, 0, x, h);
        }
        this.onDraw?.();
    }
}
