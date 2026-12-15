/* SeisFrame Studio: define (accepted design), ground motion, analyze (SeisFrame-LSTM), display. */
"use strict";

const S = {
  status: null, buildings: null, motions: null, ranges: null,
  projectId: null, project: null, model: null, runId: null, run: null, scene: null,
  motion: null, frame: 0, t: 0, playing: false, colorBy: "peak", dScale: 10, gravity: true, slabs: true, groundOn: true,
  selected: null, hinge: null, jobs: {}, source: "pred", sourceChosen: false, recorded: null,
};
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d));
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ev = (name) => name.replace(/_/g, "").trim();

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);       /* a failed job is a normal answer: its record has "error" */
  return data;
}
function message(text, kind) { const el = $("stMsg"); el.textContent = text || ""; el.className = kind === "err" ? "err" : ""; }

/* ------------------------------------------------------------------------------------------------ colours */
/* ------------------------------------------------------------------------------------------------ themes */
/* Colours drawn in code (3D view, strips, live plot, charts, recordings) for the light and the dark interface; the
   page's own colours are CSS variables (style.css, :root[data-theme="dark"]). The data colours (hinge ramps, X / Y
   series) are the same in both. */
const THEMES = {
  light: { plotBg: "#ffffff", grid: "#e6ebf0", zero: "#b8c2cc", dash: "#d0d6dc", font: "#1b2631", dim: "#5d6b79",
    panel: "rgba(255,255,255,0.93)", border: "#d8dee5", mid: "#c3cbd3", bgTop: "#eef2f6", bgBottom: "#c9d3dd",
    grid3d: [0x8796a5, 0xaab6c2], ground: 0xb9a98c, slab: 0xb7c3cf, mark: 0x111111,
    frame: "#8d9aa8", gravity: "#c3cbd3", elastic: "#c9d1d9", idle: "#7fa3c4" },
  dark: { plotBg: "#121a22", grid: "#243140", zero: "#3d4d5e", dash: "#33414f", font: "#d6e0ea", dim: "#93a3b3",
    panel: "rgba(18,26,35,0.93)", border: "#2a3846", mid: "#3a4a5a", bgTop: "#1b2632", bgBottom: "#0a1017",
    grid3d: [0x4d5f72, 0x26323f], ground: 0x4b4334, slab: 0x3a4a5b, mark: 0xffffff,
    frame: "#a7b6c6", gravity: "#5c6b7b", elastic: "#4a5765", idle: "#5f8fbf" },
};
let THEME = "light";
function T() { return THEMES[THEME]; }
const PLASTIC_RAMP = ["#2fbf71", "#c7e83f", "#f6d02f", "#f59a23", "#e8452c", "#b3177a", "#5e17a8"];
const MOMENT_RAMP = ["#2b59c3", "#2fa7d8", "#35c59b", "#b8e04a", "#f6c42f", "#f07c22", "#d7263d"];
/* OpenSees against SeisFrame-LSTM: the colours of the figure bank (OpenSees solid blue, the model dashed orange) */
const OPS_COLOR = "#1565C0", PRED_COLOR = "#EF6C00";
function opsInk() { return THEME === "dark" ? "#7db3f0" : OPS_COLOR; }   /* OpenSees text: lighter on the dark interface */
function ramp(stops, t) {
  t = Math.min(1, Math.max(0, t));
  const x = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x));
  return new THREE.Color(stops[i]).lerp(new THREE.Color(stops[i + 1]), x - i);
}
let ELASTIC = new THREE.Color(T().elastic);
let FRAME_COLOR = new THREE.Color(T().frame), GRAVITY_COLOR = new THREE.Color(T().gravity);

/* ------------------------------------------------------------------------------------------------ 3D view */
const V = {};
function init3D() {
  const host = $("view");
  V.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  V.renderer.setPixelRatio(window.devicePixelRatio);
  host.prepend(V.renderer.domElement);
  V.scene = new THREE.Scene();
  V.camera = new THREE.PerspectiveCamera(35, 1, 0.5, 5000);
  V.camera.up.set(0, 0, 1);
  V.controls = new THREE.OrbitControls(V.camera, V.renderer.domElement);
  V.controls.enableDamping = true; V.controls.dampingFactor = 0.1;
  V.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a96a3, 0.8));
  const sun = new THREE.DirectionalLight(0xffffff, 0.75); sun.position.set(1, -1.4, 2); V.scene.add(sun);
  V.world = new THREE.Group(); V.scene.add(V.world);
  V.box = new THREE.BoxGeometry(1, 1, 1);
  V.sphere = new THREE.SphereGeometry(1, 14, 10);
  V.raycaster = new THREE.Raycaster();
  V.tmpM = new THREE.Matrix4(); V.tmpV = new THREE.Vector3(); V.tmpS = new THREE.Vector3(); V.X = new THREE.Vector3(1, 0, 0);
  new ResizeObserver(resize).observe(host);
  let down = null;
  V.renderer.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
  V.renderer.domElement.addEventListener("pointerup", (e) => {
    if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) pick(e);
    down = null;
  });
  resize();
  requestAnimationFrame(loop);
}
function resize() {
  const host = $("view"), w = host.clientWidth, h = host.clientHeight;
  V.renderer.setSize(w, h); V.camera.aspect = w / Math.max(h, 1); V.camera.updateProjectionMatrix();
}

function endsOfModel(model) {
  /* member ends in the order the server's scene uses: first appearance in the spring list */
  const index = new Map(), ends = [];
  model.springs.member.forEach((m, s) => {
    const key = m * 10 + model.springs.end[s];
    if (!index.has(key)) { index.set(key, ends.length); ends.push({ member: m, end: model.springs.end[s], springs: [s], governing: s }); }
    else ends[index.get(key)].springs.push(s);
  });
  return ends;
}

function buildScene() {
  const m = S.model;
  while (V.world.children.length) V.world.remove(V.world.children[0]);
  if (!m) return;
  const nodes = m.nodes, mem = m.members;
  let minx = Infinity, maxx = -Infinity, miny = Infinity, maxy = -Infinity, maxz = 0;
  nodes.forEach((p, i) => { if (!m.node_is_grid[i]) return; minx = Math.min(minx, p[0]); maxx = Math.max(maxx, p[0]); miny = Math.min(miny, p[1]); maxy = Math.max(maxy, p[1]); maxz = Math.max(maxz, p[2]); });
  V.center = [(minx + maxx) / 2, (miny + maxy) / 2]; V.size = [maxx - minx, maxy - miny, maxz];
  V.world.position.set(-V.center[0], -V.center[1], 0);
  V.base = mem.i.map((_, k) => {
    const pi = nodes[mem.i[k]], pj = nodes[mem.j[k]];
    const v = new THREE.Vector3(pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]), len0 = v.length(), dir = v.normalize();
    const column = mem.type[k] === 0;
    return { dir, len0, q: new THREE.Quaternion().setFromUnitVectors(V.X, dir), b: mem.b_in[k] / 12, h: mem.h_in[k] / 12, drop: column ? 0 : -mem.h_in[k] / 24, column };
  });
  /* every member is one straight piece between its displaced ends (V.SEG pieces per column, kept at 1) */
  V.SEG = 1;
  let count = 0;
  V.owner = [];
  V.slot = mem.i.map((_, k) => { const s = count; const n = mem.type[k] === 0 ? V.SEG : 1; for (let i = 0; i < n; i++) V.owner.push(k); count += n; return s; });
  V.ends = S.scene ? S.scene.ends : endsOfModel(m);
  V.main = makeSet(V.world, count);
  V.members = V.main.members; V.hinges = V.main.hinges; V.slabs = V.main.slabs; V.mark = V.main.mark;
  /* Side by side: a second building, drawn from the recorded OpenSees run, beside the prediction along X; same
     camera, exaggeration and colour scales. A display choice only: the two buildings stand apart so both can be seen
     at once. The offset clears the building's width as the 3D view's camera sees it (its X extent plus 0.76 of its
     Y extent, from the iso direction) and a gap. */
  V.twin = null; V.twinGroup = null; V.sideOn = undefined;
  V.twinOffset = V.size[0] + 0.76 * V.size[1] + Math.max(0.25 * Math.max(V.size[0], V.size[1]), 20);
  if (ops()) {
    V.twinGroup = new THREE.Group(); V.twinGroup.position.x = V.twinOffset; V.twinGroup.visible = false; V.world.add(V.twinGroup);
    V.twin = makeSet(V.twinGroup, count);
  }
  makeLabels();
  const span = Math.max(V.size[0], V.size[1]);
  V.gridSpan = span;
  makeGrid();
  if (V.ground) V.scene.remove(V.ground);
  V.ground = new THREE.Mesh(new THREE.PlaneGeometry(span * 1.5, span * 1.5),           /* the site: moves with the ground */
    new THREE.MeshStandardMaterial({ color: T().ground, roughness: 1, transparent: true, opacity: 0.55 }));
  V.ground.position.z = -0.12;
  V.scene.add(V.ground);
  setView(V.view || "iso");
  update();
}

/* One drawn building: members (instanced boxes), hinges (instanced balls), slabs, the selection mark and a label. */
function makeSet(parent, count) {
  const m = S.model, mem = m.members, set = {};
  set.members = new THREE.InstancedMesh(V.box, new THREE.MeshStandardMaterial({ roughness: 0.85 }), count);
  set.members.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  V.owner.forEach((k, i) => set.members.setColorAt(i, mem.system[k] === 0 ? FRAME_COLOR : GRAVITY_COLOR));
  parent.add(set.members);
  set.hinges = new THREE.InstancedMesh(V.sphere, new THREE.MeshStandardMaterial({ roughness: 0.35 }), V.ends.length);
  set.hinges.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  V.ends.forEach((_, k) => set.hinges.setColorAt(k, ELASTIC));
  parent.add(set.hinges);
  const slabMat = new THREE.MeshStandardMaterial({ color: T().slab, transparent: true, opacity: 0.22, depthWrite: false });
  set.slabs = m.floors.elevation_ft.map(() => { const s = new THREE.Mesh(new THREE.BoxGeometry(V.size[0] + 1, V.size[1] + 1, 0.6), slabMat); parent.add(s); return s; });
  set.mark = new THREE.Mesh(new THREE.SphereGeometry(1, 18, 12), new THREE.MeshBasicMaterial({ color: T().mark, wireframe: true }));
  set.mark.visible = false; parent.add(set.mark);
  set.parent = parent;
  return set;
}
/* The labels over the two buildings in the side-by-side view (drawn again when the theme changes). */
function labelSprite(text, color) {
  const c = document.createElement("canvas"); c.width = 1024; c.height = 128;
  const g = c.getContext("2d");
  g.font = "600 56px Segoe UI, sans-serif";
  const w = Math.min(1000, g.measureText(text).width + 64);
  g.fillStyle = T().panel; g.fillRect((1024 - w) / 2, 14, w, 100);
  g.strokeStyle = color; g.lineWidth = 6; g.strokeRect((1024 - w) / 2 + 3, 17, w - 6, 94);
  g.fillStyle = color; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, 512, 66);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, transparent: true }));
  const width = Math.max(70, 1.25 * Math.max(V.size[0], V.size[1]));
  sprite.scale.set(width, width / 8, 1); sprite.renderOrder = 3; sprite.visible = false;
  sprite.position.set(V.center[0], V.center[1], V.size[2] + Math.max(10, 0.14 * V.size[2]));
  return sprite;
}
function makeLabels() {
  for (const set of [V.main, V.twin]) {
    if (!set) continue;
    if (set.label) { set.parent.remove(set.label); set.label.material.map.dispose(); set.label.material.dispose(); }
    const o = ops();
    set.label = set === V.main ? labelSprite("SeisFrame-LSTM (predicted)", PRED_COLOR) : labelSprite(`OpenSees (recorded run ${o ? o.run_id : ""})`, opsInk());
    set.parent.add(set.label);
  }
}

function makeGrid() {
  if (V.grid) V.scene.remove(V.grid);
  V.grid = new THREE.GridHelper(V.gridSpan * 2.6, 26, T().grid3d[0], T().grid3d[1]); V.grid.rotation.x = Math.PI / 2; V.grid.position.z = -0.05;
  V.scene.add(V.grid);
}

/* Switches the interface between light and dark: the CSS variables follow data-theme on <html>; the colours drawn in
   code are changed in place (the camera, the selection and the playback stay as they are) and the charts are drawn
   again. The choice is remembered in this browser. */
const THEME_ICON = { moon: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M13 9.8A5.5 5.5 0 1 1 6.2 3 4.3 4.3 0 0 0 13 9.8z"/></svg>', sun: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="3"/><path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1"/></svg>' };   // the theme button: icon and word, like the other tools
function applyTheme(name) {
  THEME = name === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = THEME;
  try { localStorage.setItem("seisframe-theme", THEME); } catch (err) { /* private window: not remembered */ }
  ELASTIC = new THREE.Color(T().elastic); FRAME_COLOR = new THREE.Color(T().frame); GRAVITY_COLOR = new THREE.Color(T().gravity);
  const button = $("tTheme"); if (button) button.innerHTML = THEME === "dark" ? THEME_ICON.sun + "Light" : THEME_ICON.moon + "Dark";
  const item = document.querySelector('[data-act="theme"]'); if (item) item.textContent = THEME === "dark" ? "Light interface" : "Dark interface";
  if (V.main && S.model) {
    for (const set of [V.main, V.twin]) {
      if (!set) continue;
      V.owner.forEach((k, i) => set.members.setColorAt(i, S.model.members.system[k] === 0 ? FRAME_COLOR : GRAVITY_COLOR));
      set.members.instanceColor.needsUpdate = true;
      if (set.slabs.length) set.slabs[0].material.color.set(T().slab);
      set.mark.material.color.set(T().mark);
    }
    makeLabels();
    if (V.ground) V.ground.material.color.set(T().ground);
    if (V.gridSpan) makeGrid();
    update();
  }
  if (S.model) { renderResults(); renderHinge(); }
}

/* Folds the left (steps) and right (properties, results, hinge) columns away or brings them back; the 3D view takes the
   room (its ResizeObserver resizes the renderer) and the charts of the right column are fitted again once it is back. */
function setPanels(left, right) {
  const app = document.querySelector(".app");
  app.classList.toggle("left-off", !left); app.classList.toggle("right-off", !right);
  S.panels = { left, right };
  try { localStorage.setItem("seisframe-panels", JSON.stringify(S.panels)); } catch (err) { /* not remembered */ }
  $("edgeL").textContent = left ? "‹" : "›"; $("edgeL").title = `${left ? "Hide" : "Show"} the left panel ([)`;
  $("edgeR").textContent = right ? "›" : "‹"; $("edgeR").title = `${right ? "Hide" : "Show"} the right panel (])`;
  if (right && window.Plotly) setTimeout(() => document.querySelectorAll(".side .js-plotly-plot").forEach((p) => Plotly.Plots.resize(p)), 230);
}
function togglePanel(which) {
  const p = S.panels || { left: true, right: true };
  setPanels(which === "left" ? !p.left : p.left, which === "right" ? !p.right : p.right);
}

function setView(kind) {
  V.view = kind;
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === kind));
  if (!V.size) return;
  const r = Math.max(V.sideOn ? 0.78 * (V.size[0] + V.twinOffset) : V.size[0], V.size[1], V.size[2]);
  const dir = { iso: [1.9, -2.5, 1.3], xz: [0, -1, 0.04], yz: [1, 0, 0.04], plan: [0.001, -0.001, 1] }[kind];
  V.controls.target.set(0, 0, kind === "plan" ? 0 : V.size[2] * 0.45);
  V.camera.position.copy(V.controls.target).add(new THREE.Vector3(...dir).normalize().multiplyScalar(r * 3.3));
  V.controls.update();
}

/* The building is drawn exactly at the model's own 0.02 s steps: at time t, the last predicted step at or before t,
   with no thinning, interpolation or smoothing. Hinge colours use the 0.1 s frames of the hinge arrays (the last frame
   at or before t). With the ground switched on, the ground displacement derived from the applied record is added
   under the building, with the same exaggeration factor; otherwise the building moves relative to a still ground. */
function frameDt() { return S.scene.frame_rows * S.scene.clock_dt; }
function stepAt() { return Math.min(S.scene.rows - 1, Math.max(0, Math.floor(S.t / S.scene.clock_dt + 1e-6))); }
function frameAt() { return Math.min(S.scene.frames - 1, Math.max(0, Math.floor(S.t / frameDt() + 1e-6))); }
function groundShift() {
  if (!S.scene || !S.groundOn || !S.scene.ground_disp_in) return [0, 0];
  const g = S.scene.ground_disp_in[V.step];
  return [g[0] / 12 * S.dScale, g[1] / 12 * S.dScale];
}
/* The response the view draws: the prediction, or (Response: OpenSees) the recorded OpenSees run of the same building
   and motion, which the server gives in the same arrays, on the same clock and with the same colour scales. */
function ops() { return S.scene ? S.scene.opensees || null : null; }
function shown() { return S.source === "ops" && ops() ? ops() : S.scene; }
function describeSource(html) {
  const o = ops();
  if (S.source === "ops" && o) return `OpenSees response history, recorded run ${o.run_id}`;
  if (S.source === "side" && o) return html ? `<span style="color:${PRED_COLOR}">SeisFrame-LSTM prediction</span> beside <span style="color:${opsInk()}">OpenSees run ${esc(o.run_id)}</span> (labelled)`
    : `SeisFrame-LSTM prediction beside OpenSees run ${o.run_id}`;
  return "SeisFrame-LSTM prediction";
}
function relativeFloor(level, src) { return (src || shown()).floor_disp_step_in[V.step][level - 1]; }
function nodeShift(level, src) {
  if (!S.scene) return [0, 0];
  const g = V.gShift || [0, 0];
  if (level < 1) return g;
  const d = relativeFloor(level, src);
  return [g[0] + d[0] / 12 * S.dScale, g[1] + d[1] / 12 * S.dScale];
}
function nodePos(i, src) { const p = S.model.nodes[i], u = nodeShift(S.model.node_level[i], src); return [p[0] + u[0], p[1] + u[1], p[2]]; }
/* A point at xi (0 at node i, 1 at node j) of member k: on the straight line between its two end positions. The model
   predicts the floor displacements only, so a member is drawn as the chord between its displaced ends; no shape is
   assumed between them. */
function memberPoint(k, xi, src) {
  const mem = S.model.members, b = V.base[k], P = nodePos(mem.i[k], src), Q = nodePos(mem.j[k], src);
  return [P[0] + (Q[0] - P[0]) * xi, P[1] + (Q[1] - P[1]) * xi, P[2] + (Q[2] - P[2]) * xi + b.drop];
}
function visible(k) { return S.gravity || S.model.members.system[k] === 0; }

function endValue(e, from) {
  const sc = S.scene;
  if (!sc) return { t: 0, v: 0, on: false };
  const src = from || shown(), at = S.frame * sc.ends.length + e;
  if (S.colorBy === "moment") { const v = src._moment[at] / 255 * sc.moment_bound; return { v, t: v / sc.moment_bound, on: v >= 1.0 }; }
  const raw = S.colorBy === "peak" ? src._peak[at] : src._plastic[at];
  const v = raw / 255 * sc.plastic_scale_mrad;
  return { v, t: sc.plastic_scale_mrad > 1 ? (v - 1) / (sc.plastic_scale_mrad - 1) : 0, on: v > 1.0 };
}

function placePiece(mesh, index, k, p0, p1, show) {
  const b = V.base[k], v = V.tmpV, s = V.tmpS;
  const d = new THREE.Vector3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
  const len = d.length(); d.normalize();
  const q = new THREE.Quaternion().setFromUnitVectors(b.dir, d).multiply(b.q.clone());
  v.set((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2);
  s.set(show ? len : 0, show ? b.b : 0, show ? b.h : 0);
  mesh.setMatrixAt(index, V.tmpM.compose(v, q, s));
}
function update() {
  if (!S.model || !V.main) return;
  if (S.scene) { V.step = stepAt(); S.frame = frameAt(); V.gShift = groundShift(); } else { V.step = 0; V.gShift = [0, 0]; }
  const side = S.source === "side" && !!ops();
  placeSet(V.main, S.scene ? shown() : null);
  if (V.twin) { V.twinGroup.visible = side; if (side) placeSet(V.twin, ops()); }
  V.main.label.visible = side; if (V.twin) V.twin.label.visible = side;
  arrange(side);
  if (V.grid) V.grid.position.set(V.gShift[0], V.gShift[1], -0.05);
  if (V.ground) V.ground.position.set(V.gShift[0], V.gShift[1], -0.12);
  overlay();
}
/* Centres the scene on the building, or on the pair in the side-by-side view, and frames it again on a change. */
function arrange(side) {
  if (V.sideOn === side) return;
  V.sideOn = side;
  V.world.position.set(-V.center[0] - (side ? V.twinOffset / 2 : 0), -V.center[1], 0);
  if (V.ground) V.ground.scale.set(side ? 1 + V.twinOffset / (V.gridSpan * 1.5) : 1, 1, 1);
  setView(V.view || "iso");
}
/* Places one drawn building at the current step of the response ``src`` (the prediction or the OpenSees run). */
function placeSet(set, src) {
  const mem = S.model.members;
  const v = V.tmpV, s = V.tmpS;
  mem.i.forEach((_, k) => {
    const b = V.base[k], show = visible(k);
    if (!b.column) { placePiece(set.members, V.slot[k], k, memberPoint(k, 0, src), memberPoint(k, 1, src), show); return; }
    for (let piece = 0; piece < V.SEG; piece++)
      placePiece(set.members, V.slot[k] + piece, k, memberPoint(k, piece / V.SEG, src), memberPoint(k, (piece + 1) / V.SEG, src), show);
  });
  set.members.instanceMatrix.needsUpdate = true;
  V.ends.forEach((e, k) => {
    const member = e.member, b = V.base[member];
    const off = Math.min(b.len0 / 4, Math.max(b.b, b.h) * 0.75 + 0.4);
    const p = memberPoint(member, e.end === 1 ? off / b.len0 : 1 - off / b.len0, src);
    const val = endValue(k, src);
    const show = visible(member) && (!S.scene || val.on || S.colorBy === "moment");
    const core = 0.5 * Math.max(b.b, b.h);                     /* the ball must stand out of the member's section */
    const radius = !S.scene ? core * 0.75 : core * (0.95 + 0.6 * val.t);   /* size and colour both encode the value */
    v.set(p[0], p[1], p[2]);
    s.setScalar(show ? radius : 0.0001);
    set.hinges.setMatrixAt(k, V.tmpM.compose(v, new THREE.Quaternion(), s));
    set.hinges.setColorAt(k, !S.scene ? new THREE.Color(T().idle) : val.on || S.colorBy === "moment"
      ? ramp(S.colorBy === "moment" ? MOMENT_RAMP : PLASTIC_RAMP, val.t) : ELASTIC);
    if (S.selected === k) { set.mark.position.copy(v); set.mark.scale.setScalar(radius * 1.35 + 0.3); }
  });
  set.hinges.instanceMatrix.needsUpdate = true;
  if (set.hinges.instanceColor) set.hinges.instanceColor.needsUpdate = true;
  set.mark.visible = S.selected !== null;
  S.model.floors.elevation_ft.forEach((z, i) => {
    const u = nodeShift(i + 1, src);
    set.slabs[i].position.set(V.center[0] + u[0], V.center[1] + u[1], z + 0.3);
    set.slabs[i].visible = S.slabs;
  });
}

function loop(now) {
  if (S.playing && S.scene) {
    const dt = Math.min(0.1, (now - (V.last || now)) / 1000) * Number($("speed").value);
    const end = (S.scene.frames - 1) * frameDt();
    let t = S.t + dt;
    if (t >= end) {
      if (V.rec) { t = end; setTime(t, true); finishRecording(); } else t = 0;
    }
    setTime(t, true);
  }
  V.last = now;
  V.controls.update();
  V.renderer.render(V.scene, V.camera);
  drawHud();
  drawLive();
  if (V.rec) composite();
  requestAnimationFrame(loop);
}

function pick(e) {
  if (!V.hinges) return;
  const rect = V.renderer.domElement.getBoundingClientRect();
  V.raycaster.setFromCamera(new THREE.Vector2((e.clientX - rect.left) / rect.width * 2 - 1, -(e.clientY - rect.top) / rect.height * 2 + 1), V.camera);
  const sets = [V.main, ...(V.twin && V.twinGroup.visible ? [V.twin] : [])];   /* a hinge of either building selects that end */
  const hit = V.raycaster.intersectObjects(sets.map((x) => x.hinges))[0];
  if (hit) { selectEnd(hit.instanceId); return; }
  const m = V.raycaster.intersectObjects(sets.map((x) => x.members))[0];
  if (m) {
    const k = V.owner[m.instanceId], list = V.ends.map((x, i) => [x, i]).filter(([x]) => x.member === k);
    if (list.length) {
      const best = S.scene ? list.reduce((a, b) => (a[0].peak_plastic_mrad >= b[0].peak_plastic_mrad ? a : b)) : list[0];
      selectEnd(best[1]);
    }
    return;
  }
  clearSelection();                                   /* a click on empty space lets the hinge go */
}
function clearSelection() {
  if (S.selected === null) return;
  S.selected = null; S.hinge = null; S.hingeAxes = null; V.live = null;
  update(); renderProps(); renderHinge();
}

/* ------------------------------------------------------------------------------------------------ live hysteresis */
/* The loop of the selected hinge drawn up to the current time while the simulation plays: the predicted total rotation
   run through the hinge's own IMKPeakOriented material (Andro's rule of 2026-11-24), at every 0.02 s step up to the
   last step at or before t, with nothing thinned or smoothed. The axes are fixed to the whole record's extent. A
   column end carries two springs (its two bending axes, local y and local z): both loops are drawn, one under the
   other, each on its own axes. */
const LIVE_W = 330, LIVE_HEAD = 40, LIVE_BLOCK = 220, LIVE_COLORS = ["#b3177a", "#2b59c3"];
/* With a recorded OpenSees run, the OpenSees loop as recorded (blue) is drawn under the IMK replay of the predicted
   rotation (orange), both up to the same step, on axes that hold both whole records. */
function prepareLive(list) {
  if (!list || !list.length || !S.model) { V.live = null; return; }
  const h0 = list[0], k = h0.member, mm = S.model.members, withOps = !!h0.opensees;
  const loops = list.map((h, i) => {
    const m = h.m_imk, p = h.p_imk_mrad, om = withOps ? h.opensees.m : null, op = withOps ? h.opensees.p_mrad : null;
    let xlo = 0, xhi = 0, ylo = -1, yhi = 1;
    for (let j = 0; j < m.length; j++) { xlo = Math.min(xlo, p[j]); xhi = Math.max(xhi, p[j]); ylo = Math.min(ylo, m[j]); yhi = Math.max(yhi, m[j]); }
    if (om) for (let j = 0; j < om.length; j++) { xlo = Math.min(xlo, op[j]); xhi = Math.max(xhi, op[j]); ylo = Math.min(ylo, om[j]); yhi = Math.max(yhi, om[j]); }
    if (xhi - xlo < 1) { xlo -= 0.5; xhi += 0.5; }
    const px = (xhi - xlo) * 0.08, py = (yhi - ylo) * 0.08;
    return { m, p, om, op, axis: h.axis, color: withOps ? PRED_COLOR : LIVE_COLORS[i % LIVE_COLORS.length], xlo: xlo - px, xhi: xhi + px, ylo: ylo - py, yhi: yhi + py };
  });
  const block = LIVE_BLOCK + (withOps ? 14 : 0);
  V.live = { loops, dt: h0.dt, block, height: LIVE_HEAD + loops.length * block + 22,
    title: `Live hysteresis · ${role(k)} ${mm.tag[k]}, end ${h0.end === 1 ? "i" : "j"}`,
    sub: withOps ? `level ${mm.level[k]} · ${loops.length > 1 ? "two axes" : h0.axis} · orange: IMK replay · blue: OpenSees`
      : `level ${mm.level[k]} · ${loops.length > 1 ? "both bending axes" : h0.axis} · IMK replay of the predicted rotation` };
}
function drawLoop(ctx, L, n, top0, block) {
  const w = LIVE_W, left = 44, right = w - 12, top = top0 + (L.om ? 32 : 18), bottom = top0 + block - 34;
  const X = (v) => left + (v - L.xlo) / (L.xhi - L.xlo) * (right - left), Y = (v) => bottom - (v - L.ylo) / (L.yhi - L.ylo) * (bottom - top);
  ctx.fillStyle = L.om ? T().font : L.color; ctx.font = "600 11px Segoe UI, sans-serif"; ctx.fillText(L.axis, 10, top0 + 12);
  ctx.font = "11px Cascadia Mono, Consolas, monospace"; ctx.textAlign = "right"; ctx.fillStyle = L.om ? PRED_COLOR : T().font;
  ctx.fillText(`${L.om ? "SeisFrame " : ""}M/My ${L.m[n].toFixed(3)}  θp ${L.p[n].toFixed(2)} mrad`, right, top0 + 12);
  if (L.om) { ctx.fillStyle = opsInk(); ctx.fillText(`OpenSees M/My ${L.om[n].toFixed(3)}  θp ${L.op[n].toFixed(2)} mrad`, right, top0 + 26); }
  ctx.textAlign = "left";
  ctx.strokeStyle = T().grid; ctx.strokeRect(left, top, right - left, bottom - top);
  ctx.strokeStyle = T().zero; ctx.beginPath(); ctx.moveTo(X(0), top); ctx.lineTo(X(0), bottom); ctx.moveTo(left, Y(0)); ctx.lineTo(right, Y(0)); ctx.stroke();
  ctx.setLineDash([3, 3]); ctx.strokeStyle = T().dash; ctx.beginPath();
  for (const v of [1, -1]) if (v > L.ylo && v < L.yhi) { ctx.moveTo(left, Y(v)); ctx.lineTo(right, Y(v)); }
  ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = T().dim; ctx.font = "10px Cascadia Mono, Consolas, monospace";
  ctx.textAlign = "right"; [L.ylo, 0, L.yhi].forEach((v) => ctx.fillText(v.toFixed(2), left - 4, Y(v) + 3));
  ctx.textAlign = "center"; [L.xlo, 0, L.xhi].forEach((v) => ctx.fillText(v.toFixed(1), X(v), bottom + 12));
  ctx.textAlign = "left"; ctx.font = "10px Segoe UI, sans-serif";
  ctx.fillText("plastic rotation (mrad)", left + (right - left) / 2 - 50, bottom + 24);
  ctx.save(); ctx.translate(11, (top + bottom) / 2 + 18); ctx.rotate(-Math.PI / 2); ctx.fillText("M / My", 0, 0); ctx.restore();
  if (L.om) {
    ctx.strokeStyle = OPS_COLOR; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(X(L.op[0]), Y(L.om[0]));
    for (let i = 1; i <= n; i++) ctx.lineTo(X(L.op[i]), Y(L.om[i]));
    ctx.stroke();
  }
  ctx.strokeStyle = L.color; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(X(L.p[0]), Y(L.m[0]));
  for (let i = 1; i <= n; i++) ctx.lineTo(X(L.p[i]), Y(L.m[i]));
  ctx.stroke(); ctx.lineWidth = 1;
  ctx.strokeStyle = T().plotBg; ctx.lineWidth = 2;
  if (L.om) { ctx.fillStyle = OPS_COLOR; ctx.beginPath(); ctx.arc(X(L.op[n]), Y(L.om[n]), 4.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
  ctx.fillStyle = L.om ? PRED_COLOR : "#e8452c";
  ctx.beginPath(); ctx.arc(X(L.p[n]), Y(L.m[n]), 4.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
}
function drawLive() {
  const c = $("live");
  if (!V.live || !S.scene) { c.hidden = true; return; }
  c.hidden = false;
  const L = V.live, ratio = window.devicePixelRatio || 1, w = LIVE_W, h = L.height;
  if (c.width !== w * ratio || c.height !== h * ratio) { c.width = w * ratio; c.height = h * ratio; c.style.width = `${w}px`; c.style.height = `${h}px`; }
  const ctx = c.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = T().panel; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = T().border; ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  ctx.fillStyle = T().font; ctx.font = "600 12px Segoe UI, sans-serif"; ctx.fillText(L.title, 10, 17);
  ctx.fillStyle = T().dim; ctx.font = "11px Segoe UI, sans-serif"; ctx.fillText(L.sub, 10, 32);
  const n = Math.min(L.loops[0].m.length - 1, Math.max(0, Math.floor(S.t / L.dt + 1e-6)));
  L.loops.forEach((loop, i) => drawLoop(ctx, loop, n, LIVE_HEAD + i * L.block, L.block));
  ctx.fillStyle = "rgba(22,32,43,0.86)"; ctx.fillRect(0, h - 22, w, 22);
  ctx.fillStyle = "#ffffff"; ctx.font = "11px Cascadia Mono, Consolas, monospace";
  ctx.fillText(`t ${(n * L.dt).toFixed(2)} s`, 10, h - 7);
}

/* ------------------------------------------------------------------------------------------------ overlays */
function overlay() {
  const info = $("ovInfo"), legend = $("ovLegend");
  if (!S.model) { info.hidden = legend.hidden = true; return; }
  info.hidden = false;
  const g = S.model.geometry;
  let text = `<b>${esc(S.model.design_id)}</b> · ${g.NUM_BAY_X}×${g.NUM_BAY_Y} bays · ${g.NUM_FLOOR} stories`;
  if (S.scene) {
    const top = S.model.floors.elevation_ft.length, roof = relativeFloor(top), o = ops();
    const both = S.source === "side" && o ? relativeFloor(top, o) : null;
    text += `<br>${describeSource(true)}
      <br>t = ${S.t.toFixed(2)} s · roof relative to the ground X ${fmt(roof[0], 2)} in, Y ${fmt(roof[1], 2)} in${both ? ` <span style="color:${opsInk()}">(OpenSees X ${fmt(both[0], 2)}, Y ${fmt(both[1], 2)})</span>` : ""}
      <br>${S.groundOn && S.scene.ground_disp_in ? `ground and building motion × ${S.dScale}` : `building motion × ${S.dScale}, ground held still`}`;
  } else text += "<br>undeformed · no prediction loaded";
  info.innerHTML = text;
  legend.hidden = !S.scene;
  if (!S.scene) return;
  const stops = (S.colorBy === "moment" ? MOMENT_RAMP : PLASTIC_RAMP).map((c, i, a) => `${c} ${100 * i / (a.length - 1)}%`).join(",");
  const title = { peak: "Peak plastic rotation so far (mrad)", now: "Plastic rotation now (mrad)", moment: "|M| / My now" }[S.colorBy];
  const lo = S.colorBy === "moment" ? 0 : 1, hi = S.colorBy === "moment" ? S.scene.moment_bound : S.scene.plastic_scale_mrad;
  legend.innerHTML = `<b>${title}</b> ${S.source === "ops" && ops() ? '<span class="tag ops">OpenSees</span>' : S.source === "side" && ops() ? '<span class="tag pred">predicted</span> <span class="tag ops">OpenSees</span>' : '<span class="tag pred">predicted</span>'}<div class="legend-bar" style="background:linear-gradient(90deg,${stops})"></div>
    <div class="legend-ticks"><span>${fmt(lo, 1)}</span><span>${fmt((lo + hi) / 2, 1)}</span><span>${fmt(hi, 1)}</span></div>
    <div style="font-size:11px;color:#5d6b79">${S.colorBy === "moment" ? "every hinge shown" : "hinges below 1 mrad hidden"}</div>`;
}

/* ------------------------------------------------------------------------------------------------ tree */
function renderTree() {
  const p = S.project, m = S.model, r = S.run;
  const step = (n, title, done, active, body) =>
    `<div class="step ${done ? "done" : ""} ${active ? "active" : ""}"><h3><span><span class="n">${done ? "✓" : n}</span>${title}</span></h3><div class="body">${body}</div></div>`;
  let building = `<p>No building.</p><button class="link" data-act="new">New from accepted design…</button>`;
  if (p && m) {
    const g = m.geometry, split = p.project.split;
    const isEdit = p.project.edits && Object.keys(p.project.edits).length, typed = p.project.spec;
    building = typed ? `<p><b>Typed building</b> <span class="tag typed">typed</span></p><p style="font-size:11px;color:#5d6b79">sections started from ${esc(typed.template)}</p>`
      : `<p><b>${esc(isEdit ? p.project.base_design_id : m.design_id)}</b> <span class="tag ${split}">${split}</span>${isEdit ? ' <span class="tag edited">edited</span>' : ""}</p>`;
    building += `
      <div class="kv"><span>Grid</span><span>${g.NUM_BAY_X} × ${g.NUM_BAY_Y} bays, ${g.NUM_FLOOR} stories</span>
      <span>Bays</span><span>${fmt(g.BAY_X / 12, 1)} × ${fmt(g.BAY_Y / 12, 1)} ft</span>
      <span>Story height</span><span>${fmt(g.STORY_H / 12, 1)} ft</span>
      <span>Site</span><span>SDS ${m.site.sds}, SD1 ${m.site.sd1} (Risk ${m.site.risk_category})</span>
      <span>Hinges</span><span>${m.springs.member.length} springs, ${m.members.i.length} members</span></div>
      ${p.warnings && p.warnings.length ? `<div class="warnings"><b>${p.warnings.length} outside training</b></div>` : ""}
      <p style="margin-top:6px"><button class="link" data-act="new">Other building…</button> · <button class="link" data-act="projects">Projects…</button></p>`;
  } else if (p && !p.built) building = `<p>${esc(p.project.design_id)}: not built yet.</p>`;
  const edits = p && p.project.edits && Object.keys(p.project.edits).length ? p.project.edits : null;
  const groups = m ? `${edits ? `<p><span class="tag edited">edited</span> from ${esc(p.project.base_design_id)}; not code-checked</p>
      <ul style="margin:4px 0 6px 16px;padding:0;font-size:12px">${editsText(edits).map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : `<p>${(p.ties || []).length} design ties (three-story bands × system), as designed.</p>`}
    <button class="link" data-act="assign">Edit sections and reinforcement…</button> · <button class="link" data-act="groups">Member groups</button>` : "<p>Open a building first.</p>";
  const mo = S.motion;
  const motion = mo ? `<p><b>${esc(ev(mo.row.event))}</b> ${mo.row.event_year || ""}, M ${mo.row.magnitude ?? "?"}</p>
      <div class="kv"><span>Records</span><span>${esc(mo.record_x)}<br>${esc(mo.record_y)}</span><span>Scale</span><span>${fmt(mo.scale, 3)} / ${fmt(mo.scale_y, 3)}</span>
      ${mo.preview ? `<span>PGA</span><span>${fmt(mo.preview.peak_g[0], 3)} g / ${fmt(mo.preview.peak_g[1], 3)} g</span><span>Length</span><span>${fmt(mo.preview.duration_sec, 1)} s (${mo.preview.rows} steps)</span>` : ""}</div>
      ${recordedCaseOf(mo) ? `<p><span class="tag ops">OpenSees</span> recorded run ${esc(recordedCaseOf(mo).run_id)} on file: the prediction will be compared with it</p>`
        : S.recorded && S.recorded.cases.length ? `<p style="font-size:11px;color:#5d6b79">${S.recorded.cases.length} recorded OpenSees cases of this building; choose one under Change… to compare</p>` : ""}
      <button class="link" data-act="motion">Change…</button>` : `<p>No motion chosen.</p>${m ? '<button class="link" data-act="motion">Choose record pair and scale…</button>' : ""}`;
  const runs = p && p.runs.length ? `<ul class="mini-list">${p.runs.slice().reverse().map((x) =>
      `<li data-run="${esc(x.run_id)}" class="${x.run_id === S.runId ? "sel" : ""}"><span>${esc(x.motion.record_x)} × ${fmt(x.motion.scale_x, 2)}</span><span>${fmt(x.summary.largest_plastic_rotation_mrad, 1)} mrad</span></li>`).join("")}</ul>` : "";
  const analyze = `${m && S.motion ? `<button class="link" data-act="run">Run SeisFrame-LSTM</button>` : "<p>Needs a building and a motion.</p>"}
      ${runs ? `<p style="margin-top:6px">Predictions of this building:</p>${runs}` : ""}`;
  const display = r ? `<p>${esc(r.run.motion.record_x)} × ${fmt(r.run.motion.scale_x, 3)}</p>
      <p>Play the response with the timeline; click a hinge (or a member) for its response.</p>
      ${r.scene.opensees ? `<p><span class="tag ops">OpenSees</span> compared with recorded run ${esc(r.scene.opensees.run_id)}; Response chooses what the 3D view draws (side by side, either one)</p>` : ""}` : "<p>Run or open a prediction.</p>";
  $("tree").innerHTML = step(1, "Define · building", !!m, !m, building) + step(2, "Assign · sections", !!m, false, groups)
    + step(3, "Ground motion", !!S.motion, !!m && !S.motion, motion) + step(4, "Analyze", !!r, !!m && !!S.motion && !r, analyze)
    + step(5, "Display", !!r, !!r, display);
  $("tMotion").disabled = !m; $("tRun").disabled = !(m && S.motion); $("tAssign").disabled = !(m && p && p.ties);
  $("empty").style.display = m ? "none" : "flex";
}

/* ------------------------------------------------------------------------------------------------ properties */
function role(k) { const m = S.model.members; return (m.system[k] === 0 ? "frame " : "gravity ") + (m.type[k] === 0 ? "column" : "beam"); }
function sectionGroups() {
  if (!S.model) return [];
  const m = S.model.members, out = new Map();
  m.i.forEach((_, k) => {
    const band = Math.floor((m.level[k] - 1) / 3);
    const key = `${role(k)}|${band}`;
    const g = out.get(key) || { role: role(k), band, levels: new Set(), designs: new Map(), count: 0, axial: 0 };
    g.levels.add(m.level[k]); g.count++; g.axial = Math.max(g.axial, m.axial_ratio[k]);
    const d = `${m.b_in[k]}×${m.h_in[k]} · ${m.fc_ksi[k]} ksi · ${m.top_bars[k]}+${m.bot_bars[k]}${m.side_bars[k] ? `+2×${m.side_bars[k]}` : ""} #${m.bar_size[k]} · #${m.tie_bar_size[k]} ×${m.tie_legs[k]} @ ${m.tie_spacing_in[k]}`;
    g.designs.set(d, (g.designs.get(d) || 0) + 1);
    out.set(key, g);
  });
  const order = ["frame column", "frame beam", "gravity column", "gravity beam"];
  return [...out.values()].sort((a, b) => order.indexOf(a.role) - order.indexOf(b.role) || a.band - b.band);
}
function renderProps() {
  const el = $("tab-props");
  if (!S.model) { el.innerHTML = `<div class="note">Open a building to see its properties.</div>`; return; }
  const m = S.model, p = S.project, b = p.build || {};
  const sel = S.selected !== null && V.ends ? V.ends[S.selected] : null;
  let html = "";
  if (sel) {
    const k = sel.member, mm = m.members;
    html += `<h4>Selected member end</h4><div class="kv"><span>Member</span><span>tag ${mm.tag[k]}, ${role(k)}, level ${mm.level[k]}, end ${sel.end === 1 ? "i" : "j"}</span>
      <span>Section</span><span>${mm.b_in[k]} × ${mm.h_in[k]} in, f'c ${mm.fc_ksi[k]} ksi${mm.flange_width_in[k] ? `, flange ${mm.flange_width_in[k]} in` : ""}</span>
      <span>Bars</span><span>${mm.top_bars[k]} top + ${mm.bot_bars[k]} bottom${mm.side_bars[k] ? ` + 2×${mm.side_bars[k]} side` : ""}, #${mm.bar_size[k]}</span>
      <span>Ties</span><span>#${mm.tie_bar_size[k]}, ${mm.tie_legs[k]} legs @ ${mm.tie_spacing_in[k]} in</span>
      <span>Gravity P/(Ag f'c)</span><span>${fmt(mm.axial_ratio[k], 3)}</span>
      <span>Springs</span><span>${sel.springs.length} (${sel.springs.length > 1 ? "two bending axes" : "one bending axis"})</span></div>`;
  }
  html += `<h4>Building</h4>`;
  html += p.warnings && p.warnings.length ? `<div class="warnings"><b>Outside the training buildings:</b><br>${p.warnings.map((w) => `${esc(w.item)}: ${esc(JSON.stringify(w.value))} (training ${esc(JSON.stringify(w.range))})`).join("<br>")}</div>`
    : `<div class="ok">Inside the ranges of the ${S.status ? S.status.buildings.train : ""} training buildings.</div>`;
  html += `<div class="kv" style="margin-top:6px"><span>Design</span><span>${esc(m.design_id)} (${p.project.split})</span>
    ${p.project.spec ? `<span>Started from</span><span>${esc(p.project.spec.template)}</span>
      <span>Slab</span><span>${b.slab ? `${b.slab.thickness_in} in, bar layout ${b.slab.layout_selected ? "selected" : "none"}, ${b.slab.distinct_floors} distinct floor${b.slab.distinct_floors > 1 ? "s" : ""} (generator's slab stage, ${fmt(b.seconds.slab_stage, 0)} s)` : ""}</span>`
    : `<span>Record</span><span style="word-break:break-all">${esc((b.record || "").split("\\").slice(-2).join("\\"))}</span>
    <span>Profile</span><span>${esc(b.analysis_profile || "")}</span>`}
    <span>Built</span><span>${b.seconds ? `${fmt(b.seconds.build_gravity_modes, 1)} s (model, gravity, modes)` : ""}</span>
    <span>Floor weights</span><span>${m.floors.weight_kip.map((w) => fmt(w, 0)).join(", ")} kip</span></div>`;
  html += `<h4 id="groups">Section groups</h4><table class="grid"><tr><th>Group</th><th>Stories</th><th class="num">n</th><th>b×h · f'c · bars · ties</th></tr>${sectionGroups().map((g) =>
    `<tr><td>${g.role}</td><td>${Math.min(...g.levels)}–${Math.max(...g.levels)}</td><td class="num">${g.count}</td><td>${[...g.designs.keys()].map(esc).join("<br>")}</td></tr>`).join("")}</table>`;
  html += `<h4>Modes at the gravity state</h4><table class="grid"><tr><th>Mode</th><th class="num">T (s)</th><th class="num">Mass X</th><th class="num">Mass Y</th></tr>${m.modes.period_sec.map((t, i) =>
    `<tr><td>${i + 1}</td><td class="num">${fmt(t, 3)}</td><td class="num">${fmt(m.modes.mass_ratio_x[i], 3)}</td><td class="num">${fmt(m.modes.mass_ratio_y[i], 3)}</td></tr>`).join("")}</table>`;
  el.innerHTML = html;
}

/* ------------------------------------------------------------------------------------------------ results */
const PLOT = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
function layout(extra) {
  return Object.assign({ margin: { l: 48, r: 10, t: 26, b: 36 }, font: { family: "Segoe UI, sans-serif", size: 11, color: T().font }, paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: T().plotBg, legend: { orientation: "h", y: -0.22 }, xaxis: { gridcolor: T().grid, zerolinecolor: T().zero },
    yaxis: { gridcolor: T().grid, zerolinecolor: T().zero } }, extra);
}
function labelsBlock() {
  return `<div class="note"><span class="tag pred">predicted</span> hinge moment (M / My) and plastic rotation at every 0.02 s; floor displacement X and Y; story drift from them.<br>
    <span class="tag derived">derived</span> total rotation; IMK hysteresis = the predicted rotation through the hinge's own IMK material.<br>
    <span class="tag none">not given</span> base shear, member axial and shear force, joint shear, floor acceleration, floor twist.${ops() ? `<br>
    <span class="tag ops">OpenSees</span> the stored response history of this building under this motion (its training or validation sample, or its held-out test record): hinge moment and rotation, floor displacement X and Y, as recorded.` : ""}</div>`;
}
const CLASS_NAME = { frame_beam: "frame beams", frame_column: "frame columns", gravity_beam: "gravity beams", gravity_column: "gravity columns" };
const pct = (v) => (v === null || v === undefined ? "n/a" : `${(100 * v).toFixed(1)} %`);
function sameScale(a, b) { return Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b)); }
function recordedCaseOf(mo) {
  if (!mo || !S.recorded) return null;
  return S.recorded.cases.find((c) => c.record_x === mo.record_x && c.record_y === mo.record_y && sameScale(c.scale_x, mo.scale) && sameScale(c.scale_y, mo.scale_y)) || null;
}
/* The comparison of a prediction with the recorded OpenSees run it reproduces (scene.opensees from the server). */
function opsCompareHtml(o, sm) {
  const os = o.summary, er = o.errors;
  const row = (label, a, b, d) => `<tr><td>${label}</td><td class="num">${fmt(a, d)}</td><td class="num">${fmt(b, d)}</td><td class="num">${a - b >= 0 ? "+" : ""}${fmt(a - b, d)}</td></tr>`;
  return `<h4>Compared with OpenSees <span class="tag ops">OpenSees</span></h4>
    <div class="note"><span class="key pred"></span>SeisFrame-LSTM <span class="key ops"></span>OpenSees, recorded run <b>${esc(o.run_id)}</b> of this building
      (${esc(ev(o.event))}, ${esc(o.intensity || "")}, ${esc(o.split)} sample${o.campaign ? `, ${esc(o.campaign)}` : ""}): the stored response history, read as recorded.
      Same two records and scale factors; the applied acceleration is bit-identical.${o.rule_check_passed === false ? " <b>The stored run did not pass its rule check.</b>" : ""}${(o.review_flags || []).length ? ` Review flags: ${esc(o.review_flags.join(", "))}.` : ""}</div>
    <table class="grid"><tr><th></th><th class="num">SeisFrame-LSTM</th><th class="num">OpenSees</th><th class="num">difference</th></tr>
      ${row("peak story drift X (%)", sm.largest_story_drift_percent[0], os.largest_story_drift_percent[0], 3)}
      ${row("peak story drift Y (%)", sm.largest_story_drift_percent[1], os.largest_story_drift_percent[1], 3)}
      <tr><td>governing story X / Y</td><td class="num">${sm.governing_story.join(" / ")}</td><td class="num">${os.governing_story.join(" / ")}</td><td></td></tr>
      ${row("peak roof displacement X (in)", os.largest_roof_displacement_in_predicted[0], os.largest_roof_displacement_in[0], 2)}
      ${row("peak roof displacement Y (in)", os.largest_roof_displacement_in_predicted[1], os.largest_roof_displacement_in[1], 2)}
      ${row("largest plastic rotation (mrad)", sm.largest_plastic_rotation_mrad, os.largest_plastic_rotation_mrad, 2)}
      ${row("springs past 1 mrad", sm.springs_past_1_mrad, os.springs_past_1_mrad, 0)}</table>
    <table class="grid" style="margin-top:6px"><tr><th>History</th><th class="num">R² X</th><th class="num">R² Y</th><th class="num">NRMSE X</th><th class="num">NRMSE Y</th></tr>
      <tr><td>story drift, all stories</td><td class="num">${fmt(er.story_drift_r2[0], 3)}</td><td class="num">${fmt(er.story_drift_r2[1], 3)}</td><td></td><td></td></tr>
      <tr><td>roof displacement</td><td class="num">${fmt(er.roof_r2[0], 3)}</td><td class="num">${fmt(er.roof_r2[1], 3)}</td><td class="num">${pct(er.roof_nrmse[0])}</td><td class="num">${pct(er.roof_nrmse[1])}</td></tr></table>
    <h4>Hinge springs by class <span class="tag ops">vs OpenSees</span></h4>
    <table class="grid"><tr><th>Class</th><th class="num">past 1 mrad OpenSees / pred</th><th class="num">plastic NRMSE median</th><th class="num">90th pct</th><th class="num">plastic R²</th><th class="num">M/My R²</th></tr>
      ${er.classes.map((c) => `<tr><td>${CLASS_NAME[c.role]}</td><td class="num">${c.past_1_mrad} / ${c.past_1_mrad_predicted}</td><td class="num">${pct(c.plastic_nrmse_median)}</td><td class="num">${pct(c.plastic_nrmse_p90)}</td><td class="num">${fmt(c.plastic_r2_pooled, 3)}</td><td class="num">${fmt(c.moment_r2_pooled, 3)}</td></tr>`).join("")}</table>
    <div class="note">Plastic NRMSE: RMSE of the predicted plastic rotation history over the spring's largest recorded |plastic rotation|, over the springs past 1 mrad in OpenSees.
      R²: pooled over the springs of the class (plastic: those past 1 mrad; M/My: all). The stored floor displacement has no value at the gravity row (t = 0): drift and roof are compared over the recorded steps,
      and the OpenSees building is drawn at rest at that one step. Floor twist was not recorded.</div>`;
}
function renderResults() {
  const el = $("tab-results");
  if (!S.run) { el.innerHTML = labelsBlock() + `<div class="note">No prediction loaded. Choose a motion and run SeisFrame-LSTM.</div>`; return; }
  const r = S.run.run, sc = S.scene, sm = r.summary, hc = sc.hinge_counts;
  const outside = (r.warnings || []).filter((w) => w.level !== "edited"), edited = (r.warnings || []).find((w) => w.level === "edited");
  const warn = (outside.length ? `<div class="warnings"><b>Outside the training data:</b><br>${outside.map((w) => `${esc(w.item)}: ${esc(JSON.stringify(w.value))} (training ${esc(JSON.stringify(w.range))})`).join("<br>")}</div>`
    : `<div class="ok">Building and motion inside the training ranges.</div>`)
    + (edited ? `<div class="warnings"><b>Edited design:</b> ${esc(edited.note)}</div>` : "");
  const ref = (S.run.references || [])[0];
  const delta = (a, b, d, unit) => { const x = a - b; return `<span style="color:${x > 0 ? "#d23a3a" : "#2f9e57"}">${x >= 0 ? "+" : ""}${fmt(x, d)}${unit}</span>`; };
  const compare = ref ? `<h4>Compared with ${ref.edited ? "another edit" : "the original design"} under the same motion <span class="tag pred">predicted</span></h4>
    <table class="grid"><tr><th></th><th class="num">this</th><th class="num">${ref.edited ? "other edit" : "original"}</th><th class="num">change</th></tr>
    <tr><td>largest plastic rotation (mrad)</td><td class="num">${fmt(sm.largest_plastic_rotation_mrad, 2)}</td><td class="num">${fmt(ref.summary.largest_plastic_rotation_mrad, 2)}</td><td class="num">${delta(sm.largest_plastic_rotation_mrad, ref.summary.largest_plastic_rotation_mrad, 2, "")}</td></tr>
    <tr><td>springs past 1 mrad</td><td class="num">${sm.springs_past_1_mrad}</td><td class="num">${ref.summary.springs_past_1_mrad}</td><td class="num">${delta(sm.springs_past_1_mrad, ref.summary.springs_past_1_mrad, 0, "")}</td></tr>
    <tr><td>peak story drift X (%)</td><td class="num">${fmt(sm.largest_story_drift_percent[0], 3)}</td><td class="num">${fmt(ref.summary.largest_story_drift_percent[0], 3)}</td><td class="num">${delta(sm.largest_story_drift_percent[0], ref.summary.largest_story_drift_percent[0], 3, "")}</td></tr>
    <tr><td>peak story drift Y (%)</td><td class="num">${fmt(sm.largest_story_drift_percent[1], 3)}</td><td class="num">${fmt(ref.summary.largest_story_drift_percent[1], 3)}</td><td class="num">${delta(sm.largest_story_drift_percent[1], ref.summary.largest_story_drift_percent[1], 3, "")}</td></tr></table>`
    : "";
  const o = sc.opensees;
  const opsBlock = o ? opsCompareHtml(o, sm) : `<div class="note"><span class="tag ops">OpenSees</span> no comparison: ${esc(S.run.opensees_reason || "no recorded run")}.</div>`;
  el.innerHTML = `${warn}
    <div class="cards" style="margin-top:6px">
      <div class="card"><div class="v">${fmt(sm.largest_plastic_rotation_mrad, 1)}</div><div class="l">largest plastic rotation (mrad) <span class="tag pred">pred</span></div></div>
      <div class="card"><div class="v">${sm.springs_past_1_mrad}</div><div class="l">hinge springs past 1 mrad of ${r.springs}</div></div>
      <div class="card"><div class="v">${fmt(sm.largest_story_drift_percent[0], 2)} %</div><div class="l">peak story drift X, story ${sm.governing_story[0]}</div></div>
      <div class="card"><div class="v">${fmt(sm.largest_story_drift_percent[1], 2)} %</div><div class="l">peak story drift Y, story ${sm.governing_story[1]}</div></div>
    </div>
    ${labelsBlock()}${opsBlock}${compare}
    ${[["Frame beams, most plastic ends", 0, false, 6], ["Frame columns, most plastic ends", 0, true, 6],
       ["Gravity beams, most plastic ends", 1, false, 4], ["Gravity columns, most plastic ends", 1, true, 4]].map(([title, system, column, n]) => `
    <h4>${title} <span class="tag pred">predicted</span></h4>
    <table class="grid"><tr><th>Member end</th><th class="num">Level</th><th class="num">Peak θp (mrad)${o ? "<br>pred / OpenSees" : ""}</th><th class="num">Peak |M|/My${o ? "<br>pred / OpenSees" : ""}</th></tr>
      ${sc.ends.map((e, i) => [e, i]).filter(([e]) => S.model.members.system[e.member] === system && (S.model.members.type[e.member] === 0) === column)
        .sort((a, b) => b[0].peak_plastic_mrad - a[0].peak_plastic_mrad).slice(0, n).map(([e, i]) =>
        `<tr data-end="${i}" style="cursor:pointer"><td>${role(e.member)} ${S.model.members.tag[e.member]}, end ${e.end === 1 ? "i" : "j"}</td><td class="num">${S.model.members.level[e.member]}</td><td class="num">${fmt(e.peak_plastic_mrad, 2)}${o ? ` / ${fmt(o.ends[i].peak_plastic_mrad, 2)}` : ""}</td><td class="num">${fmt(e.peak_moment_ratio, 3)}${o ? ` / ${fmt(o.ends[i].peak_moment_ratio, 3)}` : ""}</td></tr>`).join("")}</table>`).join("")}
    <h4>Story drift, peak and residual <span class="tag pred">predicted</span>${o ? ' <span class="tag ops">OpenSees</span>' : ""}</h4><div class="plot tall" id="pDrift"></div>
    <h4>Roof displacement <span class="tag pred">predicted</span>${o ? ' <span class="tag ops">OpenSees</span>' : ""}</h4><div class="plot${o ? " tall" : ""}" id="pRoof"></div>
    <h4>Ground motion (applied)</h4><div class="plot" id="pGM"></div>
    <h4>Member ends past 1 mrad</h4><table class="grid"><tr><th>Group</th><th class="num">ends</th><th class="num">past 1 mrad</th></tr>
      ${Object.keys(hc.member_ends).map((k) => `<tr><td>${k.replace("_", " ")}</td><td class="num">${hc.member_ends[k]}</td><td class="num">${hc.past_1_mrad[k]}</td></tr>`).join("")}</table>
    <div class="note">Model ${esc(r.model.run)} / ${esc(r.model.file)} (epoch ${r.model.epoch_of_weights}); prediction ${fmt(r.seconds.prediction, 1)} s on the processor; ${r.rows} steps of 0.02 s.</div>`;
  if (!window.Plotly) return;
  const stories = sc.story_drift.peak_x.map((_, i) => i + 1);
  const dt = sc.clock_dt * sc.story_drift.time_stride, t = sc.roof_disp_in.x.map((_, i) => i * dt);
  if (o) {
    /* X and Y side by side, each with OpenSees (solid blue) and SeisFrame-LSTM (dashed orange): peak and residual */
    const tr = (x, axis, name, color, dash, show, width, mode) => ({ x, y: stories, xaxis: axis === 1 ? "x" : "x2", yaxis: axis === 1 ? "y" : "y2", name, legendgroup: name,
      showlegend: show, mode, line: { color, dash, width }, marker: { size: 5, color } });
    const traces = [];
    [[1, "x"], [2, "y"]].forEach(([axis, k]) => {
      traces.push(tr(o.story_drift[`peak_${k}`], axis, "OpenSees peak", OPS_COLOR, "solid", axis === 1, 2.4, "lines+markers"),
        tr(sc.story_drift[`peak_${k}`], axis, "SeisFrame-LSTM peak", PRED_COLOR, "dash", axis === 1, 2.4, "lines+markers"),
        tr(o.story_drift[`residual_${k}`].map(Math.abs), axis, "OpenSees residual", OPS_COLOR, "dot", axis === 1, 1.3, "lines"),
        tr(sc.story_drift[`residual_${k}`].map(Math.abs), axis, "SeisFrame-LSTM residual", PRED_COLOR, "dot", axis === 1, 1.3, "lines"));
    });
    Plotly.newPlot("pDrift", traces, layout({ legend: { orientation: "h", y: -0.26 },
      xaxis: { title: "story drift X (%)", domain: [0, 0.46], gridcolor: T().grid, rangemode: "tozero" },
      xaxis2: { title: "story drift Y (%)", domain: [0.54, 1], anchor: "y2", gridcolor: T().grid, rangemode: "tozero" },
      yaxis: { title: "story", dtick: 1, gridcolor: T().grid }, yaxis2: { dtick: 1, anchor: "x2", matches: "y", gridcolor: T().grid } }), PLOT);
    /* roof X above roof Y, sharing the time axis */
    const roof = (y, axis, name, color, dash, show) => ({ x: t, y, xaxis: "x", yaxis: axis === 1 ? "y" : "y2", name, legendgroup: name, showlegend: show, line: { color, dash, width: 1.3 } });
    Plotly.newPlot("pRoof", [roof(o.roof_disp_in.x, 1, "OpenSees", OPS_COLOR, "solid", true), roof(sc.roof_disp_in.x, 1, "SeisFrame-LSTM", PRED_COLOR, "dash", true),
      roof(o.roof_disp_in.y, 2, "OpenSees", OPS_COLOR, "solid", false), roof(sc.roof_disp_in.y, 2, "SeisFrame-LSTM", PRED_COLOR, "dash", false)],
      layout({ legend: { orientation: "h", y: -0.2 }, xaxis: { title: "time (s)", anchor: "y2", gridcolor: T().grid },
        yaxis: { title: "roof X (in)", domain: [0.54, 1], gridcolor: T().grid, zerolinecolor: T().zero },
        yaxis2: { title: "roof Y (in)", domain: [0, 0.46], anchor: "x", gridcolor: T().grid, zerolinecolor: T().zero }, shapes: [timeLine()] }), PLOT);
  } else {
  Plotly.newPlot("pDrift", [
    { x: sc.story_drift.peak_x, y: stories, name: "peak X", mode: "lines+markers", line: { color: "#e8452c", width: 2.5 } },
    { x: sc.story_drift.peak_y, y: stories, name: "peak Y", mode: "lines+markers", line: { color: "#2b59c3", width: 2.5 } },
    { x: sc.story_drift.residual_x.map(Math.abs), y: stories, name: "residual X", mode: "lines", line: { color: "#e8452c", dash: "dot" } },
    { x: sc.story_drift.residual_y.map(Math.abs), y: stories, name: "residual Y", mode: "lines", line: { color: "#2b59c3", dash: "dot" } },
    ...(ref ? [{ x: ref.peak_x, y: stories, name: `peak X, ${ref.edited ? "other edit" : "original"}`, mode: "lines", line: { color: "#e8452c", dash: "dash", width: 1.5 }, opacity: 0.55 },
      { x: ref.peak_y, y: stories, name: `peak Y, ${ref.edited ? "other edit" : "original"}`, mode: "lines", line: { color: "#2b59c3", dash: "dash", width: 1.5 }, opacity: 0.55 }] : [])],
    layout({ xaxis: { title: "story drift (%)", gridcolor: T().grid, rangemode: "tozero" }, yaxis: { title: "story", dtick: 1, gridcolor: T().grid } }), PLOT);
  Plotly.newPlot("pRoof", [{ x: t, y: sc.roof_disp_in.x, name: "X", line: { color: "#e8452c", width: 1.4 } },
    { x: t, y: sc.roof_disp_in.y, name: "Y", line: { color: "#2b59c3", width: 1.4 } }],
    layout({ xaxis: { title: "time (s)", gridcolor: T().grid }, yaxis: { title: "roof displacement (in)", gridcolor: T().grid }, shapes: [timeLine()] }), PLOT);
  }
  if (sc.ground_motion) {
    const g = sc.ground_motion, tg = g.x_g.map((_, i) => i * g.dt * g.stride);
    Plotly.newPlot("pGM", [{ x: tg, y: g.x_g, name: "X", line: { color: "#f59a23", width: 1 } }, { x: tg, y: g.y_g, name: "Y", line: { color: "#2fbf71", width: 1 } }],
      layout({ xaxis: { title: "time (s)", gridcolor: T().grid }, yaxis: { title: "acceleration (g)", gridcolor: T().grid }, shapes: [timeLine()] }), PLOT);
  }
}
function timeLine() {
  const t = S.scene ? S.t : 0;
  return { type: "line", x0: t, x1: t, yref: "paper", y0: 0, y1: 1, line: { color: T().font, width: 1, dash: "dot" } };
}
function moveTimeLines() {
  if (!window.Plotly) return;
  for (const id of ["pRoof", "pGM", "pHM", "pHP"]) { const el = $(id); if (el && el.data) Plotly.relayout(el, { shapes: [timeLine()] }); }
}

/* ------------------------------------------------------------------------------------------------ hinge */
async function selectEnd(k) {
  S.selected = k; update(); renderProps();
  if (!S.run) { selectTab("props"); return; }
  const e = V.ends[k];
  selectTab("hinge");
  $("tab-hinge").innerHTML = `<div class="note">Loading hinge ${k}…</div>`;
  try {
    /* every spring of the end: one for a beam, two for a column (its two bending axes), the governing one first */
    const base = `/api/project/${encodeURIComponent(S.projectId)}/run/${encodeURIComponent(S.runId)}/hinge/`;
    const springs = [e.governing, ...e.springs.filter((s) => s !== e.governing)];
    const all = await Promise.all(springs.map((s) => api(base + s)));
    if (S.selected !== k) return;                     /* another hinge was clicked meanwhile */
    S.hingeAxes = all; S.hinge = all[0];
    renderHinge();
  } catch (err) { $("tab-hinge").innerHTML = `<div class="warnings">${esc(err.message)}</div>`; }
}
function renderHinge() {
  const el = $("tab-hinge"), h = S.hinge;
  prepareLive(h ? S.hingeAxes || [h] : null);
  if (!h || !S.model) { el.innerHTML = `<div class="note">Click a hinge (a coloured ball) or a member in the 3D view.</div>`; return; }
  const mm = S.model.members, k = h.member, e = V.ends[S.selected];
  const axes = S.hingeAxes || [h];
  const others = axes.length > 1 ? `<p>This column end has two bending axes (both drawn in the live plot): ${axes.map((x) =>
    `<button class="link" data-spring="${x.spring}">${x.spring === h.spring ? "<b>" : ""}${esc(x.axis)}${x.spring === h.spring ? "</b>" : ""}</button>`).join(" · ")}</p>` : "";
  const o = h.opensees, opsTag = o ? ' <span class="tag ops">OpenSees</span>' : "";
  const opsRows = o ? `<span>OpenSees peak</span><span>${fmt(o.peak_plastic_mrad, 2)} mrad, residual ${fmt(o.residual_plastic_mrad, 2)} mrad${opsTag}</span>
    <span>Plastic NRMSE</span><span>${pct(o.plastic_nrmse)} of the recorded peak${o.past_1_mrad ? "" : " (recorded peak under 1 mrad: outside the class figures)"}</span>
    <span>R² vs OpenSees</span><span>plastic ${fmt(o.plastic_r2, 3)} · M/My ${fmt(o.moment_r2, 3)} · IMK-replay M/My ${fmt(o.imk_moment_r2, 3)}</span>` : "";
  el.innerHTML = `<h4>${role(k)} · level ${mm.level[k]} · end ${h.end === 1 ? "i" : "j"} · ${h.axis}</h4>
    <div class="kv"><span>Section</span><span>${mm.b_in[k]} × ${mm.h_in[k]} in, f'c ${mm.fc_ksi[k]} ksi</span>
    <span>My + / −</span><span>${fmt(h.my_pos_kip_in, 0)} / ${fmt(h.my_neg_kip_in, 0)} kip-in</span>
    <span>θy + / −</span><span>${fmt(h.theta_y_mrad[0], 2)} / ${fmt(h.theta_y_mrad[1], 2)} mrad</span>
    <span>θp, θpc</span><span>${fmt(h.theta_p_mrad, 1)}, ${fmt(h.theta_pc_mrad, 1)} mrad</span>
    <span>Gravity M / My</span><span>${fmt(h.gravity_moment_ratio, 3)}</span>
    <span>Peak plastic</span><span>${fmt(h.peak_plastic_mrad, 2)} mrad <span class="tag pred">predicted</span></span>
    <span>Residual plastic</span><span>${fmt(h.residual_plastic_mrad, 2)} mrad <span class="tag pred">predicted</span></span>${opsRows}</div>${others}
    <h4>Hysteresis <span class="tag derived">IMK replay of the predicted rotation</span>${opsTag}</h4><div class="plot tall" id="pLoop"></div>
    <h4>Moment ratio history <span class="tag pred">predicted</span>${opsTag}</h4><div class="plot" id="pHM"></div>
    <h4>Plastic rotation history <span class="tag pred">predicted</span>${opsTag}</h4><div class="plot" id="pHP"></div>
    <div class="note">The loop is the predicted total rotation driven through this hinge's installed IMKPeakOriented material; the histories are the model's own outputs.${o ? `
      <span class="key ops"></span>OpenSees: the recorded moment and rotation of this spring in run ${esc(o.run_id)}, as stored (plastic rotation = rotation − M / Ke).` : ""}</div>`;
  el.querySelectorAll("[data-spring]").forEach((b) => b.addEventListener("click", () => {
    S.hinge = axes.find((x) => x.spring === Number(b.dataset.spring)) || S.hinge; renderHinge();
  }));
  if (!window.Plotly) return;
  const t = h.m_pred.map((_, i) => i * h.dt);
  if (o) {
    Plotly.newPlot("pLoop", [{ x: o.p_mrad, y: o.m, mode: "lines", name: "OpenSees", line: { color: OPS_COLOR, width: 1.4 } },
      { x: h.p_imk_mrad, y: h.m_imk, mode: "lines", name: "IMK replay of SeisFrame-LSTM", line: { color: PRED_COLOR, width: 1.4 } }],
      layout({ xaxis: { title: "plastic rotation (mrad)", gridcolor: T().grid, zerolinecolor: T().zero }, yaxis: { title: "M / My", gridcolor: T().grid, zerolinecolor: T().zero } }), PLOT);
    Plotly.newPlot("pHM", [{ x: t, y: o.m, name: "OpenSees", line: { color: OPS_COLOR, width: 1.2 } }, { x: t, y: h.m_pred, name: "SeisFrame-LSTM", line: { color: PRED_COLOR, width: 1.2, dash: "dash" } }],
      layout({ xaxis: { title: "time (s)", gridcolor: T().grid }, yaxis: { title: "M / My", gridcolor: T().grid }, shapes: [timeLine()] }), PLOT);
    Plotly.newPlot("pHP", [{ x: t, y: o.p_mrad, name: "OpenSees", line: { color: OPS_COLOR, width: 1.2 } }, { x: t, y: h.p_pred_mrad, name: "SeisFrame-LSTM", line: { color: PRED_COLOR, width: 1.2, dash: "dash" } }],
      layout({ xaxis: { title: "time (s)", gridcolor: T().grid }, yaxis: { title: "plastic rotation (mrad)", gridcolor: T().grid }, shapes: [timeLine()] }), PLOT);
    return;
  }
  Plotly.newPlot("pLoop", [{ x: h.p_imk_mrad, y: h.m_imk, mode: "lines", name: "IMK", line: { color: "#b3177a", width: 1.6 } }],
    layout({ showlegend: false, xaxis: { title: "plastic rotation (mrad)", gridcolor: T().grid, zerolinecolor: T().zero }, yaxis: { title: "M / My", gridcolor: T().grid, zerolinecolor: T().zero } }), PLOT);
  Plotly.newPlot("pHM", [{ x: t, y: h.m_pred, name: "M / My", line: { color: "#2b59c3", width: 1.2 } }],
    layout({ showlegend: false, xaxis: { title: "time (s)", gridcolor: T().grid }, yaxis: { title: "M / My", gridcolor: T().grid }, shapes: [timeLine()] }), PLOT);
  Plotly.newPlot("pHP", [{ x: t, y: h.p_pred_mrad, name: "plastic", line: { color: "#e8452c", width: 1.2 } }],
    layout({ showlegend: false, xaxis: { title: "time (s)", gridcolor: T().grid }, yaxis: { title: "plastic rotation (mrad)", gridcolor: T().grid }, shapes: [timeLine()] }), PLOT);
}

/* ------------------------------------------------------------------------------------------------ timeline */
function setTime(t, playing) {
  if (!S.scene) return;
  S.t = Math.max(0, Math.min((S.scene.frames - 1) * frameDt(), t));
  $("slider").value = Math.round(S.t / frameDt());
  $("clock").textContent = `t = ${S.t.toFixed(2)} s`;
  update();
  if (!playing || V.linesAt === undefined || Math.abs(S.t - V.linesAt) >= 0.5) { V.linesAt = S.t; moveTimeLines(); }
}
function setFrame(f) { if (S.scene) setTime(f * frameDt()); }
function setPlaying(on) { S.playing = on && !!S.scene; $("play").textContent = S.playing ? "❚❚" : "▶"; V.last = undefined; }

/* ------------------------------------------------------------------------------------------------ simulation strips */
function prepareSimulation() {
  /* first frame each member end passes 1 mrad, the count of such ends per frame, and the strip series */
  const sc = S.scene, n = sc.ends.length, limit = 255 / sc.plastic_scale_mrad, o = sc.opensees;
  const counts = (peak) => {
    const out = new Int32Array(sc.frames);
    for (let f = 0; f < sc.frames; f++) { let c = 0; for (let e = 0; e < n; e++) if (peak[f * n + e] > limit) c++; out[f] = c; }
    return out;
  };
  V.yieldCount = counts(sc._peak); V.yieldCountOps = o ? counts(o._peak) : null;
  const g = sc.ground_motion, dtr = sc.clock_dt * sc.story_drift.time_stride;
  /* the predicted and the OpenSees roof strips share one vertical scale, so their heights compare */
  const roofPeak = peakOf(sc.roof_disp_in.x, sc.roof_disp_in.y, ...(o ? [o.roof_disp_in.x, o.roof_disp_in.y] : []));
  V.strip = {
    end: (sc.frames - 1) * frameDt(),
    acc: g ? { dt: g.dt * g.stride, x: g.x_g, y: g.y_g, peak: peakOf(g.x_g, g.y_g) } : null,
    roof: { dt: dtr, x: sc.roof_disp_in.x, y: sc.roof_disp_in.y, peak: roofPeak },
    opsRoof: o ? { dt: sc.clock_dt, x: o.roof_disp_in.x, y: o.roof_disp_in.y, peak: roofPeak } : null,
  };
}
function peakOf(...lists) { let p = 1e-6; for (const l of lists) for (const v of l) p = Math.max(p, Math.abs(v)); return p; }
function drawStrip(ctx, x, y, w, h, series, label, unit, colors) {
  ctx.fillStyle = T().panel; ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = T().border; ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  ctx.fillStyle = T().font; ctx.font = "600 11px Segoe UI, sans-serif"; ctx.fillText(label, x + 6, y + 13);
  const top = y + 18, mid = top + (h - 22) / 2, half = (h - 24) / 2, end = V.strip.end;
  ctx.strokeStyle = T().mid; ctx.beginPath(); ctx.moveTo(x + 4, mid); ctx.lineTo(x + w - 4, mid); ctx.stroke();
  /* every sample is drawn: within each pixel column the line spans the smallest and largest sample, so no peak is lost */
  [["x", colors[0]], ["y", colors[1]]].forEach(([k, color]) => {
    const values = series[k], span = w - 8; ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.beginPath();
    let column = -1, lo = 0, hi = 0, started = false;
    const flush = () => {
      if (column < 0) return;
      const px = x + 4 + column + 0.5, a = mid - hi / series.peak * half, b = mid - lo / series.peak * half;
      if (!started) { ctx.moveTo(px, a); started = true; } else ctx.lineTo(px, a);
      ctx.lineTo(px, b);
    };
    for (let i = 0; i < values.length; i++) {
      const c = Math.min(span - 1, Math.floor((i * series.dt / end) * span));
      if (c !== column) { flush(); column = c; lo = hi = values[i]; } else { lo = Math.min(lo, values[i]); hi = Math.max(hi, values[i]); }
    }
    flush();
    ctx.stroke();
  });
  const cx = x + 4 + (S.t / end) * (w - 8);
  ctx.strokeStyle = T().font; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(cx, top); ctx.lineTo(cx, y + h - 3); ctx.stroke(); ctx.lineWidth = 1;
  const i = Math.min(series.x.length - 1, Math.round(S.t / series.dt));
  ctx.font = "11px Cascadia Mono, Consolas, monospace"; ctx.textAlign = "right";
  ctx.fillStyle = colors[1]; ctx.fillText(`Y ${series.y[i].toFixed(2)} ${unit}`, x + w - 6, y + 13);
  ctx.fillStyle = colors[0]; ctx.fillText(`X ${series.x[i].toFixed(2)}`, x + w - 86, y + 13);
  ctx.textAlign = "left";
}
function drawHud() {
  const c = $("hud");
  if (!S.scene || !V.strip) { c.hidden = true; return; }
  c.hidden = false;
  const ratio = window.devicePixelRatio || 1, w = 380, opsRoof = V.strip.opsRoof, h = opsRoof ? 278 : 196;
  V.hudH = h;
  if (c.width !== w * ratio || c.height !== h * ratio) { c.width = w * ratio; c.height = h * ratio; c.style.width = `${w}px`; c.style.height = `${h}px`; }
  const ctx = c.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, w, h);
  if (V.strip.acc) drawStrip(ctx, 0, 0, w, 78, V.strip.acc, "Ground acceleration, applied", "g", ["#f59a23", "#2fbf71"]);
  drawStrip(ctx, 0, 82, w, 78, V.strip.roof, "Roof drift, predicted", "in", ["#e8452c", "#2b59c3"]);
  if (opsRoof) drawStrip(ctx, 0, 164, w, 78, opsRoof, "Roof drift, OpenSees (recorded)", "in", ["#e8452c", "#2b59c3"]);
  const bar = h - 32;
  ctx.fillStyle = "rgba(22,32,43,0.86)"; ctx.fillRect(0, bar, w, 32);
  ctx.fillStyle = "#ffffff"; ctx.font = "600 13px Segoe UI, sans-serif";
  ctx.fillText(`t = ${S.t.toFixed(2)} s`, 8, bar + 21);
  if (opsRoof) {
    ctx.font = "11px Segoe UI, sans-serif";
    ctx.fillText(`past 1 mrad: ${V.yieldCount[S.frame]} predicted · ${V.yieldCountOps[S.frame]} OpenSees of ${S.scene.ends.length} ends`, 96, bar + 20);
  } else {
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.fillText(`member ends past 1 mrad: ${V.yieldCount[S.frame]} of ${S.scene.ends.length}`, 120, bar + 21);
  }
}

/* ------------------------------------------------------------------------------------------------ recording */
/* A recording is rendered by its own off-screen renderer at 1920 x 1080 from the view's camera, then the title, the
   strips and the legend are drawn over it; the window's own view is not resized. */
const REC_W = 1920, REC_H = 1080, REC_TEXT = 1.45;
function composite() {
  const r = V.rec, ctx = r.ctx, cam = r.camera;
  cam.position.copy(V.camera.position); cam.quaternion.copy(V.camera.quaternion); cam.up.copy(V.camera.up);
  cam.fov = V.camera.fov; cam.updateProjectionMatrix();
  r.renderer.render(V.scene, cam);
  const grad = ctx.createLinearGradient(0, 0, 0, REC_H);
  grad.addColorStop(0, T().bgTop); grad.addColorStop(1, T().bgBottom);
  ctx.fillStyle = grad; ctx.fillRect(0, 0, REC_W, REC_H);
  ctx.drawImage(r.renderer.domElement, 0, 0);
  const ratio = REC_TEXT, src = { width: REC_W, height: REC_H };
  ctx.save(); ctx.scale(ratio, ratio);
  const mo = S.run.run.motion;
  const lines = [`${describeSource(false)} · ${S.model.design_id}`,
    `${S.motion ? ev(S.motion.row.event) + ", " : ""}${mo.record_x} + ${mo.record_y} × ${Number(mo.scale_x).toFixed(2)}`,
    `${S.groundOn ? "ground and building" : "building"} motion × ${S.dScale} · hinges: ${$("colorBy").selectedOptions[0].text}`];
  ctx.fillStyle = T().panel; ctx.fillRect(10, 10, 600, 62);
  ctx.fillStyle = T().font; ctx.font = "600 14px Segoe UI, sans-serif"; ctx.fillText(lines[0], 18, 30);
  ctx.font = "12px Segoe UI, sans-serif"; ctx.fillText(lines[1], 18, 48); ctx.fillText(lines[2], 18, 64);
  const hud = $("hud"), w = src.width / ratio, h = src.height / ratio;
  const hudH = V.hudH || 196;
  ctx.drawImage(hud, w - 392, h - 12 - hudH, 380, hudH);
  if (V.live && !$("live").hidden) ctx.drawImage($("live"), w - 12 - LIVE_W, 12, LIVE_W, V.live.height);   /* the selected hinge's live loops */
  const stops = S.colorBy === "moment" ? MOMENT_RAMP : PLASTIC_RAMP, lg = ctx.createLinearGradient(18, 0, 238, 0);
  stops.forEach((c, i) => lg.addColorStop(i / (stops.length - 1), c));
  ctx.fillStyle = T().panel; ctx.fillRect(10, h - 58, 246, 48);
  ctx.fillStyle = T().font; ctx.font = "600 11px Segoe UI, sans-serif";
  ctx.fillText(S.colorBy === "moment" ? "|M| / My" : "plastic rotation (mrad)", 18, h - 43);
  ctx.fillStyle = lg; ctx.fillRect(18, h - 37, 220, 10);
  ctx.fillStyle = T().dim; ctx.font = "10px Consolas, monospace";
  const hi = S.colorBy === "moment" ? S.scene.moment_bound : S.scene.plastic_scale_mrad;
  ctx.fillText((S.colorBy === "moment" ? 0 : 1).toFixed(1), 18, h - 15); ctx.fillText(hi.toFixed(1), 214, h - 15);
  ctx.restore();
}
function startRecording() {
  if (!S.scene || V.rec) return;
  const canvas = document.createElement("canvas");
  canvas.width = REC_W; canvas.height = REC_H;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1); renderer.setSize(REC_W, REC_H, false);
  const camera = V.camera.clone(); camera.aspect = REC_W / REC_H; camera.updateProjectionMatrix();
  const type = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((m) => MediaRecorder.isTypeSupported(m));
  const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 20e6 });
  const chunks = [];
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  recorder.onstop = () => { renderer.dispose(); offerRecording(new Blob(chunks, { type: "video/webm" })); };
  V.rec = { canvas, ctx: canvas.getContext("2d"), recorder, renderer, camera };
  composite();
  recorder.start(1000);
  setTime(0); setPlaying(true);
  $("record").textContent = "■ Stop"; $("record").classList.add("rec");
  message(`recording at ${$("speed").value}× until the end of the record; keep this window visible`);
}
function finishRecording() {
  if (!V.rec) return;
  const r = V.rec; V.rec = null;
  setPlaying(false);
  r.recorder.stop();
  $("record").textContent = "● Record"; $("record").classList.remove("rec");
  message("recording finished: save it or discard it");
}
/* A finished recording stays in this window's memory until the user chooses: Save writes ONE MP4 into the run's
   folder, Discard (or closing the dialog) drops it. Nothing is written to disk before Save. */
function offerRecording(blob) {
  const url = URL.createObjectURL(blob), project = S.projectId, run = S.runId;
  const drop = () => { URL.revokeObjectURL(url); closeModal(); message("recording discarded; nothing was saved"); };
  modal("Recording ready: save it?", `<video src="${url}" controls autoplay muted loop style="width:100%;max-height:52vh;background:#16202b;border-radius:6px"></video>
    <div class="note">1920 × 1080, ${(blob.size / 1e6).toFixed(1)} MB as recorded. <b>Nothing has been saved yet.</b> Save keeps one MP4 in this prediction's folder
      (about a third of this size); Discard throws the recording away. The video shows the ${esc(describeSource(false))}; the ground displacement is drawn from the applied record
      (filtered and integrated) and is not a model output.</div>`,
    `<span class="grow">Nothing is written to disk unless you press Save.</span><button id="recDiscard">Discard</button><button class="primary" id="recSave">Save MP4</button>`);
  $("recDiscard").addEventListener("click", drop);
  document.querySelector("#modal header button").onclick = drop;
  $("recSave").addEventListener("click", async () => {
    $("recSave").disabled = $("recDiscard").disabled = true;
    await saveRecording(blob, project, run);
    URL.revokeObjectURL(url);
  });
}
async function saveRecording(blob, project, run) {
  message("saving the recording…");
  const base = `/api/project/${encodeURIComponent(project)}/run/${encodeURIComponent(run)}`;
  try {
    const r = await fetch(`${base}/video`, { method: "POST", body: blob });
    const saved = await r.json();
    if (!r.ok) throw new Error(saved.error || r.statusText);
    const poll = async () => {
      const st = await api(`${base}/video/${saved.mp4}`);
      if (st.mp4_status === "converting") { message("converting the recording to MP4…"); setTimeout(poll, 1500); return; }
      modal("Recording saved", `<div class="kv"><span>Folder</span><span style="word-break:break-all">${esc(saved.folder)}</span>
        <span>File</span><span><a href="${base}/file/${st.kept}" target="_blank">${esc(st.kept)}</a> (${st.size_mb} MB)</span></div>
        ${st.mp4_status === "done" ? "" : `<div class="warnings">${esc(st.mp4_status)}</div>`}`,
        `<button data-act="close">Close</button>`);
      message("");
    };
    poll();
  } catch (err) { message(`the recording was not saved: ${err.message}`, "err"); }
}

/* ------------------------------------------------------------------------------------------------ loading */
function decode(b64) { const s = atob(b64), out = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i); return out; }
async function openProject(projectId, runId) {
  message(`opening ${projectId}…`);
  S.projectId = projectId; S.project = await api(`/api/project/${encodeURIComponent(projectId)}`);
  if (V.rec) finishRecording();
  S.model = S.project.model || null; S.run = S.scene = null; S.runId = null; S.selected = null; S.hinge = null; S.hingeAxes = null;
  V.strip = null; S.t = 0; $("source").disabled = true;
  S.recorded = null;
  if (S.model) { try { S.recorded = await api(`/api/project/${encodeURIComponent(projectId)}/recorded`); } catch (err) { S.recorded = null; } }
  setPlaying(false); $("play").disabled = $("slider").disabled = true;
  S.frame = 0; $("slider").max = 0; $("slider").value = 0; $("clock").textContent = "t = 0.00 s";
  buildScene(); renderTree(); renderProps(); renderResults(); renderHinge();
  if (runId) await openRun(runId);
  else if (S.project.runs.length) await openRun(S.project.runs[S.project.runs.length - 1].run_id);
  message("");
}
async function openRun(runId) {
  message(`loading prediction ${runId}…`);
  const data = await api(`/api/project/${encodeURIComponent(S.projectId)}/run/${encodeURIComponent(runId)}`);
  S.runId = runId; S.run = data; S.scene = data.scene;
  const sc = S.scene, n = sc.ends.length;
  const peakSoFar = (plastic) => {
    const out = new Uint8Array(plastic.length);
    for (let f = 0; f < sc.frames; f++) for (let e = 0; e < n; e++) { const i = f * n + e; out[i] = f ? Math.max(out[i - n], plastic[i]) : plastic[i]; }
    return out;
  };
  sc._plastic = decode(sc.end_plastic); sc._moment = decode(sc.end_moment); sc._peak = peakSoFar(sc._plastic);
  if (sc.opensees) { const o = sc.opensees; o._plastic = decode(o.end_plastic); o._moment = decode(o.end_moment); o._peak = peakSoFar(o._plastic); }
  if (!sc.opensees) S.source = "pred";
  else if (!S.sourceChosen) S.source = "side";
  $("source").disabled = !sc.opensees; $("source").value = S.source;
  prepareSimulation();
  const mo = data.run.motion, row = (S.motions || []).find((x) => x.record_x === mo.record_x && x.record_y === mo.record_y);
  if (row) S.motion = { row, record_x: mo.record_x, record_y: mo.record_y, scale: mo.scale_x, scale_y: mo.scale_y,
    preview: { peak_g: mo.peak_g, duration_sec: (mo.samples - 1) * mo.dt_sec, rows: data.run.rows } };
  S.selected = null; S.hinge = null; S.hingeAxes = null;
  $("slider").max = sc.frames - 1; $("play").disabled = $("slider").disabled = false;
  buildScene(); setFrame(sc.frames - 1);
  renderTree(); renderProps(); renderResults(); renderHinge(); selectTab("results");
  message("");
}

/* ------------------------------------------------------------------------------------------------ jobs */
function watchJob(id, label, done) {
  S.jobs[id] = label;
  const tick = async () => {
    let job;
    try { job = await api(`/api/jobs/${id}`); } catch (err) { $("stJob").textContent = err.message; return; }
    const last = job.events.length ? job.events[job.events.length - 1].text : job.status;
    $("stJob").innerHTML = `<span class="job">● ${esc(label)}: ${esc(last || job.status)}</span>`;
    if (job.status === "done") { delete S.jobs[id]; $("stJob").textContent = `${label}: done in ${job.seconds} s`; done(job.result); }
    else if (job.status === "failed") {
      delete S.jobs[id];
      $("stJob").innerHTML = `<span class="err">${esc(label)} failed</span>`; message("");
      const text = (job.error || "").replace(/^[A-Za-z]*Error: /, "");
      const parts = [...new Set(text.split(/;\s*/).map((s) => s.trim()).filter(Boolean))];
      modal(`${label}: not done`, `<div class="warnings"><b>The ${label.startsWith("predict") ? "prediction" : "structural code"} refused it:</b><ul style="margin:6px 0 0 18px;padding:0">${parts.slice(0, 12).map((p) => `<li>${esc(p)}</li>`).join("")}</ul></div>
        <div class="note">Nothing was changed: the open project is as it was.</div>`, `<button data-act="close">Close</button>`);
    }
    else setTimeout(tick, 700);
  };
  tick();
}

/* ------------------------------------------------------------------------------------------------ modals */
function modal(title, body, foot) { document.querySelector("#modal header button").onclick = null; $("modalTitle").textContent = title; $("modalBody").innerHTML = body; $("modalFoot").innerHTML = foot || ""; $("modal").classList.add("on"); }
function closeModal() { $("modal").classList.remove("on"); }

async function chooseBuilding() {
  if (!S.buildings) S.buildings = await api("/api/buildings");
  const stories = [...new Set(S.buildings.map((b) => b.stories))].sort((a, b) => a - b);
  modal("New project from an accepted design", `
    <div class="note">The model's <b>${S.status.buildings.train}</b> training and <b>${S.status.buildings.validation}</b> validation buildings${S.status.buildings.test ? `, and the <b>${S.status.buildings.test}</b> held-out test buildings (never seen in training or used to choose the model; scored once, then opened here)` : ". The held-out test buildings are not listed"}.
      Building one runs the structural code on this computer: saved design → OpenSees model → gravity → modes (about 1 s to 1 min).</div>
    <div class="filters"><input id="fText" placeholder="search design id"> <select id="fSplit"><option value="">all splits</option><option>train</option><option>validation</option>${S.status.buildings.test ? "<option>test</option>" : ""}</select>
      <select id="fStories"><option value="">any stories</option>${stories.map((s) => `<option>${s}</option>`).join("")}</select>
      <select id="fSite"><option value="">any site</option><option value="0.4">SDS 0.40</option><option value="0.75">SDS 0.75</option><option value="1">SDS 1.00</option></select>
      <span id="fCount"></span></div>
    <div class="table-wrap"><table class="grid" id="bTable"></table></div>`,
    `<span class="grow" id="bPick">Select a building.</span><button data-act="close">Cancel</button><button class="primary" id="bBuild" disabled>Build and open</button>`);
  let pick = null;
  const draw = () => {
    const text = $("fText").value.trim(), split = $("fSplit").value, st = $("fStories").value, site = $("fSite").value;
    const rows = S.buildings.filter((b) => (!text || b.design_id.includes(text)) && (!split || b.split === split) && (!st || b.stories === Number(st)) && (!site || b.sds === Number(site)));
    $("fCount").textContent = `${rows.length} buildings`;
    $("bTable").innerHTML = `<tr><th>Design</th><th>Split</th><th class="num">Bays</th><th class="num">Stories</th><th class="num">Story h (ft)</th><th class="num">Bay X × Y (ft)</th><th class="num">SDS / SD1</th><th class="num">Hinges</th><th class="num">Recorded runs</th></tr>` +
      rows.map((b) => `<tr data-id="${b.design_id}" class="${pick === b.design_id ? "sel" : ""}"><td>${b.design_id}</td><td><span class="tag ${b.split}">${b.split}</span></td><td class="num">${b.bays_x}×${b.bays_y}</td><td class="num">${b.stories}</td><td class="num">${fmt(b.story_height_ft, 1)}</td><td class="num">${fmt(b.bay_x_ft, 1)} × ${fmt(b.bay_y_ft, 1)}</td><td class="num">${fmt(b.sds, 2)} / ${fmt(b.sd1, 2)}</td><td class="num">${b.springs}</td><td class="num">${b.runs.length}</td></tr>`).join("");
  };
  draw();
  ["fText", "fSplit", "fStories", "fSite"].forEach((id) => $(id).addEventListener("input", draw));
  $("bTable").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-id]"); if (!tr) return;
    pick = tr.dataset.id; draw();
    const b = S.buildings.find((x) => x.design_id === pick);
    $("bPick").textContent = `${pick}: ${b.bays_x}×${b.bays_y} bays, ${b.stories} stories, ${b.springs} hinges; recorded under ${[...new Set(b.runs.map((r) => ev(r.event)))].join(", ")}`;
    $("bBuild").disabled = false;
  });
  $("bBuild").addEventListener("click", async () => {
    try {
      const { job } = await api("/api/build", { design_id: pick });
      closeModal(); message(`building ${pick}…`);
      watchJob(job, `build ${pick}`, (result) => { S.motion = null; openProject(result.project); });
    } catch (err) { message(err.message, "err"); }
  });
}

async function chooseProject() {
  const list = await api("/api/projects");
  modal("Open project", `<div class="table-wrap"><table class="grid" id="pTable"><tr><th>Project</th><th>Building</th><th>Split</th><th>Edits</th><th>Created</th><th class="num">Predictions</th></tr>
    ${list.filter((p) => p.built).reverse().map((p) => `<tr data-id="${esc(p.project_id)}"><td>${esc(p.project_id)}</td><td>${esc(p.base_design_id || p.design_id)}</td><td><span class="tag ${p.split}">${p.split}</span></td>
      <td>${p.edits && Object.keys(p.edits).length ? `<span class="tag edited">edited</span> ${esc(editsText(p.edits).join("; "))}` : ""}</td><td>${esc(p.created)}</td><td class="num">${p.runs.length}</td></tr>`).join("")}</table></div>`,
    `<button data-act="close">Close</button>`);
  $("pTable").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-id]"); if (tr) { closeModal(); S.motion = null; openProject(tr.dataset.id); } });
}

async function chooseMotion() {
  if (!S.motions) S.motions = await api("/api/motions");
  const lim = S.ranges ? S.ranges.motion : null;
  modal("Ground motion: record pair and scale", `
    <div class="note">Record pairs of the model's own training and validation runs; the test buildings were run under the validation earthquakes, which training never saw. X and Y are the building's axes.
      ${lim ? `Training motions: peak ground acceleration ${fmt(lim.pga_g[0], 2)}–${fmt(lim.pga_g[1], 2)} g, scale factors ${fmt(lim.scale[0], 2)}–${fmt(lim.scale[1], 2)}.` : ""}</div>
    ${S.recorded && S.recorded.cases.length ? `<h4 style="margin:8px 0 4px">Recorded OpenSees cases of this building <span class="tag ops">OpenSees</span></h4>
      <div class="note">Choose one to run SeisFrame-LSTM under the same two records and exact scale factors as a stored OpenSees run of ${esc(S.recorded.design_id)}; the prediction is then shown beside it.</div>
      <div class="table-wrap" style="max-height:18vh"><table class="grid" id="mRec"><tr><th>Run</th><th>Earthquake</th><th>Intensity</th><th class="num">Scale X / Y</th><th class="num">Length (s)</th><th>Split</th></tr>
        ${S.recorded.cases.map((c, i) => `<tr data-c="${i}"><td>${esc(c.run_id)}</td><td>${esc(ev(c.event))}</td><td>${esc(c.intensity || "")}</td><td class="num">${fmt(c.scale_x, 4)} / ${fmt(c.scale_y, 4)}</td><td class="num">${fmt(c.duration_sec, 1)}</td><td><span class="tag ${c.split}">${c.split}</span></td></tr>`).join("")}</table></div>
      <h4 style="margin:8px 0 4px">All record pairs</h4>`
      : S.recorded && S.recorded.reason ? `<div class="note"><span class="tag ops">OpenSees</span> no recorded cases: ${esc(S.recorded.reason)}.</div>` : ""}
    <div class="table-wrap" style="max-height:30vh"><table class="grid" id="mTable"><tr><th>Earthquake</th><th class="num">Year</th><th class="num">M</th><th class="num">Rrup (km)</th><th>Station</th><th class="num">dt (s)</th><th>Split</th><th class="num">Scales used</th><th class="num">Runs</th></tr>
      ${S.motions.map((m, i) => `<tr data-i="${i}"><td>${esc(ev(m.event))}</td><td class="num">${m.event_year || ""}</td><td class="num">${m.magnitude ?? ""}</td><td class="num">${fmt(m.rrup_km, 1)}</td><td>${esc(m.station || "")}</td><td class="num">${m.dt_sec}</td><td><span class="tag ${m.split.split(" ")[0]}">${m.split}</span></td><td class="num">${fmt(m.scale_range[0], 2)}–${fmt(m.scale_range[1], 2)}</td><td class="num">${m.runs}</td></tr>`).join("")}</table></div>
    <div class="scale-row"><b id="mName">Select a record pair.</b><label>scale X <input id="mSX" type="number" step="0.05" min="0.05" value="1"></label>
      <label>scale Y <input id="mSY" type="number" step="0.05" min="0.05" value="1"></label><label><input id="mSame" type="checkbox" checked> same for both</label>
      <span id="mInfo"></span></div>
    <div id="mWarn"></div>
    <div class="two"><div class="plot" id="pPrevA"></div><div class="plot" id="pPrevS"></div></div>`,
    `<span class="grow">The motion is applied as recorded, both components scaled; the model sees it on its 0.02 s clock.</span><button data-act="close">Cancel</button><button class="primary" id="mUse" disabled>Use this motion</button>`);
  let pick = null, preview = null, timer = null;
  const load = async () => {
    if (!pick) return;
    const sx = Number($("mSX").value), sy = $("mSame").checked ? sx : Number($("mSY").value);
    if ($("mSame").checked) $("mSY").value = sx;
    $("mInfo").textContent = "loading…";
    try {
      preview = await api(`/api/motion?record_x=${encodeURIComponent(pick.record_x)}&record_y=${encodeURIComponent(pick.record_y)}&scale=${sx}&scale_y=${sy}`);
    } catch (err) { $("mInfo").textContent = err.message; return; }
    const rc = recordedCaseOf({ record_x: pick.record_x, record_y: pick.record_y, scale: preview.scale_x, scale_y: preview.scale_y });
    $("mInfo").textContent = `PGA X ${fmt(preview.peak_g[0], 3)} g, Y ${fmt(preview.peak_g[1], 3)} g · ${fmt(preview.duration_sec, 1)} s (${preview.rows} steps of 0.02 s)${rc ? ` · OpenSees run ${rc.run_id} on file` : ""}`;
    $("mWarn").innerHTML = preview.warnings.length ? `<div class="warnings"><b>Outside the training motions:</b> ${preview.warnings.map((w) => `${esc(w.item)} ${fmt(w.value, 3)} (training ${fmt(w.range[0], 3)}–${fmt(w.range[1], 3)})`).join("; ")}</div>` : "";
    $("mUse").disabled = false;
    if (!window.Plotly) return;
    const t = preview.x_g.map((_, i) => i * preview.dt * preview.stride);
    Plotly.newPlot("pPrevA", [{ x: t, y: preview.x_g, name: "X", line: { color: "#f59a23", width: 1 } }, { x: t, y: preview.y_g, name: "Y", line: { color: "#2fbf71", width: 1 } }],
      layout({ title: { text: "acceleration (g)", font: { size: 12 } }, xaxis: { title: "time (s)", gridcolor: T().grid } }), PLOT);
    const T1 = S.model ? S.model.modes.period_sec.slice(0, 2) : [];
    Plotly.newPlot("pPrevS", [{ x: preview.periods, y: preview.sa_x_g, name: "Sa X", line: { color: "#f59a23", width: 2 } }, { x: preview.periods, y: preview.sa_y_g, name: "Sa Y", line: { color: "#2fbf71", width: 2 } }],
      layout({ title: { text: "5 % damped spectra (g); dotted: the building's first two periods", font: { size: 12 } }, xaxis: { title: "period (s)", type: "log", gridcolor: T().grid },
        shapes: T1.map((p) => ({ type: "line", x0: p, x1: p, yref: "paper", y0: 0, y1: 1, line: { color: T().dim, dash: "dot" } })) }), PLOT);
  };
  const later = () => { clearTimeout(timer); timer = setTimeout(load, 350); };
  $("mTable").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-i]"); if (!tr) return;
    $("mTable").querySelectorAll("tr").forEach((x) => x.classList.toggle("sel", x === tr));
    pick = S.motions[Number(tr.dataset.i)];
    $("mName").textContent = `${ev(pick.event)}, ${pick.station || ""}`;
    $("mSX").value = $("mSY").value = fmt(pick.scale_median, 3);
    load();
  });
  if ($("mRec")) $("mRec").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-c]"); if (!tr) return;
    const c = S.recorded.cases[Number(tr.dataset.c)];
    const i = S.motions.findIndex((m) => m.record_x === c.record_x && m.record_y === c.record_y);
    if (i < 0) { $("mInfo").textContent = "this record pair is not in the motion catalog"; return; }
    $("mRec").querySelectorAll("tr").forEach((x) => x.classList.toggle("sel", x === tr));
    $("mTable").querySelectorAll("tr").forEach((x) => x.classList.toggle("sel", x.dataset.i === String(i)));
    pick = S.motions[i];
    $("mName").textContent = `${ev(pick.event)}, ${pick.station || ""}`;
    $("mSame").checked = c.scale_x === c.scale_y;
    $("mSX").value = String(c.scale_x); $("mSY").value = String(c.scale_y);      /* the stored scale factors, exactly */
    load();
  });
  ["mSX", "mSY"].forEach((id) => $(id).addEventListener("input", later));
  $("mSame").addEventListener("change", later);
  $("mUse").addEventListener("click", () => {
    S.motion = { row: pick, record_x: pick.record_x, record_y: pick.record_y, scale: preview.scale_x, scale_y: preview.scale_y, preview };
    closeModal(); renderTree();
  });
}

/* ------------------------------------------------------------------------------------------------ assign */
const TIE_LABEL = { sfrs_column: "frame columns", sfrs_beam: "frame beams", gravity_column: "gravity columns", gravity_beam: "gravity beams" };
const ROLE_OF = { sfrs_column: "frame_column", sfrs_beam: "frame_beam", gravity_column: "gravity_column", gravity_beam: "gravity_beam" };
const FIELDS = [["b_in", "b (in)", 0.5], ["h_in", "h (in)", 0.5], ["fc_ksi", "f'c (ksi)", 0.5], ["bar_size", "bar #", 1], ["top_bars", "top", 1],
  ["bot_bars", "bottom", 1], ["side_bars", "side", 1], ["stirrup_bar_size", "tie #", 1], ["stirrup_legs", "legs", 1], ["stirrup_spacing_in", "s (in)", 0.5]];
const RANGE_FIELD = { stirrup_bar_size: "tie_bar_size", stirrup_legs: "tie_legs", stirrup_spacing_in: "tie_spacing_in" };
function tieKind(tie) { return tie.split("__").slice(1).join("__"); }

function tieTableHtml(ties) {
  const rg = (S.ranges && S.ranges.members) || {};
  let lastBand = null;
  const rows = ties.map((t) => {
    const kind = tieKind(t.tie), role = ROLE_OF[kind], d = t.design;
    const band = t.band !== lastBand ? `<tr class="band"><td colspan="15">stories ${t.stories[0]}–${t.stories[t.stories.length - 1]} (band ${esc(t.band)})</td></tr>` : "";
    lastBand = t.band;
    const cells = FIELDS.map(([f, , step]) => {
      const span = (rg[role] || {})[RANGE_FIELD[f] || f];
      const hint = span ? `training ${fmt(span.min, f === "fc_ksi" ? 1 : 0)}–${fmt(span.max, f === "fc_ksi" ? 1 : 0)}` : "";
      return `<td><input type="number" step="${step}" data-tie="${esc(t.tie)}" data-field="${f}" data-was="${d[f]}" value="${d[f]}"
        ${span ? `data-min="${span.min}" data-max="${span.max}"` : ""} title="${hint}"></td>`;
    }).join("");
    const legs = d.stirrup_legs_by_direction;
    const legCells = t.kind === "column" && legs
      ? `<td><input type="number" step="1" data-tie="${esc(t.tie)}" data-field="legs_b" data-was="${legs.across_b_face}" value="${legs.across_b_face}" style="width:40px">
         <input type="number" step="1" data-tie="${esc(t.tie)}" data-field="legs_h" data-was="${legs.across_h_face}" value="${legs.across_h_face}" style="width:40px"></td>` : "<td></td>";
    return `${band}<tr><td><b>${TIE_LABEL[kind] || kind}</b></td><td class="num">${t.members}</td>${cells}${legCells}</tr>`;
  }).join("");
  return `<div class="legend-inline"><span><i style="background:#dcecfb;border:1px solid #2ea3f2"></i>changed</span><span><i style="border:2px solid #e0861a"></i>outside the training buildings (hover for the range)</span></div>
    <div class="table-wrap" style="max-height:44vh"><table class="grid assign" id="aTable"><tr><th>Tie</th><th class="num">members</th>${FIELDS.map(([, l]) => `<th class="num">${l}</th>`).join("")}<th>hoop legs b / h face</th></tr>${rows}</table></div>`;
}
/* Wires the tie table in the page: marks changed and out-of-range cells, keeps one beam f'c per band, and reads
   the values back as edits (changed fields only) or as full designs. */
function wireTieTable(onMark) {
  const inputs = [...document.querySelectorAll("#aTable input")];
  const mark = () => {
    let n = 0;
    for (const el of inputs) {
      const changed = Number(el.value) !== Number(el.dataset.was);
      el.classList.toggle("changed", changed); n += changed;
      const lo = el.dataset.min, hi = el.dataset.max, v = Number(el.value);
      el.classList.toggle("outside", lo !== undefined && (v < Number(lo) - 1e-9 || v > Number(hi) + 1e-9));
    }
    if (onMark) onMark(n);
  };
  for (const el of inputs) el.addEventListener("input", () => {
    if (el.dataset.field === "fc_ksi" && tieKind(el.dataset.tie).endsWith("beam")) {          /* one beam grade per band */
      const band = el.dataset.tie.split("__")[0];
      inputs.filter((x) => x !== el && x.dataset.field === "fc_ksi" && x.dataset.tie.startsWith(band + "__") && tieKind(x.dataset.tie).endsWith("beam"))
        .forEach((x) => { x.value = el.value; });
    }
    mark();
  });
  const read = (onlyChanged) => {
    const out = {};
    for (const el of inputs) {
      if (onlyChanged && Number(el.value) === Number(el.dataset.was)) continue;
      const tie = el.dataset.tie, f = el.dataset.field;
      out[tie] = out[tie] || {};
      if (f === "legs_b" || f === "legs_h") {
        const b = inputs.find((x) => x.dataset.tie === tie && x.dataset.field === "legs_b"), h = inputs.find((x) => x.dataset.tie === tie && x.dataset.field === "legs_h");
        out[tie].stirrup_legs_by_direction = [Number(b.value), Number(h.value)];
      } else out[tie][f] = Number(el.value);
    }
    return out;
  };
  mark();
  return { mark, reset: () => { inputs.forEach((el) => { el.value = el.dataset.was; }); mark(); }, edits: () => read(true), full: () => read(false) };
}

function chooseAssign() {
  if (!S.project || !S.project.ties) return;
  const edited = S.project.project.edits && Object.keys(S.project.project.edits).length, typed = !!S.project.project.spec;
  modal("Assign: sections and reinforcement by band and system", `
    <div class="note">One design per three-story band and system tie, as in the training buildings. ${edited ? `This project is already an edit of <b>${esc(S.project.project.base_design_id)}</b>; new edits add to it.` : ""}
      ${typed ? "This is a typed building: applying builds it again with these sections, slab stage included." : ""}
      Applying builds a <b>new project</b>; the open one is kept. The structural code re-checks the values (no upward section growth, columns at most 36 in) and solves the floor transfer again when beam or column sections change.
      All beams of a band keep one f'c. An edited design is <b>not checked against ACI 318 or ASCE 7</b>; the model's training buildings all passed those checks.</div>
    ${tieTableHtml(S.project.ties)}`,
    `<span class="grow" id="aCount">No change.</span><button data-act="close">Cancel</button><button id="aReset">Reset</button><button class="primary" id="aApply" disabled>Apply and rebuild</button>`);
  const table = wireTieTable((n) => { $("aCount").textContent = n ? `${n} value${n > 1 ? "s" : ""} changed` : "No change."; $("aApply").disabled = !n; });
  $("aReset").addEventListener("click", table.reset);
  $("aApply").addEventListener("click", async () => {
    const edits = table.edits();
    try {
      const { job } = await api("/api/edit", { project_id: S.projectId, edits });
      closeModal(); message("rebuilding the edited building…");
      watchJob(job, "rebuild with edits", (result) => openProject(result.project));
    } catch (err) { $("aCount").innerHTML = `<span style="color:#d23a3a">${esc(err.message)}</span>`; }
  });
}

/* ------------------------------------------------------------------------------------------------ define: new grid */
async function chooseNewBuilding() {
  const sites = [["sdc_c", 0.40, 0.19], ["sdc_d_low", 0.75, 0.38], ["sdc_d_high", 1.00, 0.60], ["sdc_e", 1.25, 0.75], ["sdc_e_near", 1.50, 0.90]];
  const trained = new Set(((S.ranges && S.ranges.sites) || []).map((s) => `${s.sds}|${s.sd1}`));
  const g = (S.ranges && S.ranges.geometry) || {};
  const field = (id, label, value, step, key) => `<label>${label} <input id="${id}" type="number" step="${step}" value="${value}" style="width:70px"
      title="${g[key] ? `training ${g[key].min}–${g[key].max}` : ""}"></label>`;
  modal("Define: new building on a grid", `
    <div class="note">A regular grid with one bay length per direction and one story height: perimeter special moment frames, interior gravity frames, rigid floors, as in the training buildings.
      Sections start from the <b>nearest training building with the same number of stories</b> (same three-story bands); change them below.
      Building it runs the generator's own setup and slab stage (slab thickness, floor transfer, slab bars) and then the OpenSees model, gravity and modes: about half a minute to several minutes.
      The sections are <b>not checked against ACI 318 or ASCE 7</b>.</div>
    <div class="scale-row">${field("nBx", "bays X", 4, 1, "bays_x")}${field("nBy", "bays Y", 3, 1, "bays_y")}${field("nSt", "stories", 5, 1, "stories")}
      ${field("nH", "story height (ft)", 14, 0.5, "story_height_ft")}${field("nLx", "bay X (ft)", 29.5, 0.5, "bay_x_ft")}${field("nLy", "bay Y (ft)", 21.5, 0.5, "bay_y_ft")}
      <label>site <select id="nSite">${sites.map(([l, s, d]) => `<option value="${l}">${l}: SDS ${s}, SD1 ${d}${trained.has(`${s}|${d}`) ? "" : " (not in training)"}</option>`).join("")}</select></label></div>
    <div id="nInfo" class="note">Looking up the nearest training building…</div><div id="nWarn"></div><div id="nTies"></div>`,
    `<span class="grow" id="nCount"></span><button data-act="close">Cancel</button><button class="primary" id="nBuild" disabled>Build</button>`);
  let found = null, table = null, timer = null;
  const spec = () => ({ bays_x: $("nBx").value, bays_y: $("nBy").value, stories: $("nSt").value, story_height_ft: $("nH").value,
    bay_x_ft: $("nLx").value, bay_y_ft: $("nLy").value, site: $("nSite").value });
  const lookup = async () => {
    $("nBuild").disabled = true;
    try {
      found = await api(`/api/nearest?${new URLSearchParams(spec())}`);
    } catch (err) { $("nInfo").innerHTML = `<span style="color:#d23a3a">${esc(err.message)}</span>`; $("nTies").innerHTML = ""; return; }
    const t = found.template_row;
    $("nInfo").innerHTML = `Sections start from <b>${esc(t.design_id)}</b>: ${t.bays_x}×${t.bays_y} bays of ${fmt(t.bay_x_ft, 1)} × ${fmt(t.bay_y_ft, 1)} ft, ${t.stories} stories of ${fmt(t.story_height_ft, 1)} ft, SDS ${t.sds}
      (the nearest training building with ${t.stories} stories).`;
    $("nWarn").innerHTML = found.warnings.length ? `<div class="warnings"><b>Outside the training buildings:</b> ${found.warnings.map((w) =>
      `${esc(w.item)} ${esc(JSON.stringify(w.value))} (training ${esc(JSON.stringify(w.range))})`).join("; ")}</div>` : `<div class="ok">Geometry and site inside the ranges of the training buildings.</div>`;
    $("nTies").innerHTML = tieTableHtml(found.ties);
    table = wireTieTable((n) => { $("nCount").textContent = n ? `${n} section value${n > 1 ? "s" : ""} changed from ${found.template}` : `sections of ${found.template}`; });
    $("nBuild").disabled = false;
  };
  const later = () => { clearTimeout(timer); timer = setTimeout(lookup, 400); };
  ["nBx", "nBy", "nSt", "nH", "nLx", "nLy", "nSite"].forEach((id) => $(id).addEventListener("input", later));
  $("nBuild").addEventListener("click", async () => {
    try {
      const { job } = await api("/api/new", { spec: found.spec, template: found.template, ties: table.full() });
      closeModal(); message("building the typed building…"); S.motion = S.motion || null;
      watchJob(job, "build typed building", (result) => openProject(result.project));
    } catch (err) { $("nCount").innerHTML = `<span style="color:#d23a3a">${esc(err.message)}</span>`; }
  });
  lookup();
}
function editsText(edits) {
  return Object.entries(edits || {}).map(([tie, f]) => `${tie.split("__")[0]} ${TIE_LABEL[tieKind(tie)] || tie}: ${Object.entries(f).map(([k, v]) =>
    `${k.replace("_in", "").replace("_ksi", "").replace("stirrup_", "tie ")} ${typeof v === "object" ? `${v.across_b_face}/${v.across_h_face}` : v}`).join(", ")}`);
}

async function runPrediction() {
  if (!S.projectId || !S.motion) return;
  const mo = S.motion;
  try {
    const { job } = await api("/api/predict", { project_id: S.projectId, record_x: mo.record_x, record_y: mo.record_y, scale: mo.scale, scale_y: mo.scale_y });
    message("predicting…");
    watchJob(job, `predict ${mo.record_x}`, async (result) => { S.project = await api(`/api/project/${encodeURIComponent(S.projectId)}`); await openRun(result.run); });
  } catch (err) { message(err.message, "err"); }
}

/* Measured accuracy of the checkpoints the program has been used with, by run folder name (plastic rotation NRMSE =
   RMSE of the history over the hinge's largest recorded value, hinges past 1 mrad in OpenSees). Final model: 315
   validation records and the 319 records of the 64 held-out test buildings, scored once (research/test_scoring_20261129,
   research/split_metrics_20261128). */
const KNOWN_ACCURACY = {
  gru_seed1_e500_wd03_story025: `Known accuracy of the final model (epoch 498), on the validation records / on the 64 held-out test buildings:
      plastic rotation NRMSE median 9.6 % / 9.5 % for frame beams and 13.1 % / 12.4 % for frame columns past 1 mrad; moment R&sup2; of frame beams 0.96 / 0.94;
      the governing story drift is typically off by about 5 %. Residual rotations are under-predicted (median predicted / OpenSees 0.90 for frame beams and 0.77 for frame column bases, validation).`,
  gru_seed1_e100_wd03_full: `Known accuracy on the validation records (epoch 93): plastic rotation NRMSE median 12.5 % for frame beams and 16.2 % for frame columns past 1 mrad;
      residual rotations are under-predicted; the governing story matches about half the time.`,
};

function about(kind) {
  if (kind === "results") {
    const known = KNOWN_ACCURACY[S.status && S.status.run] || "No measured accuracy is on file for this checkpoint.";
    modal("What the surrogate gives", `${labelsBlock()}<div class="note">SeisFrame-LSTM was trained on OpenSees response histories of perimeter special moment frames with interior gravity frames
      (rigid diaphragms, IMKPeakOriented member-end hinges, rigid joints). It predicts the moment and plastic rotation of every member-end hinge and the floor displacements.
      It does not predict forces that the hinge springs do not carry (axial and shear forces, base shear, joint shear), and the analysis model it learned has no shear or joint failure.
      ${known}</div>`, `<button data-act="close">Close</button>`);
    return;
  }
  const s = S.status;
  modal("Model in use", `<div class="kv"><span>Checkpoint</span><span>${esc(s.checkpoint)}</span><span>Run</span><span>${esc(s.run)} / ${esc(s.file)}</span>
    <span>Inventory</span><span>${esc(s.inventory)} (${esc(s.inventory_sha256.slice(0, 12))})</span><span>Buildings</span><span>${s.buildings.train} training, ${s.buildings.validation} validation${s.buildings.test ? `, ${s.buildings.test} held-out test` : ""}</span>${s.test_inventory ? `<span>Test inventory</span><span>${esc(s.test_inventory)} (${esc(s.test_inventory_sha256.slice(0, 12))})</span>` : ""}
    <span>Ranges</span><span>${esc(s.ranges_basis)}</span><span>Threads</span><span>${s.threads} (processor only, below-normal priority)</span></div>
    <div class="note">Another checkpoint (for example the epoch-93 full-set model) is used by starting the program with <code>--checkpoint PATH</code>; its config.json must name its inventory.</div>`,
    `<button data-act="close">Close</button>`);
}

/* ------------------------------------------------------------------------------------------------ wiring */
function selectTab(name) {
  document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.id === `tab-${name}`));
  if (window.Plotly) document.querySelectorAll(`#tab-${name} .js-plotly-plot`).forEach((p) => Plotly.Plots.resize(p));
}
function act(name) {
  document.querySelectorAll(".menu-item.open").forEach((m) => m.classList.remove("open"));
  const actions = {
    new: chooseBuilding, projects: chooseProject, motion: () => S.model && chooseMotion(), run: runPrediction, close: closeModal,
    assign: chooseAssign, "new-grid": chooseNewBuilding, theme: () => applyTheme(THEME === "dark" ? "light" : "dark"),
    "toggle-left": () => togglePanel("left"), "toggle-right": () => togglePanel("right"),
    groups: () => { selectTab("props"); const g = $("groups"); if (g) g.scrollIntoView(); },
    "color-peak": () => setColor("peak"), "color-now": () => setColor("now"), "color-moment": () => setColor("moment"),
    "source-pred": () => setSource("pred", true), "source-ops": () => setSource("ops", true), "source-side": () => setSource("side", true),
    "tab-results": () => selectTab("results"), "tab-hinge": () => selectTab("hinge"),
    "about-results": () => about("results"), "about-model": () => about("model"),
  };
  const f = actions[name]; if (f) Promise.resolve(f()).catch((err) => message(err.message, "err"));
}
function setColor(kind) { S.colorBy = kind; $("colorBy").value = kind; update(); }
function setSource(kind, chosen) {
  if (kind !== "pred" && !ops()) { message("no recorded OpenSees run for this prediction: choose a recorded case in the ground-motion dialog", "err"); kind = "pred"; }
  if (chosen) S.sourceChosen = true;
  S.source = kind; $("source").value = kind; update();
}

document.addEventListener("click", (e) => {
  const item = e.target.closest(".menu-item > button");
  if (item) { const m = item.parentElement, open = m.classList.contains("open"); document.querySelectorAll(".menu-item.open").forEach((x) => x.classList.remove("open")); if (!open) m.classList.add("open"); return; }
  if (!e.target.closest(".menu-item")) document.querySelectorAll(".menu-item.open").forEach((x) => x.classList.remove("open"));
  const a = e.target.closest("[data-act]"); if (a && !a.disabled) { act(a.dataset.act); return; }
  const v = e.target.closest("[data-view]"); if (v) { setView(v.dataset.view); return; }
  const t = e.target.closest("[data-tab]"); if (t) { selectTab(t.dataset.tab); return; }
  const r = e.target.closest("[data-run]"); if (r) { openRun(r.dataset.run).catch((err) => message(err.message, "err")); return; }
  const end = e.target.closest("[data-end]"); if (end) selectEnd(Number(end.dataset.end));
});
document.addEventListener("mouseover", (e) => {
  const item = e.target.closest(".menu-item > button");
  if (item && document.querySelector(".menu-item.open") && !item.parentElement.classList.contains("open")) {
    document.querySelectorAll(".menu-item.open").forEach((x) => x.classList.remove("open")); item.parentElement.classList.add("open");
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeModal();
  if (e.key === " " && S.scene && !e.target.closest("input,select,textarea")) { e.preventDefault(); setPlaying(!S.playing); }
  if ((e.key === "[" || e.key === "]") && !e.target.closest("input,select,textarea") && !$("modal").classList.contains("on")) {
    togglePanel(e.key === "[" ? "left" : "right");
  }
});
$("colorBy").addEventListener("change", (e) => { S.colorBy = e.target.value; update(); });
$("source").addEventListener("change", (e) => setSource(e.target.value, true));
$("dScale").addEventListener("change", (e) => { S.dScale = Number(e.target.value); update(); });
$("tGravity").addEventListener("click", (e) => { S.gravity = !S.gravity; e.currentTarget.classList.toggle("on", S.gravity); update(); });
$("tSlabs").addEventListener("click", (e) => { S.slabs = !S.slabs; e.currentTarget.classList.toggle("on", S.slabs); update(); });
$("play").addEventListener("click", () => setPlaying(!S.playing));
$("record").addEventListener("click", () => (V.rec ? finishRecording() : startRecording()));
$("tGround").addEventListener("click", (e) => { S.groundOn = !S.groundOn; e.currentTarget.classList.toggle("on", S.groundOn); update(); });
$("slider").addEventListener("input", (e) => { setPlaying(false); setFrame(Number(e.target.value)); });

async function start() {
  if (!window.THREE) { $("empty").innerHTML = `<div class="big">The 3D library did not load</div><div>three.js and Plotly are loaded from public CDNs; this computer needs internet access.</div>`; return; }
  let saved = null;
  try { saved = localStorage.getItem("seisframe-theme"); } catch (err) { saved = null; }
  applyTheme(saved || "light");
  let panels = null;
  try { panels = JSON.parse(localStorage.getItem("seisframe-panels") || "null"); } catch (err) { panels = null; }
  setPanels(!panels || panels.left !== false, !panels || panels.right !== false);
  init3D();
  renderTree(); renderProps(); renderResults(); renderHinge();
  try {
    S.status = await api("/api/status");
    $("modelBadge").innerHTML = `model <b>${esc(S.status.run)}</b> · ${esc(S.status.file)}`;
    $("stModel").textContent = `${S.status.buildings.train} training + ${S.status.buildings.validation} validation${S.status.buildings.test ? ` + ${S.status.buildings.test} test` : ""} buildings · ${S.status.threads} threads`;
    [S.ranges, S.motions] = await Promise.all([api("/api/ranges"), api("/api/motions")]);
    const list = (await api("/api/projects")).filter((p) => p.built);
    if (list.length) { const last = list[list.length - 1]; await openProject(last.project_id); }
  } catch (err) { message(err.message, "err"); }
}
start();
