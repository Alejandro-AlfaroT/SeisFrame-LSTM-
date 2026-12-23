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
  light: { plotBg: "rgba(0,0,0,0)", grid: "#d3dad5", zero: "#8d9ca1", dash: "#a9b5b5", font: "#0b2545", dim: "#50616d",
    panel: "#f3f5f1", border: "#c3ccc7", bgTop: "#eff2ee", bgBottom: "#c3ccc7", floor: "#a9b3ae", floorDot: "#76857f", floorSide: 0x8d9a95,
    slab: 0xa8b8bb, slabOpacity: 0.2, mark: "#0b2545", frame: "#ffffff", gravity: "#bcc7c7", edge: "#2d4562", edgeGravity: "#7f9098",
    ring: "#0b2545", elastic: "#ffffff", idle: "#ffffff" },
  dark: { plotBg: "rgba(0,0,0,0)", grid: "#24436a", zero: "#5f7ea1", dash: "#4a688c", font: "#edf2f7", dim: "#a3b6ca",
    panel: "#0f2744", border: "#2b496e", bgTop: "#1d416e", bgBottom: "#0c2140", floor: "#1a3f69", floorDot: "#5b84b3", floorSide: 0x0a1d38,
    slab: 0x6f93bb, slabOpacity: 0.16, mark: "#ffffff", frame: "#f0f4f8", gravity: "#7f9cbc", edge: "#0a1b33", edgeGravity: "#0f2a4d",
    ring: "#061529", elastic: "#ffffff", idle: "#ffffff" },
};
let THEME = "light";
function T() { return THEMES[THEME]; }
const PLASTIC_RAMP = ["#2fbf71", "#c7e83f", "#f6d02f", "#f59a23", "#e8452c", "#b3177a", "#5e17a8"];
const MOMENT_RAMP = ["#2b59c3", "#2fa7d8", "#35c59b", "#b8e04a", "#f6c42f", "#f07c22", "#d7263d"];
/* OpenSees against SeisFrame-LSTM: the colours of the figure bank (OpenSees solid blue, the model dashed orange) */
const OPS_COLOR = "#1565C0", PRED_COLOR = "#EF6C00";
/* One hue per source, everywhere: orange is SeisFrame-LSTM, blue is OpenSees, and what is applied (the ground motion) is
   ink. The dark interface uses lighter orange and blue so that they read on navy. */
function opsInk() { return THEME === "dark" ? "#7dbcff" : OPS_COLOR; }
function opsLine() { return THEME === "dark" ? "#62aeff" : OPS_COLOR; }
function predInk() { return THEME === "dark" ? "#ffa24d" : "#ad4b00"; }
function predLine() { return THEME === "dark" ? "#ff8a1f" : PRED_COLOR; }
function inputLine(i) { return i === 0 ? T().font : THEME === "dark" ? "#7f9fc2" : "#7d93a8"; }
const DASH = "6px,2px";
function ramp(stops, t) {
  t = Math.min(1, Math.max(0, t));
  const x = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x));
  return new THREE.Color(stops[i]).lerp(new THREE.Color(stops[i + 1]), x - i);
}
let ELASTIC = new THREE.Color(T().elastic);
let FRAME_COLOR = new THREE.Color(T().frame), GRAVITY_COLOR = new THREE.Color(T().gravity);
const UI = getComputedStyle(document.documentElement).getPropertyValue("--face").trim();   /* the typeface is set in style.css */

/* ------------------------------------------------------------------------------------------------ 3D view */
const V = {};
function init3D() {
  const host = $("view");
  V.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  V.renderer.setPixelRatio(window.devicePixelRatio);
  V.renderer.shadowMap.enabled = true; V.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  host.prepend(V.renderer.domElement);
  V.scene = new THREE.Scene();
  V.camera = new THREE.PerspectiveCamera(24, 1, 1, 12000);
  V.camera.up.set(0, 0, 1);
  V.controls = new THREE.OrbitControls(V.camera, V.renderer.domElement);
  V.controls.enableDamping = true; V.controls.dampingFactor = 0.1;
  V.scene.add(new THREE.HemisphereLight(0xffffff, 0x9fadb0, 0.8));
  const sun = V.sun = new THREE.DirectionalLight(0xffffff, 0.5); sun.position.set(1, -1.4, 2);
  sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0006;
  V.scene.add(sun); V.scene.add(sun.target);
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
  if (!m) { bareFloor(); return; }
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
  V.line = Math.max(V.size[0], V.size[1], V.size[2]) / 900;      /* the outline of members and hinges */
  makeLabels();
  const span = Math.max(V.size[0], V.size[1]);
  V.gridSpan = span;
  setView(V.view || "iso");
  update();
}

/* One drawn building: members (instanced boxes), hinges (instanced balls), slabs, the selection mark and a label. */
function makeSet(parent, count) {
  const m = S.model, mem = m.members, set = {}, ink = { frame: new THREE.Color(T().edge), gravity: new THREE.Color(T().edgeGravity) };
  const add = (geometry, material, n) => {
    const mesh = new THREE.InstancedMesh(geometry, material, n);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage); mesh.frustumCulled = false; parent.add(mesh); return mesh;
  };
  set.members = add(V.box, new THREE.MeshStandardMaterial({ roughness: 0.92 }), count); set.members.castShadow = true;
  /* the same boxes a little larger and seen from inside: a drawn outline round every member and hinge */
  set.edges = add(V.box, new THREE.MeshBasicMaterial({ side: THREE.BackSide }), count);
  V.owner.forEach((k, i) => {
    const frame = mem.system[k] === 0;
    set.members.setColorAt(i, frame ? FRAME_COLOR : GRAVITY_COLOR); set.edges.setColorAt(i, frame ? ink.frame : ink.gravity);
  });
  set.hinges = add(V.sphere, new THREE.MeshStandardMaterial({ roughness: 0.6 }), V.ends.length);
  V.ends.forEach((_, k) => set.hinges.setColorAt(k, ELASTIC));
  set.rings = add(V.sphere, new THREE.MeshBasicMaterial({ color: T().ring, side: THREE.BackSide }), V.ends.length);
  const slabMat = new THREE.MeshStandardMaterial({ color: T().slab, transparent: true, opacity: T().slabOpacity, depthWrite: false });
  set.slabs = m.floors.elevation_ft.map(() => { const s = new THREE.Mesh(new THREE.BoxGeometry(V.size[0] + 1, V.size[1] + 1, 0.6), slabMat); parent.add(s); return s; });
  set.mark = new THREE.Sprite(new THREE.SpriteMaterial({ map: ringTexture(), depthTest: false, transparent: true }));
  set.mark.renderOrder = 4; set.mark.visible = false; parent.add(set.mark);
  set.parent = parent;
  return set;
}
/* The selected hinge: a ring drawn over the building, always facing the viewer. */
function ringTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d");
  for (const [color, width] of [[T().panel, 20], [T().mark, 10]]) { g.strokeStyle = color; g.lineWidth = width; g.beginPath(); g.arc(64, 64, 50, 0, 2 * Math.PI); g.stroke(); }
  return new THREE.CanvasTexture(c);
}
/* The labels over the two buildings in the side-by-side view (drawn again when the theme changes). */
function labelSprite(text, source) {
  const c = document.createElement("canvas"); c.width = 1024; c.height = 128;
  const g = c.getContext("2d"), ink = source === "ops" ? opsInk() : predInk(), line = source === "ops" ? opsLine() : predLine();
  g.font = `600 62px ${UI}`; g.textBaseline = "middle"; g.lineJoin = "round";
  const w = g.measureText(text).width, key = 78, x = (1024 - w - key - 20) / 2;
  g.strokeStyle = line; g.lineWidth = 10; if (source !== "ops") g.setLineDash([22, 6]);
  g.beginPath(); g.moveTo(x, 66); g.lineTo(x + key, 66); g.stroke(); g.setLineDash([]);
  g.strokeStyle = T().bgTop; g.lineWidth = 6; g.strokeText(text, x + key + 20, 68);
  g.fillStyle = ink; g.fillText(text, x + key + 20, 68);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, transparent: true }));
  const width = Math.max(70, 1.2 * Math.max(V.size[0], V.size[1]));
  sprite.userData.half = (w + key + 20) / 2048 * width;     /* half the width of the words, for the framing */
  sprite.scale.set(width, width / 8, 1); sprite.renderOrder = 3; sprite.visible = false;
  return sprite;
}
/* Over the building's silhouette as the view direction shows it: above the far corner in 3D, above the roof in the
   elevations, beyond the edge in plan. */
function labelPlace(kind) {
  const gap = Math.max(12, 0.07 * Math.max(V.size[0], V.size[1]));
  if (kind === "plan") return [0, V.size[1] / 2 + gap, V.size[2]];
  return [0, 0, V.size[2] + gap + (kind === "iso" ? 0.21 * Math.hypot(V.size[0], V.size[1]) : 0)];
}
function makeLabels() {
  for (const set of [V.main, V.twin]) {
    if (!set) continue;
    if (set.label) { set.parent.remove(set.label); set.label.material.map.dispose(); set.label.material.dispose(); }
    const o = ops();
    set.label = set === V.main ? labelSprite("SeisFrame-LSTM", "pred") : labelSprite(`OpenSees, run ${o ? o.run_id : ""}`, "ops");
    set.parent.add(set.label);
  }
}

/* The floor the building stands on, drawn like a laboratory's strong floor: a slab with a mark every 10 ft, so the marks
   give the scale. It moves as one piece with the ground when "Ground moves" is on. A drawing aid, not part of the model. */
const FLOOR_MARK_FT = 10, FLOOR_THICK = 3;
/* With no building open the view shows the floor alone. */
function bareFloor() {
  V.size = [90, 110, 88]; V.center = [0, 0]; V.gridSpan = 110; V.twinOffset = 0; V.sideOn = false;
  makeFloor(); V.ground.position.set(0, 0, -FLOOR_THICK / 2 - 0.05);
  setView("iso");
}
function makeFloor() {
  if (V.ground) { V.scene.remove(V.ground); V.ground.geometry.dispose(); V.ground.material.forEach((m) => { if (m.map) m.map.dispose(); m.dispose(); }); }
  const tile = FLOOR_MARK_FT, margin = Math.max(20, 0.2 * V.gridSpan);
  const extent = (half) => 2 * tile * Math.ceil((half + margin) / tile);
  const w = extent(V.size[0] / 2 + (V.sideOn ? V.twinOffset / 2 : 0)), d = extent(V.size[1] / 2);
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d"); g.fillStyle = T().floor; g.fillRect(0, 0, 128, 128);
  g.fillStyle = T().floorDot; g.beginPath(); g.arc(64, 64, 8, 0, 2 * Math.PI); g.fill();
  const map = new THREE.CanvasTexture(c); map.wrapS = map.wrapT = THREE.RepeatWrapping; map.repeat.set(w / tile, d / tile);
  map.anisotropy = V.renderer.capabilities.getMaxAnisotropy();
  const edge = () => new THREE.MeshStandardMaterial({ color: T().floorSide, roughness: 1 });
  V.ground = new THREE.Mesh(new THREE.BoxGeometry(w, d, FLOOR_THICK), [edge(), edge(), edge(), edge(), new THREE.MeshStandardMaterial({ map, roughness: 1 }), edge()]);
  V.ground.receiveShadow = true;
  V.scene.add(V.ground);
  const reach = Math.hypot(w, d) / 2 + V.size[2], s = V.sun, cam = s.shadow.camera;
  s.position.set(1, -1.4, 2).normalize().multiplyScalar(1.6 * reach);
  Object.assign(cam, { left: -reach, right: reach, top: reach, bottom: -reach, near: 1, far: 3.4 * reach }); cam.updateProjectionMatrix();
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
  const item = document.querySelector('.dropdown [data-act="theme"]'); if (item) item.textContent = THEME === "dark" ? "Light interface" : "Dark interface";
  V.layers = null;
  if (V.main && S.model) {                              /* drawn again in the new colours, from the same viewpoint */
    const at = V.camera.position.clone(), to = V.controls.target.clone();
    buildScene();
    V.camera.position.copy(at); V.controls.target.copy(to); V.controls.update();
  } else if (V.scene) buildScene();
  if (S.model) { renderResults(); renderHinge(); }
}

/* Folds the left (steps) and right (properties, results, hinge) columns away or brings them back; the 3D view takes the
   room (its ResizeObserver resizes the renderer) and the charts of the right column are fitted again once it is back. */
const CHEVRON = { left: '<svg class="ic" viewBox="0 0 8 12" aria-hidden="true"><path d="M6 1.5L1.8 6 6 10.5"/></svg>', right: '<svg class="ic" viewBox="0 0 8 12" aria-hidden="true"><path d="M2 1.5L6.2 6 2 10.5"/></svg>' };
function setPanels(left, right) {
  const app = document.querySelector(".app");
  app.classList.toggle("left-off", !left); app.classList.toggle("right-off", !right);
  S.panels = { left, right };
  try { localStorage.setItem("seisframe-panels", JSON.stringify(S.panels)); } catch (err) { /* not remembered */ }
  $("edgeL").innerHTML = left ? CHEVRON.left : CHEVRON.right; $("edgeL").title = `${left ? "Hide" : "Show"} the left panel ([)`;
  $("edgeR").innerHTML = right ? CHEVRON.right : CHEVRON.left; $("edgeR").title = `${right ? "Hide" : "Show"} the right panel (])`;
  if (right && window.Plotly) setTimeout(() => document.querySelectorAll(".side .js-plotly-plot").forEach((p) => Plotly.Plots.resize(p)), 230);
}
function togglePanel(which) {
  const p = S.panels || { left: true, right: true };
  setPanels(which === "left" ? !p.left : p.left, which === "right" ? !p.right : p.right);
}

function setView(kind) {
  V.view = kind;
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === kind));
  V.sun.castShadow = kind !== "plan";                 /* from straight above, a slanted shadow reads as a second building */
  if (!V.size) return;
  const dir = new THREE.Vector3(...{ iso: [1.9, -2.5, 1.3], xz: [0, -1, 0.04], yz: [1, 0, 0.04], plan: [0, -0.001, 1] }[kind]).normalize();
  /* Frames the building, or the pair, in the free part of the view (under the title, over the legend): the distance and
     the point looked at are corrected until the corners fit. */
  const halfX = V.size[0] / 2 + (V.sideOn ? V.twinOffset / 2 : 0), halfY = V.size[1] / 2, label = labelPlace(kind);
  for (const set of [V.main, V.twin]) if (set && set.label) set.label.position.set(V.center[0] + label[0], V.center[1] + label[1], label[2]);
  const corners = [];
  for (const x of [-halfX, halfX]) for (const y of [-halfY, halfY]) for (const z of [0, V.size[2]]) corners.push(new THREE.Vector3(x, y, z));
  const across = new THREE.Vector3(0, 0, 1).cross(dir).normalize();
  if (V.sideOn) for (const [set, x] of [[V.main, -V.twinOffset / 2], [V.twin, V.twinOffset / 2]]) for (const end of [-1, 1])
    corners.push(new THREE.Vector3(x, label[1] * 1.12, label[2] * 1.06).addScaledVector(across, end * set.label.userData.half));
  const box = { left: -0.91, right: 0.91, bottom: -0.8, top: 0.72 }, cam = V.camera.clone(), target = new THREE.Vector3(0, 0, kind === "plan" ? 0 : V.size[2] * 0.45);
  let distance = 4 * Math.max(halfX, halfY, V.size[2]);
  const half = Math.tan(THREE.MathUtils.degToRad(cam.fov / 2)), right = new THREE.Vector3(), up = new THREE.Vector3();
  for (let i = 0; i < 14; i++) {
    cam.position.copy(target).addScaledVector(dir, distance); cam.lookAt(target); cam.updateMatrixWorld(true);
    const p = corners.map((c) => c.clone().project(cam)), xs = p.map((c) => c.x), ys = p.map((c) => c.y);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    right.setFromMatrixColumn(cam.matrixWorld, 0); up.setFromMatrixColumn(cam.matrixWorld, 1);
    target.addScaledVector(right, ((x0 + x1) / 2 - (box.left + box.right) / 2) * half * cam.aspect * distance);
    target.addScaledVector(up, ((y0 + y1) / 2 - (box.bottom + box.top) / 2) * half * distance);
    distance *= Math.max((x1 - x0) / (box.right - box.left), (y1 - y0) / (box.top - box.bottom));
  }
  V.controls.target.copy(target);
  V.camera.position.copy(target).addScaledVector(dir, distance);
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

function placePiece(set, index, k, p0, p1, show) {
  const mesh = set.members, edges = set.edges;
  const b = V.base[k], v = V.tmpV, s = V.tmpS;
  const d = new THREE.Vector3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
  const len = d.length(); d.normalize();
  const q = new THREE.Quaternion().setFromUnitVectors(b.dir, d).multiply(b.q.clone());
  v.set((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2);
  s.set(show ? len : 0, show ? b.b : 0, show ? b.h : 0);
  mesh.setMatrixAt(index, V.tmpM.compose(v, q, s));
  if (show) { s.x += 2 * V.line; s.y += 2 * V.line; s.z += 2 * V.line; }
  edges.setMatrixAt(index, V.tmpM.compose(v, q, s));
}
function update() {
  if (!S.model || !V.main) return;
  if (S.scene) { V.step = stepAt(); S.frame = frameAt(); V.gShift = groundShift(); } else { V.step = 0; V.gShift = [0, 0]; }
  const side = S.source === "side" && !!ops();
  placeSet(V.main, S.scene ? shown() : null);
  if (V.twin) { V.twinGroup.visible = side; if (side) placeSet(V.twin, ops()); }
  V.main.label.visible = side; if (V.twin) V.twin.label.visible = side;
  arrange(side);
  if (V.ground) V.ground.position.set(V.gShift[0], V.gShift[1], -FLOOR_THICK / 2 - 0.05);
  overlay();
}
/* Centres the scene on the building, or on the pair in the side-by-side view, and frames it again on a change. */
function arrange(side) {
  if (V.sideOn === side) return;
  V.sideOn = side;
  V.world.position.set(-V.center[0] - (side ? V.twinOffset / 2 : 0), -V.center[1], 0);
  makeFloor();
  setView(V.view || "iso");
}
/* Places one drawn building at the current step of the response ``src`` (the prediction or the OpenSees run). */
function placeSet(set, src) {
  const mem = S.model.members;
  const v = V.tmpV, s = V.tmpS;
  mem.i.forEach((_, k) => {
    const b = V.base[k], show = visible(k);
    if (!b.column) { placePiece(set, V.slot[k], k, memberPoint(k, 0, src), memberPoint(k, 1, src), show); return; }
    for (let piece = 0; piece < V.SEG; piece++)
      placePiece(set, V.slot[k] + piece, k, memberPoint(k, piece / V.SEG, src), memberPoint(k, (piece + 1) / V.SEG, src), show);
  });
  set.members.instanceMatrix.needsUpdate = set.edges.instanceMatrix.needsUpdate = true;
  V.ends.forEach((e, k) => {
    const member = e.member, b = V.base[member];
    const off = Math.min(b.len0 / 4, Math.max(b.b, b.h) * 0.75 + 0.4);
    const p = memberPoint(member, e.end === 1 ? off / b.len0 : 1 - off / b.len0, src);
    const val = endValue(k, src);
    const show = visible(member) && (!S.scene || val.on || S.colorBy === "moment");
    const core = 0.5 * Math.max(b.b, b.h);                     /* the ball must stand out of the member's section */
    const radius = !S.scene ? core * 0.75 : core * (1.2 + 0.6 * val.t);   /* size and colour both encode the value */
    v.set(p[0], p[1], p[2]);
    s.setScalar(show ? radius : 0.0001);
    set.hinges.setMatrixAt(k, V.tmpM.compose(v, new THREE.Quaternion(), s));
    if (show) s.setScalar(radius + 1.7 * V.line);
    set.rings.setMatrixAt(k, V.tmpM.compose(v, new THREE.Quaternion(), s));
    set.hinges.setColorAt(k, !S.scene ? new THREE.Color(T().idle) : val.on || S.colorBy === "moment"
      ? ramp(S.colorBy === "moment" ? MOMENT_RAMP : PLASTIC_RAMP, val.t) : ELASTIC);
    if (S.selected === k) { set.mark.position.copy(v); set.mark.scale.setScalar(Math.max(5.2 * radius, 26 * V.line)); }
  });
  set.hinges.instanceMatrix.needsUpdate = set.rings.instanceMatrix.needsUpdate = true;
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
const LIVE_W = 336, LIVE_HEAD = 48, LIVE_BLOCK = 226;
/* With a recorded OpenSees run, the OpenSees loop as recorded (blue) is drawn under the IMK replay of the predicted
   rotation (orange), both up to the same step, on axes that hold both whole records. */
function prepareLive(list) {
  if (!list || !list.length || !S.model) { V.live = null; return; }
  const h0 = list[0], k = h0.member, mm = S.model.members, withOps = !!h0.opensees;
  const loops = list.map((h) => {
    const m = h.m_imk, p = h.p_imk_mrad, om = withOps ? h.opensees.m : null, op = withOps ? h.opensees.p_mrad : null;
    let xlo = 0, xhi = 0, ylo = -1, yhi = 1;
    for (let j = 0; j < m.length; j++) { xlo = Math.min(xlo, p[j]); xhi = Math.max(xhi, p[j]); ylo = Math.min(ylo, m[j]); yhi = Math.max(yhi, m[j]); }
    if (om) for (let j = 0; j < om.length; j++) { xlo = Math.min(xlo, op[j]); xhi = Math.max(xhi, op[j]); ylo = Math.min(ylo, om[j]); yhi = Math.max(yhi, om[j]); }
    if (xhi - xlo < 1) { xlo -= 0.5; xhi += 0.5; }
    const px = (xhi - xlo) * 0.08, py = (yhi - ylo) * 0.08;
    return { m, p, om, op, axis: h.axis, color: predLine(), xlo: xlo - px, xhi: xhi + px, ylo: ylo - py, yhi: yhi + py };
  });
  const block = LIVE_BLOCK + (withOps ? 15 : 0);
  V.live = { loops, dt: h0.dt, block, height: LIVE_HEAD + loops.length * block + 6,
    title: `${capital(role(k))} ${mm.tag[k]}, end ${h0.end === 1 ? "i" : "j"}, level ${mm.level[k]}`,
    withOps };
}
function drawLoop(ctx, L, n, top0, block) {
  const w = LIVE_W, left = 46, right = w - 14, top = top0 + (L.om ? 40 : 24), bottom = top0 + block - 36;
  const X = (v) => left + (v - L.xlo) / (L.xhi - L.xlo) * (right - left), Y = (v) => bottom - (v - L.ylo) / (L.yhi - L.ylo) * (bottom - top);
  ctx.fillStyle = T().dim; ctx.font = `12px ${UI}`; ctx.fillText(L.axis, 14, top0 + 12);
  ctx.textAlign = "right";
  const now = (color, m, p, y) => { ctx.fillStyle = color; ctx.fillText(`M/My ${m.toFixed(3)}`, right - 92, y); ctx.fillText(`θp ${p.toFixed(2)} mrad`, right, y); };
  now(predInk(), L.m[n], L.p[n], top0 + 12);
  if (L.om) now(opsInk(), L.om[n], L.op[n], top0 + 28);
  ctx.strokeStyle = T().grid; ctx.strokeRect(left, top, right - left, bottom - top);
  ctx.strokeStyle = T().zero; ctx.beginPath(); ctx.moveTo(X(0), top); ctx.lineTo(X(0), bottom); ctx.moveTo(left, Y(0)); ctx.lineTo(right, Y(0)); ctx.stroke();
  ctx.setLineDash([3, 3]); ctx.strokeStyle = T().dash; ctx.beginPath();
  for (const v of [1, -1]) if (v > L.ylo && v < L.yhi) { ctx.moveTo(left, Y(v)); ctx.lineTo(right, Y(v)); }
  ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = T().dim; ctx.font = `11px ${UI}`;
  ctx.textAlign = "right"; [L.ylo, 0, L.yhi].forEach((v) => ctx.fillText(v.toFixed(2), left - 5, Y(v) + 4));
  ctx.textAlign = "center";                          /* the zero label only where it does not run into an end label */
  [L.xlo, 0, L.xhi].filter((v) => v !== 0 || (X(0) - left > 34 && right - X(0) > 34)).forEach((v) => ctx.fillText(v.toFixed(1), X(v), bottom + 13));
  ctx.fillText("Plastic rotation (mrad)", (left + right) / 2, bottom + 27);
  ctx.save(); ctx.translate(12, (top + bottom) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("M / My", 0, 0); ctx.restore();
  ctx.textAlign = "left";
  const trace = (p, m, color, width, dash) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(X(p[0]), Y(m[0]));
    for (let i = 1; i <= n; i++) ctx.lineTo(X(p[i]), Y(m[i]));
    ctx.stroke(); ctx.setLineDash([]);
  };
  if (L.om) trace(L.op, L.om, opsLine(), 1.8, []);
  trace(L.p, L.m, L.color, 1.6, [6, 2]);
  const dot = (x, y, color) => { ctx.fillStyle = color; ctx.strokeStyle = T().mark; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); };
  if (L.om) dot(X(L.op[n]), Y(L.om[n]), opsLine());
  dot(X(L.p[n]), Y(L.m[n]), L.color); ctx.lineWidth = 1;
}
/* A building's name must not be cut by the panel with the hinge's loops: it drops to just below the panel, or is hidden
   when the panel covers too much of the view for that. */
function clearLabels() {
  const panel = $("live").hidden ? null : $("live").getBoundingClientRect(), view = V.renderer.domElement.getBoundingClientRect();
  for (const set of [V.main, V.twin]) {
    const label = set && set.label;
    if (!label) continue;
    label.center.y = 0.5; label.material.opacity = 1;
    if (!panel || !label.visible) continue;
    const at = label.getWorldPosition(new THREE.Vector3()), side = new THREE.Vector3(label.userData.half, 0, 0).applyQuaternion(V.camera.quaternion).add(at);
    at.project(V.camera); side.project(V.camera);
    const half = Math.abs(side.x - at.x) / 2 * view.width, tall = half / label.userData.half * label.scale.y;     /* on the screen */
    const x = view.left + (at.x + 1) / 2 * view.width, y = view.top + (1 - at.y) / 2 * view.height;
    if (x + half < panel.left || x - half > panel.right || y - 0.3 * tall > panel.bottom || y + 0.3 * tall < panel.top) continue;
    const drop = panel.bottom + 6 - (y - 0.3 * tall);
    if (drop < 1.7 * tall) label.center.y = 0.5 + drop / tall; else label.material.opacity = 0;
  }
}
function drawLive() {
  const c = $("live");
  if (!V.live || !S.scene) { c.hidden = true; clearLabels(); return; }
  c.hidden = false;
  const L = V.live, ratio = window.devicePixelRatio || 1, w = LIVE_W, h = L.height;
  if (c.width !== w * ratio || c.height !== h * ratio) { c.width = w * ratio; c.height = h * ratio; c.style.width = `${w}px`; c.style.height = `${h}px`; }
  const ctx = c.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, w, h);
  paintLive(ctx, L);
  clearLabels();
}
/* The panel with the hinge's loops, drawn from the corner (0, 0): by the window and by a recording. */
function paintLive(ctx, L) {
  const w = LIVE_W, h = L.height;
  ctx.fillStyle = T().panel; ctx.fillRect(0, 0, w, h); ctx.lineWidth = 1; ctx.textAlign = "left";
  ctx.strokeStyle = T().border; ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  ctx.fillStyle = T().font; ctx.font = `600 14px ${UI}`; ctx.fillText(L.title, 14, 20);
  ctx.font = `12px ${UI}`; ctx.fillStyle = T().dim;
  const key = (x, color, dashed, text) => { ctx.strokeStyle = color; ctx.lineWidth = 2.5; if (dashed) ctx.setLineDash([6, 2]); ctx.beginPath(); ctx.moveTo(x, 34); ctx.lineTo(x + 18, 34); ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1; ctx.fillText(text, x + 24, 38); };
  key(14, predLine(), true, "IMK replay of the prediction");
  if (L.withOps) key(212, opsLine(), false, "OpenSees");
  const n = Math.min(L.loops[0].m.length - 1, Math.max(0, Math.floor(S.t / L.dt + 1e-6)));
  L.loops.forEach((loop, i) => drawLoop(ctx, loop, n, LIVE_HEAD + i * L.block, L.block));
}

/* ------------------------------------------------------------------------------------------------ overlays */
function overlay() {
  const open = !!S.model;
  for (const id of ["viewbar", "ovInfo", "ovDrawn"]) $(id).hidden = !open;
  $("ovLegend").hidden = !S.scene;
  readout();
  if (!open) return;
  const g = S.model.geometry, moving = S.scene && S.groundOn && S.scene.ground_disp_in;
  put($("ovInfo"), `<b>${esc(S.model.design_id)}</b><span>${g.NUM_BAY_X} × ${g.NUM_BAY_Y} bays, ${g.NUM_FLOOR} stories${S.scene ? "" : ". Drawn at rest: no prediction is open."}</span>`);
  put($("drawnNote"), moving ? "Ground and building motion drawn at" : S.scene ? "Building motion, ground held still, drawn at" : "Motion drawn at");
  if (!S.scene) return;
  const stops = (S.colorBy === "moment" ? MOMENT_RAMP : PLASTIC_RAMP).map((c, i, a) => `${c} ${100 * i / (a.length - 1)}%`).join(",");
  const lo = S.colorBy === "moment" ? 0 : 1, hi = S.colorBy === "moment" ? S.scene.moment_bound : S.scene.plastic_scale_mrad, unit = S.colorBy === "moment" ? "" : " mrad";
  put($("legendScale"), `<div class="legend-bar" style="background:linear-gradient(90deg,${stops})"></div>
    <div class="legend-ticks"><span>${fmt(lo, 1)}</span><span>${fmt((lo + hi) / 2, 1)}</span><span>${fmt(hi, 1)}${unit}</span></div>
    <div class="fine">${S.colorBy === "moment" ? "Every hinge is shown." : "Hinges below 1 mrad are hidden."} Floor marks are 10 ft apart.</div>`);
}
/* The values at the time line, one row per lane of the record. */
function readout() {
  const el = $("readout");
  el.hidden = !S.scene || !V.strip;
  if (el.hidden) return;
  const s = V.strip, o = s.opsRoof;
  const at = (series, k) => series[k][Math.min(series[k].length - 1, Math.round(S.t / series.dt))];
  const pair = (k) => `<span class="v p">${plain(at(s.roof, k), 2)}<small>in</small></span><span class="v o">${o ? `${plain(at(o, k), 2)}<small>in</small>` : ""}</span>`;
  const ground = (k) => (s.acc ? `<span class="v">${plain(at(s.acc, k), 3)}<small>g</small></span><span></span>` : "<span></span><span></span>");
  put(el, `<div><span>At the time line</span><span><i class="key pred"></i>SeisFrame</span><span>${o ? '<i class="key ops"></i>OpenSees' : ""}</span></div>
    <div><span>Ground X, applied</span>${ground("x")}</div><div><span>Ground Y, applied</span>${ground("y")}</div>
    <div><span>Roof X</span>${pair("x")}</div><div><span>Roof Y</span>${pair("y")}</div>
    <div><span>Ends past 1 mrad, of ${S.scene.ends.length}</span><span class="p">${V.yieldCount[S.frame]}</span><span class="o">${o ? V.yieldCountOps[S.frame] : ""}</span></div>`);
}

/* ------------------------------------------------------------------------------------------------ tree */
function renderTree() {
  const p = S.project, m = S.model, r = S.run;
  const step = (n, title, done, active, body, links = []) =>
    `<section class="step ${done ? "done" : ""} ${active ? "active" : ""}"><span class="n">${n}</span><h3>${title}</h3><div class="body">${body}${links.length ? `<div class="links">${links.map(([a, t]) => `<button class="link" data-act="${a}">${t}</button>`).join("")}</div>` : ""}</div></section>`;
  let building = "<p>Start here: type a building, or open an accepted design.</p>", buildingLinks = [["new-grid", "New grid…"], ["new", "Accepted design…"], ["projects", "Projects…"]];
  if (p && m) {
    const g = m.geometry, split = SPLIT[p.project.split] || p.project.split;
    const isEdit = p.project.edits && Object.keys(p.project.edits).length, typed = p.project.spec;
    building = typed ? `<div class="id">Typed building</div><p class="fine">Sections started from ${esc(typed.template)}</p>`
      : `<div class="id">${esc(isEdit ? p.project.base_design_id : m.design_id)}</div><p class="fine">${split}${isEdit ? ", edited" : ""}</p>`;
    building += `
      <div class="kv"><span>Grid</span><span>${g.NUM_BAY_X} × ${g.NUM_BAY_Y} bays, ${g.NUM_FLOOR} stories</span>
      <span>Bays</span><span>${fmt(g.BAY_X / 12, 1)} × ${fmt(g.BAY_Y / 12, 1)} ft</span>
      <span>Story height</span><span>${fmt(g.STORY_H / 12, 1)} ft</span>
      <span>Site</span><span>SDS ${m.site.sds}, SD1 ${m.site.sd1} (Risk&nbsp;${m.site.risk_category})</span>
      <span>Hinges</span><span>${m.springs.member.length} springs, ${m.members.i.length} members</span></div>
      ${p.warnings && p.warnings.length ? `<p><b>${p.warnings.length} value${p.warnings.length > 1 ? "s" : ""} outside the training buildings</b></p>` : ""}`;
    buildingLinks = [["new", "Other building…"], ["projects", "Projects…"]];
  } else if (p && !p.built) building = `<p>${esc(p.project.design_id)}: not built yet.</p>`;
  const edits = p && p.project.edits && Object.keys(p.project.edits).length ? p.project.edits : null;
  const groups = m ? (edits ? `<p>Edited from ${esc(p.project.base_design_id)}; not code-checked.</p>
      <ul style="margin:4px 0 6px;padding:0 0 0 16px">${editsText(edits).map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : `<p>${(p.ties || []).length} design ties (three-story bands × system), as designed.</p>`) : "<p>Open a building first.</p>";
  const mo = S.motion;
  const motion = mo ? `<div class="id">${esc(ev(mo.row.event))}</div><p class="fine">${mo.row.event_year || ""}, magnitude ${mo.row.magnitude ?? "?"}</p>
      <div class="kv"><span>Records</span><span>${recordName(mo.record_x)}<br>${recordName(mo.record_y)}</span><span>Scale</span><span>${fmt(mo.scale, 3)} / ${fmt(mo.scale_y, 3)}</span>
      ${mo.preview ? `<span>PGA</span><span>${fmt(mo.preview.peak_g[0], 3)} / ${fmt(mo.preview.peak_g[1], 3)} g</span><span>Length</span><span>${fmt(mo.preview.duration_sec, 1)} s (${mo.preview.rows} steps)</span>` : ""}</div>
      ${recordedCaseOf(mo) ? `<p style="margin-top:6px"><i class="key ops"></i>OpenSees run ${esc(recordedCaseOf(mo).run_id)} is on file and is compared.</p>`
        : S.recorded && S.recorded.cases.length ? `<p class="fine" style="margin-top:6px">${S.recorded.cases.length} recorded OpenSees cases of this building; choose one to compare.</p>` : ""}` : "<p>No motion chosen.</p>";
  const runs = p && p.runs.length ? `<p>Predictions of this building:</p><ul class="mini-list">${p.runs.slice().reverse().map((x) =>
      `<li class="${x.run_id === S.runId ? "sel" : ""}"><button data-run="${esc(x.run_id)}"><span>${esc(x.motion.record_x)} ×${fmt(x.motion.scale_x, 2)}</span><span>${fmt(x.summary.largest_plastic_rotation_mrad, 1)} mrad</span></button></li>`).join("")}</ul>` : "";
  const analyze = `${m && S.motion ? "" : "<p>Needs a building and a motion.</p>"}${runs}`;
  const display = r ? `<p>Play the record below, or drag along it. Click a hinge or a member for its response.</p>
      ${r.scene.opensees ? `<p class="fine">Compared with OpenSees run ${esc(r.scene.opensees.run_id)}: draw either one, or both side by side.</p>` : ""}` : "<p>Run or open a prediction.</p>";
  $("tree").innerHTML = step(1, "Define the building", !!m, !m, building, buildingLinks)
    + step(2, "Assign sections", !!m, false, groups, m ? [["assign", "Edit sections…"], ["groups", "Section groups"], ["sections", "Cross sections…"]] : [])
    + step(3, "Ground motion", !!S.motion, !!m && !S.motion, motion, m ? [["motion", mo ? "Change…" : "Choose records and scale…"]] : [])
    + step(4, "Analyze", !!r, !!m && !!S.motion && !r, analyze, m && S.motion ? [["run", "Run SeisFrame-LSTM"]] : [])
    + step(5, "Display", !!r, !!r, display);
  $("tMotion").disabled = !m; $("tRun").disabled = !(m && S.motion); $("tAssign").disabled = !(m && p && p.ties);
  $("empty").style.display = m ? "none" : "flex";
}
const SPLIT = { train: "Training building", validation: "Validation building", test: "Held-out test building" };

/* ------------------------------------------------------------------------------------------------ properties */
function role(k) { const m = S.model.members; return (m.system[k] === 0 ? "frame " : "gravity ") + (m.type[k] === 0 ? "column" : "beam"); }
function storyRange(a, b) { return a === b ? String(a) : `${a}–${b}`; }
function sectionGroups() {
  if (!S.model) return [];
  const m = S.model.members, out = new Map();
  m.i.forEach((_, k) => {
    const band = Math.floor((m.level[k] - 1) / 3);
    const key = `${role(k)}|${band}`;
    const g = out.get(key) || { role: role(k), band, levels: new Set(), designs: new Map(), count: 0, axial: 0 };
    g.levels.add(m.level[k]); g.count++; g.axial = Math.max(g.axial, m.axial_ratio[k]);
    const d = `${m.b_in[k]} × ${m.h_in[k]} in, f'c ${m.fc_ksi[k]} ksi|${m.top_bars[k]}+${m.bot_bars[k]}${m.side_bars[k] ? `+2×${m.side_bars[k]}` : ""} #${m.bar_size[k]}, ties #${m.tie_bar_size[k]} ×${m.tie_legs[k]} @\u00a0${m.tie_spacing_in[k]}\u00a0in`;
    g.designs.set(d, (g.designs.get(d) || 0) + 1);
    out.set(key, g);
  });
  const order = ["frame column", "frame beam", "gravity column", "gravity beam"];
  return [...out.values()].sort((a, b) => order.indexOf(a.role) - order.indexOf(b.role) || a.band - b.band);
}
function renderProps() {
  const el = $("tab-props");
  if (!S.model) { el.innerHTML = `<div class="note">Open a building to see its sections, weights and modes.</div>`; return; }
  const m = S.model, p = S.project, b = p.build || {};
  const sel = S.selected !== null && V.ends ? V.ends[S.selected] : null;
  let html = "";
  if (sel) {
    const k = sel.member, mm = m.members;
    html += `<h4>${capital(role(k))} ${mm.tag[k]}, end ${sel.end === 1 ? "i" : "j"}</h4><div class="kv"><span>Level</span><span>${mm.level[k]}</span>
      <span>Section</span><span>${mm.b_in[k]} × ${mm.h_in[k]} in, f'c ${mm.fc_ksi[k]} ksi${mm.flange_width_in[k] ? `, flange ${mm.flange_width_in[k]} in` : ""}</span>
      <span>Bars</span><span>${mm.top_bars[k]} top + ${mm.bot_bars[k]} bottom${mm.side_bars[k] ? ` + 2×${mm.side_bars[k]} side` : ""}, #${mm.bar_size[k]}</span>
      <span>Ties</span><span>#${mm.tie_bar_size[k]}, ${mm.tie_legs[k]} legs @ ${mm.tie_spacing_in[k]} in</span>
      <span>Gravity P/(Ag f'c)</span><span>${fmt(mm.axial_ratio[k], 3)}</span>
      <span>Springs</span><span>${sel.springs.length} (${sel.springs.length > 1 ? "two bending axes" : "one bending axis"})</span>${memberRowsHtml(k)}</div>${memberSectionHtml(k)}`;
  }
  html += `<h4>Building</h4>`;
  html += p.warnings && p.warnings.length ? outsideHtml("Outside the training buildings", p.warnings)
    : `<p class="fit">${CHECK}Inside the ranges of the ${S.status ? S.status.buildings.train : ""} training buildings.</p>`;
  html += `<div class="kv"><span>Design</span><span>${esc(m.design_id)}</span>
    ${p.project.spec ? `<span>Started from</span><span>${esc(p.project.spec.template)}</span>
      <span>Slab</span><span>${b.slab ? `${b.slab.thickness_in} in, bar layout ${b.slab.layout_selected ? "selected" : "none"}, ${b.slab.distinct_floors} distinct floor${b.slab.distinct_floors > 1 ? "s" : ""} (generator's slab stage, ${fmt(b.seconds.slab_stage, 0)} s)` : ""}</span>`
    : `<span>Record</span><span>${esc((b.record || "").split("\\").slice(-2).join("\\"))}</span>
    <span>Profile</span><span>${esc(b.analysis_profile || "")}</span>`}
    <span>Built in</span><span>${b.seconds ? `${fmt(b.seconds.build_gravity_modes, 1)} s (model, gravity, modes)` : ""}</span>
    <span>Floor weights</span><span>${m.floors.weight_kip.map((w) => fmt(w, 0)).join(", ")} kip</span></div>`;
  html += `<h4 id="groups">Section groups <button class="link" data-act="sections">Cross sections…</button></h4><table class="grid"><tr><th>Group</th><th>Stories</th><th class="num">Members</th><th>Section, bars and ties</th></tr>${sectionGroups().map((g) =>
    `<tr><td>${capital(g.role)}</td><td>${storyRange(Math.min(...g.levels), Math.max(...g.levels))}</td><td class="num">${g.count}</td><td>${[...g.designs.keys()].map((d) => { const [a, c] = d.split("|"); return `${esc(a)}<br><span class="fine" style="color:var(--muted)">${esc(c)}</span>`; }).join("<br>")}</td></tr>`).join("")}</table>`;
  html += `<h4>Modes at the gravity state</h4><table class="grid"><tr><th>Mode</th><th class="num">Period (s)</th><th class="num">Mass X</th><th class="num">Mass Y</th></tr>${m.modes.period_sec.map((t, i) =>
    `<tr><td>${i + 1}</td><td class="num">${fmt(t, 3)}</td><td class="num">${fmt(m.modes.mass_ratio_x[i], 3)}</td><td class="num">${fmt(m.modes.mass_ratio_y[i], 3)}</td></tr>`).join("")}</table>`;
  el.innerHTML = html;
}
const CHECK = '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M1.5 7.5l3.6 3.6L12.5 3"/></svg>';
/* A value, a pair or a range as text, to 4 significant digits; the line's title keeps every digit. */
function spanText(v, join) {
  if (typeof v === "number") return String(Number(v.toPrecision(4)));
  if (!Array.isArray(v)) return String(v);
  if (Array.isArray(v[0])) return v.map((x) => spanText(x, " / ")).join(", ");
  if (v.length !== 2) return v.map((x) => spanText(x, join)).join(", ");
  return v[0] === v[1] ? spanText(v[0]) : `${spanText(v[0])}${join}${spanText(v[1])}`;
}
function outsideItem(w) {
  const pairs = Array.isArray(w.range) && Array.isArray(w.range[0]);          /* sites: SDS / SD1 pairs, not ranges */
  return `<li title="${esc(`${JSON.stringify(w.value)}, training ${JSON.stringify(w.range)}`)}">${esc(w.item)} ${esc(spanText(w.value, pairs ? " / " : "–"))} (training ${esc(spanText(w.range, "–"))})</li>`;
}
function outsideHtml(title, list) { return `<div class="warnings"><b>${title}</b><ul>${list.map(outsideItem).join("")}</ul></div>`; }

/* ------------------------------------------------------------------------------------------------ results */
const PLOT = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
function layout(extra) {
  return Object.assign({ margin: { l: 46, r: 6, t: 8, b: 40 }, font: { family: UI, size: 12, color: T().font }, paper_bgcolor: "rgba(0,0,0,0)", showlegend: false,
    plot_bgcolor: T().plotBg, xaxis: { gridcolor: T().grid, zerolinecolor: T().zero }, yaxis: { gridcolor: T().grid, zerolinecolor: T().zero },
    hoverlabel: { font: { family: UI, size: 12 } }, modebar: { bgcolor: "rgba(0,0,0,0)", color: T().dim, activecolor: T().font } }, extra);
}
/* Axis settings shared by the charts: Plotly replaces the whole axis object given, so the grid colours go with it. */
function axis(title, more) { return Object.assign({ title: { text: title, standoff: 8 }, gridcolor: T().grid, zerolinecolor: T().zero, automargin: true }, more); }
function labelsBlock() {
  return `<div class="note"><dl><dt>Predicted</dt><dd>Hinge moment (M / My) and plastic rotation at every 0.02 s; floor displacement X and Y; story drift from them.</dd>
    <dt>Derived</dt><dd>Total rotation; IMK hysteresis, which is the predicted rotation run through the hinge's own IMK material.</dd>${ops() ? `
    <dt>Recorded</dt><dd>OpenSees: the stored response history of this building under this motion (its training or validation sample, or its held-out test record): hinge moment and rotation, floor displacement X and Y, as recorded.</dd>` : ""}
    <dt>Not given</dt><dd>Base shear, member axial and shear force, joint shear, floor acceleration, floor twist.</dd></dl></div>`;
}
const CLASS_NAME = { frame_beam: "frame beams", frame_column: "frame columns", gravity_beam: "gravity beams", gravity_column: "gravity columns" };
const pct = (v) => (v === null || v === undefined ? "n/a" : `${(100 * v).toFixed(1)} %`);
function sameScale(a, b) { return Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b)); }
function recordedCaseOf(mo) {
  if (!mo || !S.recorded) return null;
  return S.recorded.cases.find((c) => c.record_x === mo.record_x && c.record_y === mo.record_y && sameScale(c.scale_x, mo.scale) && sameScale(c.scale_y, mo.scale_y)) || null;
}
/* The comparison of a prediction with the recorded OpenSees run it reproduces (scene.opensees from the server). */
function opsCompareHtml(o) {
  const er = o.errors;
  return `<h4>Agreement with OpenSees</h4>
    <table class="grid"><tr><th>Histories</th><th class="num">R² X</th><th class="num">R² Y</th><th class="num">NRMSE X</th><th class="num">NRMSE Y</th></tr>
      <tr><td>Story drift, all stories</td><td class="num">${fmt(er.story_drift_r2[0], 3)}</td><td class="num">${fmt(er.story_drift_r2[1], 3)}</td><td></td><td></td></tr>
      <tr><td>Roof displacement</td><td class="num">${fmt(er.roof_r2[0], 3)}</td><td class="num">${fmt(er.roof_r2[1], 3)}</td><td class="num">${pct(er.roof_nrmse[0])}</td><td class="num">${pct(er.roof_nrmse[1])}</td></tr></table>
    <table class="grid" style="margin-top:14px"><tr><th>Hinge springs</th><th class="num">Past 1 mrad, pred. / OpenSees</th><th class="num">Plastic NRMSE median</th><th class="num">90th pct.</th><th class="num">Plastic R²</th><th class="num">M/My R²</th></tr>
      ${er.classes.map((c) => `<tr><td>${capital(CLASS_NAME[c.role])}</td><td class="num">${c.past_1_mrad_predicted} / ${c.past_1_mrad}</td><td class="num">${pct(c.plastic_nrmse_median)}</td><td class="num">${pct(c.plastic_nrmse_p90)}</td><td class="num">${fmt(c.plastic_r2_pooled, 3)}</td><td class="num">${fmt(c.moment_r2_pooled, 3)}</td></tr>`).join("")}</table>`;
}
/* Where the comparison comes from and how its errors are defined, for the end of the Results tab. */
function opsNotes(o) {
  return `<div class="note"><b>OpenSees run ${esc(o.run_id)}</b> of this building (${esc(ev(o.event))}, ${esc(o.intensity || "")}, ${esc(o.split)} sample${o.campaign ? `, ${esc(o.campaign)}` : ""}): the stored response history, read as recorded.
      Same two records and scale factors; the applied acceleration is bit-identical.${o.rule_check_passed === false ? " <b>The stored run did not pass its rule check.</b>" : ""}${(o.review_flags || []).length ? ` Review flags: ${esc(o.review_flags.join(", "))}.` : ""}</div>
    <div class="note"><b>Plastic NRMSE</b> is the RMSE of the predicted plastic rotation history over the spring's largest recorded |plastic rotation|, over the springs past 1 mrad in OpenSees.
      <b>R²</b> is pooled over the springs of the class (plastic: those past 1 mrad; M/My: all). The stored floor displacement has no value at the gravity row (t = 0): drift and roof are compared over the recorded steps,
      and the OpenSees building is drawn at rest at that one step. Floor twist was not recorded.</div>`;
}
const KEY_PRED = '<span><i class="key pred"></i>SeisFrame-LSTM</span>', KEY_OPS = '<span><i class="key ops"></i>OpenSees</span>';
function keys(o, more) { return `<div class="keys">${KEY_PRED}${o ? KEY_OPS : ""}${more || ""}</div>`; }
function renderResults() {
  const el = $("tab-results");
  if (!S.run) { el.innerHTML = `<h4>No prediction is open</h4><div class="note">Choose a ground motion and run SeisFrame-LSTM. This is what it gives:</div>${labelsBlock()}`; return; }
  const r = S.run.run, sc = S.scene, sm = r.summary, hc = sc.hinge_counts, o = sc.opensees;
  const outside = (r.warnings || []).filter((w) => w.level !== "edited"), edited = (r.warnings || []).find((w) => w.level === "edited");
  const warn = (outside.length ? outsideHtml("Outside the training data", outside)
    : `<p class="fit">${CHECK}Building and motion are inside the training ranges.</p>`)
    + (edited ? `<div class="warnings"><b>${/^typed/i.test(edited.note) ? "Typed building" : "Edited design"}</b>${esc(capital(edited.note))}</div>` : "");
  const ref = (S.run.references || [])[0], os = o ? o.summary : null;
  /* one table for the peaks: SeisFrame-LSTM, OpenSees when it is on file, and the difference */
  const signed = (a, b, d) => `${a - b >= 0 ? "+" : ""}${fmt(a - b, d)}`;
  const peak = (label, unit, a, b, d, note) => `<tr><td>${label}${unit ? ` (${unit})` : ""}${note ? `<br><small>${note}</small>` : ""}</td><td class="num big pred-text">${fmt(a, d)}</td>${o ? `<td class="num big ops-text">${fmt(b, d)}</td><td class="num">${signed(a, b, d)}</td>` : ""}</tr>`;
  const story = (i) => (o && os.governing_story[i] !== sm.governing_story[i] ? `story ${sm.governing_story[i]}; OpenSees story ${os.governing_story[i]}` : `story ${sm.governing_story[i]}`);
  const peaks = `<h4>Peak response</h4><table class="grid peaks"><tr><th></th><th class="num pred-text">SeisFrame-LSTM</th>${o ? '<th class="num ops-text">OpenSees</th><th class="num">Difference</th>' : ""}</tr>
      ${peak("Story drift X", "%", sm.largest_story_drift_percent[0], o && os.largest_story_drift_percent[0], 3, story(0))}
      ${peak("Story drift Y", "%", sm.largest_story_drift_percent[1], o && os.largest_story_drift_percent[1], 3, story(1))}
      ${peak("Plastic rotation", "mrad", sm.largest_plastic_rotation_mrad, o && os.largest_plastic_rotation_mrad, 2)}
      ${peak("Springs past 1 mrad", "", sm.springs_past_1_mrad, o && os.springs_past_1_mrad, 0, `of ${r.springs}`)}
      ${o ? peak("Roof X", "in", os.largest_roof_displacement_in_predicted[0], os.largest_roof_displacement_in[0], 2) + peak("Roof Y", "in", os.largest_roof_displacement_in_predicted[1], os.largest_roof_displacement_in[1], 2) : ""}</table>
      ${o ? "" : `<div class="note">No OpenSees comparison: ${esc(S.run.opensees_reason || "no recorded run")}.</div>`}`;
  const change = (label, a, b, d) => `<tr><td>${label}</td><td class="num">${fmt(a, d)}</td><td class="num">${fmt(b, d)}</td><td class="num">${signed(a, b, d)}</td></tr>`;
  const original = ref ? (ref.edited ? "Other edit" : "Original") : "";
  const compare = ref ? `<h4>Against ${ref.edited ? "another edit" : "the original design"}, same motion</h4>
    <table class="grid"><tr><th>Predicted</th><th class="num">This design</th><th class="num">${original}</th><th class="num">Change</th></tr>
    ${change("Plastic rotation (mrad)", sm.largest_plastic_rotation_mrad, ref.summary.largest_plastic_rotation_mrad, 2)}
    ${change("Springs past 1 mrad", sm.springs_past_1_mrad, ref.summary.springs_past_1_mrad, 0)}
    ${change("Story drift X (%)", sm.largest_story_drift_percent[0], ref.summary.largest_story_drift_percent[0], 3)}
    ${change("Story drift Y (%)", sm.largest_story_drift_percent[1], ref.summary.largest_story_drift_percent[1], 3)}</table>` : "";
  el.innerHTML = `${warn}${peaks}${compare}
    <h4>Story drift, peak and residual (%)</h4>${keys(o, `${ref && !o ? `<span><i class="key" style="border-color:var(--control);border-top-width:1.5px"></i>${original}</span>` : ""}<span><i class="key faint"></i>Residual</span>`)}<div class="plot tall" id="pDrift"></div>
    <h4>Roof displacement (in)</h4>${keys(o)}<div class="plot tall" id="pRoof"></div>
    ${o ? opsCompareHtml(o) : ""}
    <h4>Most plastic member ends</h4><div class="keys"><span>Choose a row to see that hinge.</span></div>
    ${[["Frame beams", 0, false, 6], ["Frame columns", 0, true, 6], ["Gravity beams", 1, false, 4], ["Gravity columns", 1, true, 4]].map(([title, system, column, n], block) => `
    <table class="grid"${block ? ' style="margin-top:16px"' : ""}><tr><th>${title}</th><th class="num">Level</th><th class="num">Peak θp (mrad)${o ? "<br>pred. / OpenSees" : ""}</th><th class="num">Peak |M| / My${o ? "<br>pred. / OpenSees" : ""}</th></tr>
      ${sc.ends.map((e, i) => [e, i]).filter(([e]) => S.model.members.system[e.member] === system && (S.model.members.type[e.member] === 0) === column)
        .sort((a, b) => b[0].peak_plastic_mrad - a[0].peak_plastic_mrad).slice(0, n).map(([e, i]) =>
        `<tr data-end="${i}" class="${S.selected === i ? "sel" : ""}"><td>${S.model.members.tag[e.member]}, end ${e.end === 1 ? "i" : "j"}</td><td class="num">${S.model.members.level[e.member]}</td><td class="num">${fmt(e.peak_plastic_mrad, 2)}${o ? ` / ${fmt(o.ends[i].peak_plastic_mrad, 2)}` : ""}</td><td class="num">${fmt(e.peak_moment_ratio, 3)}${o ? ` / ${fmt(o.ends[i].peak_moment_ratio, 3)}` : ""}</td></tr>`).join("")}</table>`).join("")}
    <h4>Member ends past 1 mrad, predicted</h4><table class="grid"><tr><th>Group</th><th class="num">Ends</th><th class="num">Past 1 mrad</th></tr>
      ${Object.keys(hc.member_ends).map((k) => `<tr><td>${capital(k.replace("_", " "))}</td><td class="num">${hc.member_ends[k]}</td><td class="num">${hc.past_1_mrad[k]}</td></tr>`).join("")}</table>
    <h4>Ground motion, applied (g)</h4><div class="keys">${XY_KEYS()}</div><div class="plot" id="pGM"></div>
    <h4>About these results</h4>${labelsBlock()}${o ? opsNotes(o) : ""}
    <div class="note">Model ${esc(r.model.run)}, ${esc(r.model.file)} (epoch ${r.model.epoch_of_weights}). The prediction took ${fmt(r.seconds.prediction, 1)} s on the processor for ${r.rows} steps of 0.02 s.</div>`;
  if (!window.Plotly) return;
  const stories = sc.story_drift.peak_x.map((_, i) => i + 1);
  const dt = sc.clock_dt * sc.story_drift.time_stride, t = sc.roof_disp_in.x.map((_, i) => i * dt);
  /* X and Y side by side; each source in its own colour, the residual drift as the thin dotted line */
  const line = (x, k, name, color, dash, width, mode) => ({ x, y: stories, xaxis: k === "x" ? "x" : "x2", yaxis: k === "x" ? "y" : "y2", name, mode, line: { color, dash, width }, marker: { size: 6, color } });
  const drift = [];
  for (const k of ["x", "y"]) {
    if (o) drift.push(line(o.story_drift[`peak_${k}`], k, "OpenSees peak", opsLine(), "solid", 2.6, "lines+markers"), line(o.story_drift[`residual_${k}`].map(Math.abs), k, "OpenSees residual", opsLine(), "dot", 1.4, "lines"));
    if (ref && !o) drift.push(line(ref[`peak_${k}`], k, `${original} peak`, T().zero, "solid", 1.6, "lines"));
    drift.push(line(sc.story_drift[`peak_${k}`], k, "SeisFrame-LSTM peak", predLine(), DASH, 2.6, "lines+markers"), line(sc.story_drift[`residual_${k}`].map(Math.abs), k, "SeisFrame-LSTM residual", predLine(), "dot", 1.4, "lines"));
  }
  Plotly.newPlot("pDrift", drift, layout({ xaxis: axis("Drift X (%)", { domain: [0, 0.47], rangemode: "tozero" }), xaxis2: axis("Drift Y (%)", { domain: [0.53, 1], anchor: "y2", rangemode: "tozero" }),
    yaxis: axis("Story", { dtick: 1 }), yaxis2: axis("", { dtick: 1, anchor: "x2", matches: "y", showticklabels: false }) }), PLOT);
  /* roof X above roof Y, sharing the time axis */
  const roof = (y, k, name, color, dash) => ({ x: t, y, xaxis: "x", yaxis: k === "x" ? "y" : "y2", name: `${name} ${k.toUpperCase()}`, line: { color, dash, width: 1.4 } });
  Plotly.newPlot("pRoof", ["x", "y"].flatMap((k) => [...(o ? [roof(o.roof_disp_in[k], k, "OpenSees", opsLine(), "solid")] : []), roof(sc.roof_disp_in[k], k, "SeisFrame-LSTM", predLine(), DASH)]),
    layout({ xaxis: axis("Time (s)", { anchor: "y2" }), yaxis: axis("Roof X (in)", { domain: [0.54, 1] }), yaxis2: axis("Roof Y (in)", { domain: [0, 0.46], anchor: "x" }), shapes: [timeLine()] }), PLOT);
  if (sc.ground_motion) {
    const g = sc.ground_motion, tg = g.x_g.map((_, i) => i * g.dt * g.stride);
    Plotly.newPlot("pGM", [{ x: tg, y: g.x_g, name: "X", line: { color: inputLine(0), width: 1 } }, { x: tg, y: g.y_g, name: "Y", line: { color: inputLine(1), width: 1 } }],
      layout({ xaxis: axis("Time (s)"), yaxis: axis("Acceleration (g)"), shapes: [timeLine()] }), PLOT);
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

/* ------------------------------------------------------------------------------------------------ cross sections */
/* The server lays every section out with the structural code's own rules (seisframe_studio/sections.py); the page only
   draws it. Lengths are in inches from the lower left corner of the section. */
const sectionError = (err) => (err.message.startsWith("unknown request") ? "this window was opened before cross sections were added; close SeisFrame Studio and open it again" : err.message);
async function loadSections(projectId) {
  S.sections = null;
  if (!S.model) return;
  let found = null;
  try { found = await api(`/api/project/${encodeURIComponent(projectId)}/sections`); } catch (err) { found = { error: sectionError(err) }; }
  if (S.projectId !== projectId) return;                /* another project was opened meanwhile */
  S.sections = found; renderProps(); hingeSection();
  if ($("sectionsWait")) showSections();                /* the schedule was opened while they were being read */
}
function sectionOf(k) { return S.sections && S.sections.sections ? S.sections.sections[S.sections.member_section[k]] : null; }
function sectionNames(d, kind) {
  const legs = d.stirrup_legs_by_direction, [lb, lh] = legs ? [legs.across_b_face, legs.across_h_face] : [d.stirrup_legs, d.stirrup_legs];
  return { size: `${d.b_in} × ${d.h_in} in`,
    bars: kind === "column" ? `${d.top_bars + d.bot_bars + 2 * d.side_bars} #${d.bar_size}` : `${d.top_bars} + ${d.bot_bars} #${d.bar_size}`,
    ties: `#${d.stirrup_bar_size} hoops, ${lb === lh ? lb : `${lb} and ${lh}`} legs @\u00a0${d.stirrup_spacing_in}\u00a0in` };
}
const SLAB_STUB = 9;                                    /* length of slab drawn beside a beam, up to its break line */
function sectionExtent(L) {
  const side = (name) => (L.slab && L.slab.sides.includes(name) ? SLAB_STUB : 0);
  return { left: side("left"), right: side("right"), width: L.b + side("left") + side("right"), height: L.h };
}
/* one section at ``s`` pixels per inch; ``full`` adds its dimensions */
function sectionSvg(L, s, full) {
  const e = sectionExtent(L), pad = full ? { l: 34.5, r: L.slab ? 20 + 7.2 * `${L.slab.t} in`.length : 8, t: 6.5, b: 30 } : { l: 1.5, r: 2, t: 1.5, b: 1.5 };
  const W = e.width * s + pad.l + pad.r, H = L.h * s + pad.t + pad.b, n = (v) => v.toFixed(2);
  const X = (x) => pad.l + (x + e.left) * s, Y = (y) => pad.t + (L.h - y) * s, P = (x, y) => `${n(X(x))} ${n(Y(y))}`;
  /* concrete: the slab ends in a break line, because it goes on */
  const cut = (x, from, to) => [[0, 0], [0, 0.34], [0.8, 0.44], [-0.8, 0.56], [0, 0.66], [0, 1]].map(([dx, f]) => P(x + dx, from + (to - from) * f)).join(" L");
  let outline = `M${P(0, 0)} L${P(L.b, 0)}`;
  if (L.slab) {
    const low = L.h - L.slab.t;
    outline += e.right ? ` L${P(L.b, low)} L${cut(L.b + e.right, low, L.h)}` : ` L${P(L.b, L.h)}`;
    outline += e.left ? ` L${cut(-e.left, L.h, low)} L${P(0, low)}` : ` L${P(0, L.h)}`;
  } else outline += ` L${P(L.b, L.h)} L${P(0, L.h)}`;
  /* the hoop, and its two 135-degree hooks round the upper left bar */
  const h = L.hoop, r = h.bend_in + h.d / 2, w = n(Math.max(h.d * s, 1)), cx = h.x0 + h.d + h.bend_in, cy = h.y1 - h.d - h.bend_in, c = Math.SQRT1_2;
  const detail = s >= 3;
  const hooks = detail ? `<path d="M${P(cx - r, cy)} A${n(r * s)} ${n(r * s)} 0 0 0 ${P(cx - r * c, cy - r * c)} L${P(cx - r * c + h.tail_in * c, cy - r * c - h.tail_in * c)}
    M${P(cx, cy + r)} A${n(r * s)} ${n(r * s)} 0 0 1 ${P(cx + r * c, cy + r * c)} L${P(cx + r * c + h.tail_in * c, cy + r * c - h.tail_in * c)}"/>` : "";
  /* crossties: past the side of their two bars and hooked round each, the hooks turned away from the hoop's own; across
     the h faces the same shape, turned. One that holds no bar of the outer row is a straight leg, dashed if it meets none. */
  const ties = L.ties.map((t) => {
    const turned = t.along === "b", at = (p, q) => (turned ? P(q, p) : P(p, q)), rho = (turned ? 1 : -1) * (L.bar_d / 2 + t.d / 2), R = n(Math.abs(rho) * s);
    const [a, b] = [t.from, t.to].map(([x, y]) => (turned ? [y, x] : [x, y]));
    if (!t.holds) return `<path class="loose" d="M${at(a[0], h.y1 - h.d)} L${at(b[0], h.y0 + h.d)}"/>`;
    if (t.holds === "inner") return `<path d="M${at(a[0] + rho, h.y1 - h.d)} L${at(b[0] + rho, h.y0 + h.d)}"/>`;
    if (!detail) return `<path d="M${at(a[0], a[1])} L${at(b[0], b[1])}"/>`;
    const hook = (m, up, k) => {
      const f = k.turn * Math.PI / 180, p = [m[0] + rho * Math.cos(f), m[1] + up * Math.abs(rho) * Math.sin(f)];
      return { p, tail: [p[0] - Math.sign(rho) * k.tail_in * Math.sin(f), p[1] + up * k.tail_in * Math.cos(f)] };
    };
    const u = hook(a, 1, t.hooks[0]), v = hook(b, -1, t.hooks[1]);
    return `<path d="M${at(...u.tail)} L${at(...u.p)} A${R} ${R} 0 0 0 ${at(a[0] + rho, a[1])} L${at(b[0] + rho, b[1])} A${R} ${R} 0 0 0 ${at(...v.p)} L${at(...v.tail)}"/>`;
  }).join("");
  const bars = L.bars.map(([x, y]) => `<circle cx="${n(X(x))}" cy="${n(Y(y))}" r="${n(Math.max(L.bar_d * s / 2, 1.3))}"/>`).join("");
  /* dimensions with the oblique ticks of a structural drawing */
  let dims = "";
  if (full) {
    const tick = (x, y) => `M${n(x - 3)} ${n(y + 3)} L${n(x + 3)} ${n(y - 3)}`;
    const flat = (x1, x2, y, text) => `<path d="M${n(x1 - 4)} ${n(y)} H${n(x2 + 4)} ${tick(x1, y)} ${tick(x2, y)}"/><text x="${n((x1 + x2) / 2)}" y="${n(y + 15)}" text-anchor="middle">${text}</text>`;
    const tall = (y1, y2, x, text, side) => `<path d="M${n(x)} ${n(y1 - 4)} V${n(y2 + 4)} ${tick(x, y1)} ${tick(x, y2)}"/>${side > 0
      ? `<text x="${n(x + 7)}" y="${n((y1 + y2) / 2 + 4)}">${text}</text>`
      : `<text transform="translate(${n(x - 7)} ${n((y1 + y2) / 2)}) rotate(-90)" text-anchor="middle">${text}</text>`}`;
    const axis = (name) => (L.kind === "column" ? `, along ${name}` : "");
    dims = `<g class="dims">${flat(X(0), X(L.b), Y(0) + 12, `${L.b} in${axis("Y")}`)}${tall(Y(L.h), Y(0), X(-e.left) - 11, `${L.h} in${axis("X")}`, -1)}${
      L.slab ? tall(Y(L.h), Y(L.h - L.slab.t), X(L.b + e.right) + 11, `${L.slab.t} in`, 1) : ""}</g>`;
  }
  return `<svg class="section" width="${n(W)}" height="${n(H)}" viewBox="0 0 ${n(W)} ${n(H)}" role="img" aria-label="${L.kind === "column" ? "Column" : "Beam"} cross section, ${L.b} by ${L.h} inches, ${L.bars.length} bars, ${L.ties.length} crossties">
    <path class="concrete" d="${outline} Z"/>
    <g class="ties" stroke-width="${w}">${ties}<rect x="${n(X(h.x0 + h.d / 2))}" y="${n(Y(h.y1 - h.d / 2))}" width="${n((h.x1 - h.x0 - h.d) * s)}" height="${n((h.y1 - h.y0 - h.d) * s)}" rx="${n(r * s)}"/>${hooks}</g>
    <g class="bars">${bars}</g>${dims}</svg>`;
}
/* the largest scale that keeps a section inside a box of pixels */
function sectionScale(L, width, height, most) { const e = sectionExtent(L); return Math.min(width / e.width, height / e.height, most || 9); }
function rowText(rows) { return rows.per_layer.map((n, i) => `${n} bar${n > 1 ? "s" : ""} at ${rows.offsets_in[i]} in`).join(", "); }
const LEAST_DEPTH = "The rows are drawn at the least depth the design code allows; the build moves them deeper where crossing bars meet.";
function memberRowsHtml(k) {
  const x = sectionOf(k), L = x && x.layout;
  if (!L || L.error) return "";
  return `${L.rows ? `<span>Top rows</span><span>${rowText(L.rows.top)} from the top</span><span>Bottom rows</span><span>${rowText(L.rows.bottom)} from the bottom</span>` : ""}
      <span>Clear cover</span><span>${fmt(L.cover_in, 2)} in ${L.rows ? "beside" : "outside"} the hoop</span>`;
}
function memberSectionHtml(k) {
  if (!S.sections) return `<p class="note">Drawing the cross section…</p>`;
  const x = sectionOf(k), L = x && x.layout;
  if (!L || L.error) return `<p class="note">The cross section cannot be drawn: ${esc((L && L.error) || S.sections.error || "no layout")}.</p>`;
  const notes = [...L.notes];
  if (L.rows_from === "rule") notes.push("This building was built before the Studio kept its bar rows, so they are drawn at the least depth the design code allows. Building it again keeps the real ones.");
  return `<figure class="section-figure">${sectionSvg(L, sectionScale(L, 272, 220, 7.5), true)}</figure>${notes.map((t) => `<p class="note">${esc(t)}</p>`).join("")}`;
}
/* the small section beside the name of the selected hinge; it opens the large one */
function hingeSection() {
  const el = $("hSection"), x = el && S.hinge ? sectionOf(S.hinge.member) : null;
  if (!el) return;
  el.hidden = !x || !!x.layout.error;
  if (!el.hidden) el.innerHTML = sectionSvg(x.layout, sectionScale(x.layout, 62, 54), false);
}
/* every section of the building at one scale, upper stories above */
function showSections() {
  if (!S.sections || !S.sections.sections) {
    modal("Cross sections of the members", `<div class="note">${!S.model ? "Open a building first." : S.sections ? `The cross sections cannot be drawn: ${esc(S.sections.error)}.` : `<span id="sectionsWait">Reading the bar rows of this building…</span>`}</div>`, `<button data-act="close">Close</button>`);
    return;
  }
  const all = S.sections.sections, good = all.filter((x) => !x.layout.error);
  const kinds = [["frame", "column", null, "Frame columns"], ["frame", "beam", "x", "Frame beams along X"], ["frame", "beam", "y", "Frame beams along Y"],
    ["gravity", "column", null, "Gravity columns"], ["gravity", "beam", "x", "Gravity beams along X"], ["gravity", "beam", "y", "Gravity beams along Y"]]
    .filter(([sys, kind, ax]) => all.some((x) => x.system === sys && x.kind === kind && x.axis === ax));
  const bands = [...new Set(all.map((x) => x.band))].sort().reverse();
  const s = Math.min(4.6, 158 / Math.max(...good.map((x) => sectionExtent(x.layout).width)));
  const find = (band, [sys, kind, ax]) => all.find((x) => x.band === band && x.system === sys && x.kind === kind && x.axis === ax);
  const stories = (x) => `${x.stories.length > 1 ? "Stories" : "Story"} ${storyRange(x.stories[0], x.stories[x.stories.length - 1])}`;
  const rows = bands.map((band) => {
    const cells = kinds.map((kind) => find(band, kind)), some = cells.find(Boolean);
    return `<tr class="draw"><th rowspan="2" scope="row">${stories(some)}</th>${cells.map((x) => `<td>${!x ? "" : x.layout.error ? "" : sectionSvg(x.layout, s, false)}</td>`).join("")}</tr>
      <tr class="say">${cells.map((x) => { if (!x) return "<td></td>"; const t = sectionNames(x.design, x.kind);
        return `<td><b>${t.size}</b><br>${t.bars}<br>${t.ties}${x.layout.error ? `<br>Not drawn: ${esc(x.layout.error)}` : ""}</td>`; }).join("")}</tr>`;
  }).join("");
  const notes = new Map();
  for (const x of good) for (const t of x.layout.notes) notes.set(t, [...(notes.get(t) || []), `${x.system} ${x.kind}s${x.axis ? ` along ${x.axis.toUpperCase()}` : ""}, ${stories(x).toLowerCase()}`]);
  const ruled = good.some((x) => x.layout.rows_from === "rule");
  modal("Cross sections of the members", `<div class="scale-key"><svg width="${(12 * s + 2).toFixed(1)}" height="9" aria-hidden="true"><path d="M1 1V8M1 4.5H${(12 * s + 1).toFixed(1)}M${(12 * s + 1).toFixed(1)} 1V8"/></svg>12 in. Every section is drawn at this scale.</div>
    <table class="schedule"><tr><th></th>${kinds.map(([, , , name]) => `<th scope="col">${name}</th>`).join("")}</tr>${rows}</table>
    ${ruled ? `<div class="note">This building was built before the Studio kept its bar rows, so beam rows are drawn at the least depth the design code allows.</div>` : ""}
    ${[...notes].map(([t, where]) => `<div class="note"><b>${esc(capital(where.join("; ")))}.</b> ${esc(t)}</div>`).join("")}`, `<button data-act="close">Close</button>`);
}
/* the section being typed: drawn for the row in use, again after every change */
function liveSection(inputs, slab, known) {
  const box = $("aSection"); let tie = null, asked = 0, timer = null;
  const design = (name) => {
    const d = {};
    for (const el of inputs) if (el.dataset.tie === name) d[el.dataset.field] = Number(el.value);
    if (d.legs_b !== undefined) d.stirrup_legs_by_direction = { across_b_face: d.legs_b, across_h_face: d.legs_h };
    return d;
  };
  const show = (L, d, notes) => {
    const [band, kind] = tie.split("__"), t = sectionNames(d, kind.endsWith("column") ? "column" : "beam"), row = inputs.find((x) => x.dataset.tie === tie).closest("tr");
    document.querySelectorAll("#aTable tr.in-use").forEach((x) => x.classList.remove("in-use")); row.classList.add("in-use");
    const [a, b] = band.slice(1).split("_").map(Number);
    box.innerHTML = `${L.error ? "" : sectionSvg(L, sectionScale(L, 150, 132, 5), false)}<figcaption><b>${capital(TIE_LABEL[kind] || kind)}, ${b > a ? "stories" : "story"} ${storyRange(a, b)}</b>
      ${L.error ? `<span>This section cannot be drawn: ${esc(L.error)}.</span>` : `<span>${t.size}</span><span>${t.bars}</span><span>${t.ties}</span>`}${notes.map((x) => `<span class="fine">${esc(x)}</span>`).join("")}</figcaption>`;
  };
  const draw = async () => {
    const turn = ++asked, kind = tieKind(tie), beam = kind.endsWith("beam"), band = tie.split("__")[0], d = design(tie);
    const same = inputs.every((el) => Number(el.value) === Number(el.dataset.was));
    const kept = same && known ? known.find((x) => x.tie === tie && x.axis !== "y" && !x.layout.error && x.layout.rows_from !== "rule") : null;
    if (kept) { show(kept.layout, d, [...(beam ? ["Beams along X. Rows of the beams along Y can lie at other depths."] : []), ...kept.layout.notes]); return; }
    const names = beam ? [`${band}__sfrs_column`, ...(kind === "gravity_beam" ? [`${band}__gravity_column`] : [])].filter((x) => inputs.some((el) => el.dataset.tie === x)) : [];
    let L;
    try { L = await api("/api/section", { kind: beam ? "beam" : "column", design: d, columns: names.map(design), slab_in: slab, sides: kind === "gravity_beam" ? ["left", "right"] : ["right"] }); }
    catch (err) { L = { error: sectionError(err) }; }
    if (turn === asked && box.isConnected) show(L, d, L.error ? [] : [...L.notes, ...(beam ? [LEAST_DEPTH] : [])]);
  };
  const use = (el) => { if (el.dataset.tie !== tie) { tie = el.dataset.tie; draw(); } };
  for (const el of inputs) for (const event of ["focus", "input"]) el.addEventListener(event, () => use(el));
  document.querySelectorAll("#aTable tr:not(.band)").forEach((row) => row.addEventListener("click", () => { const el = row.querySelector("input"); if (el) use(el); }));
  if (inputs.length) use(inputs[0]);
  return () => { clearTimeout(timer); timer = setTimeout(draw, 120); };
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
  if (!h || !S.model) { el.innerHTML = `<h4>No hinge is selected</h4><div class="note">Click a hinge (a coloured ball) or a member in the 3D view, or a row of the most plastic member ends in Results.</div>`; return; }
  const mm = S.model.members, k = h.member, axes = S.hingeAxes || [h], o = h.opensees;
  const choose = axes.length > 1 ? `<div class="seg" style="width:max-content;margin:0 0 12px" role="group" aria-label="Bending axis">${axes.map((x) =>
    `<button data-spring="${x.spring}" class="${x.spring === h.spring ? "on" : ""}">${esc(capital(x.axis))}</button>`).join("")}</div>` : "";
  const peak = (label, a, b) => `<tr><td>${label}</td><td class="num big pred-text">${fmt(a, 2)}</td>${o ? `<td class="num big ops-text">${fmt(b, 2)}</td>` : ""}</tr>`;
  el.innerHTML = `<button id="hSection" class="hinge-section" data-act="tab-props" title="Cross section, bars and ties" aria-label="Show the cross section in Properties" hidden></button><h4 style="font-size:19px">${capital(role(k))} ${mm.tag[k]}, end ${h.end === 1 ? "i" : "j"}</h4>
    <p class="note" style="margin-top:-4px">Level ${mm.level[k]}, ${mm.b_in[k]} × ${mm.h_in[k]} in, f'c ${mm.fc_ksi[k]} ksi${axes.length > 1 ? "" : `, ${esc(h.axis)}`}</p>${choose}
    <table class="grid peaks"><tr><th>Plastic rotation (mrad)</th><th class="num pred-text">SeisFrame-LSTM</th>${o ? '<th class="num ops-text">OpenSees</th>' : ""}</tr>
      ${peak("Peak", h.peak_plastic_mrad, o && o.peak_plastic_mrad)}${peak("Residual", h.residual_plastic_mrad, o && o.residual_plastic_mrad)}</table>
    ${o ? `<div class="kv" style="margin-top:10px"><span>Plastic NRMSE</span><span>${pct(o.plastic_nrmse)} of the recorded peak${o.past_1_mrad ? "" : " (recorded peak under 1 mrad: outside the class figures)"}</span>
      <span>R² against OpenSees</span><span>plastic ${fmt(o.plastic_r2, 3)}, M/My ${fmt(o.moment_r2, 3)}, IMK-replay M/My ${fmt(o.imk_moment_r2, 3)}</span></div>` : ""}
    <h4>Hysteresis</h4>${`<div class="keys"><span><i class="key pred"></i>IMK replay of the predicted rotation</span>${o ? KEY_OPS : ""}</div>`}<div class="plot tall" id="pLoop"></div>
    <h4>Moment history, M / My</h4>${keys(o)}<div class="plot" id="pHM"></div>
    <h4>Plastic rotation history (mrad)</h4>${keys(o)}<div class="plot" id="pHP"></div>
    <h4>Hinge properties</h4><div class="kv"><span>My + / –</span><span>${fmt(h.my_pos_kip_in, 0)} / ${fmt(h.my_neg_kip_in, 0)} kip-in</span>
      <span>θy + / –</span><span>${fmt(h.theta_y_mrad[0], 2)} / ${fmt(h.theta_y_mrad[1], 2)} mrad</span>
      <span>θp, θpc</span><span>${fmt(h.theta_p_mrad, 1)}, ${fmt(h.theta_pc_mrad, 1)} mrad</span>
      <span>Gravity M / My</span><span>${fmt(h.gravity_moment_ratio, 3)}</span></div>
    <div class="note" style="margin-top:14px">The loop is the predicted total rotation driven through this hinge's installed IMKPeakOriented material; the histories are the model's own outputs.${o ? `
      OpenSees is the recorded moment and rotation of this spring in run ${esc(o.run_id)}, as stored (plastic rotation = rotation – M / Ke).` : ""}</div>`;
  hingeSection();
  el.querySelectorAll("[data-spring]").forEach((b) => b.addEventListener("click", () => {
    S.hinge = axes.find((x) => x.spring === Number(b.dataset.spring)) || S.hinge; renderHinge();
  }));
  if (!window.Plotly) return;
  const t = h.m_pred.map((_, i) => i * h.dt);
  const recorded = (x, y) => (o ? [{ x, y, mode: "lines", name: "OpenSees", line: { color: opsLine(), width: 1.6 } }] : []);
  const model = (x, y, name, dash) => ({ x, y, mode: "lines", name, line: { color: predLine(), width: 1.5, dash } });
  Plotly.newPlot("pLoop", [...recorded(o && o.p_mrad, o && o.m), model(h.p_imk_mrad, h.m_imk, "IMK replay of SeisFrame-LSTM", DASH)],
    layout({ xaxis: axis("Plastic rotation (mrad)"), yaxis: axis("M / My") }), PLOT);
  Plotly.newPlot("pHM", [...recorded(t, o && o.m), model(t, h.m_pred, "SeisFrame-LSTM", DASH)], layout({ xaxis: axis("Time (s)"), yaxis: axis("M / My"), shapes: [timeLine()] }), PLOT);
  Plotly.newPlot("pHP", [...recorded(t, o && o.p_mrad), model(t, h.p_pred_mrad, "SeisFrame-LSTM", DASH)], layout({ xaxis: axis("Time (s)"), yaxis: axis("Plastic rotation (mrad)"), shapes: [timeLine()] }), PLOT);
}

/* ------------------------------------------------------------------------------------------------ timeline */
function setTime(t, playing) {
  if (!S.scene) return;
  const end = (S.scene.frames - 1) * frameDt();
  S.t = Math.max(0, Math.min(end, t));
  $("slider").value = Math.round(S.t / frameDt());
  $("clock").textContent = S.t.toFixed(2); put($("clockEnd"), `of ${end.toFixed(2)} s`);
  $("slider").setAttribute("aria-valuetext", `${S.t.toFixed(2)} seconds`);
  update();
  if (!playing || V.linesAt === undefined || Math.abs(S.t - V.linesAt) >= 0.5) { V.linesAt = S.t; moveTimeLines(); }
}
function setFrame(f) { if (S.scene) setTime(f * frameDt()); }
const PLAY_ICON = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 3.2v13.6L17 10z"/></svg>', PAUSE_ICON = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 3.5h3.6v13H5zM11.4 3.5H15v13h-3.6z"/></svg>';
function setPlaying(on) {
  S.playing = on && !!S.scene; V.last = undefined;
  $("play").innerHTML = S.playing ? PAUSE_ICON : PLAY_ICON; $("play").setAttribute("aria-label", S.playing ? "Pause" : "Play");
}

/* ------------------------------------------------------------------------------------------------ simulation strips */
function prepareSimulation() {
  /* first frame each member end passes 1 mrad, the count of such ends per frame, and the strip series */
  const sc = S.scene, n = sc.ends.length, limit = 255 / sc.plastic_scale_mrad, o = sc.opensees;
  const counts = (peak) => {
    const out = new Int32Array(sc.frames);
    for (let f = 0; f < sc.frames; f++) { let c = 0; for (let e = 0; e < n; e++) if (peak[f * n + e] > limit) c++; out[f] = c; }
    return out;
  };
  V.layers = null; V.yieldCount = counts(sc._peak); V.yieldCountOps = o ? counts(o._peak) : null;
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
/* The record in the foundation: four lanes on one time axis, the applied ground acceleration X and Y and the roof
   displacement X and Y, where the prediction is drawn over the OpenSees run when one is on file. The ground lanes share
   one vertical scale and so do the roof lanes. The part already played is drawn in full strength. */
const LANE = { head: 22, height: 32, foot: 22, gutter: 78, pad: 24 }, LANES_H = LANE.head + 4 * LANE.height + LANE.foot;
const LANES = [["Ground X", "acc", "x"], ["Ground Y", "acc", "y"], ["Roof X", "roof", "x"], ["Roof Y", "roof", "y"]];
const ON_NAVY = { text: "#f3f5f1", dim: "#a5b8cc", line: "#2c4a72", pred: "#ff8a1f", ops: "#62aeff" };
function laneSeries(kind) {
  const s = V.strip;
  if (kind === "acc") return s.acc ? [[s.acc, ON_NAVY.text, null, 1]] : [];
  return [...(s.opsRoof ? [[s.opsRoof, ON_NAVY.ops, null, 1.6]] : []), [s.roof, ON_NAVY.pred, s.opsRoof ? [6, 2] : null, 1.5]];
}
function laneX(t, w) { return LANE.gutter + 1 + t / V.strip.end * (w - LANE.gutter - LANE.pad - 2); }
/* Every sample is drawn: within each pixel column the line spans the smallest and largest sample, so no peak is lost. */
function drawTrace(ctx, series, k, x0, span, mid, half, end, density) {
  const values = series[k], y = (v) => mid - v / series.peak * half;
  let column = -1, lo = 0, hi = 0, last = 0, started = false;
  const flush = () => {
    if (column < 0) return;
    const px = x0 + column / density;
    if (!started) { ctx.moveTo(px, y(hi)); started = true; } else ctx.lineTo(px, y(hi));
    if (hi !== lo) { ctx.lineTo(px, y(lo)); ctx.lineTo(px, y(last)); }
  };
  ctx.beginPath();
  for (let i = 0; i < values.length; i++) {
    const c = Math.min(span * density, Math.floor((i * series.dt / end) * span * density));
    if (c !== column) { flush(); column = c; lo = hi = values[i]; } else { lo = Math.min(lo, values[i]); hi = Math.max(hi, values[i]); }
    last = values[i];
  }
  flush();
  ctx.stroke();
}
/* The lanes drawn once for a width and pixel density: faint (still to come) and full (played). */
function laneLayers(w, ratio) {
  const name = `${w}|${ratio}`;
  V.layers = V.layers || {};
  if (V.layers[name]) return V.layers[name];
  const make = (alpha) => {
    const c = document.createElement("canvas"); c.width = Math.round(w * ratio); c.height = Math.round(LANES_H * ratio);
    const ctx = c.getContext("2d"); ctx.scale(ratio, ratio); ctx.lineJoin = "round"; ctx.globalAlpha = alpha;
    const x0 = laneX(0, w), span = laneX(V.strip.end, w) - x0;
    LANES.forEach(([, kind, k], i) => {
      const mid = LANE.head + (i + 0.5) * LANE.height, half = LANE.height / 2 - 1.5;
      for (const [series, color, dash, width] of laneSeries(kind)) {
        ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []);
        drawTrace(ctx, series, k, x0, span, mid, half, V.strip.end, ratio);
      }
    });
    return c;
  };
  return (V.layers[name] = { faint: make(0.36), full: make(1) });
}
function drawLanes(ctx, w, ratio) {
  const layers = laneLayers(w, ratio), end = V.strip.end, cx = laneX(S.t, w), bottom = LANE.head + 4 * LANE.height;
  ctx.font = `13px ${UI}`; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillStyle = ON_NAVY.dim;
  LANES.forEach(([label], i) => {
    const mid = LANE.head + (i + 0.5) * LANE.height;
    ctx.fillText(label, 10, mid + 1);
    ctx.strokeStyle = ON_NAVY.line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(LANE.gutter, mid); ctx.lineTo(w - LANE.pad, mid); ctx.stroke();
  });
  const step = end <= 12 ? 2 : end <= 32 ? 5 : end <= 80 ? 10 : 20;
  ctx.font = `12px ${UI}`; ctx.textAlign = "center";
  for (let t = 0; t <= end + 1e-6; t += step) {
    const x = laneX(t, w);
    ctx.beginPath(); ctx.moveTo(x, bottom); ctx.lineTo(x, bottom + 5); ctx.stroke();
    ctx.fillText(t + step > end + 1e-6 ? `${t} s` : String(t), x, bottom + 14);
  }
  ctx.drawImage(layers.faint, 0, 0, w, LANES_H);
  ctx.save(); ctx.beginPath(); ctx.rect(0, 0, cx, LANES_H); ctx.clip(); ctx.drawImage(layers.full, 0, 0, w, LANES_H); ctx.restore();
  /* the time line, with a dot at each value it reads */
  ctx.strokeStyle = ON_NAVY.text; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(cx, 12); ctx.lineTo(cx, bottom + 4); ctx.stroke();
  ctx.fillStyle = ON_NAVY.text; ctx.beginPath(); ctx.moveTo(cx - 6, 5); ctx.lineTo(cx + 6, 5); ctx.lineTo(cx, 14); ctx.fill();
  LANES.forEach(([, kind, k], i) => {
    const mid = LANE.head + (i + 0.5) * LANE.height, half = LANE.height / 2 - 1.5;
    for (const [series, color] of laneSeries(kind)) {
      const v = series[k][Math.min(series[k].length - 1, Math.round(S.t / series.dt))];
      ctx.fillStyle = color; ctx.strokeStyle = "#0b2545"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(cx, mid - v / series.peak * half, 3.6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    }
  });
  ctx.textBaseline = "alphabetic"; ctx.textAlign = "left"; ctx.lineWidth = 1;
}
function drawHud() {
  const c = $("hud"), on = !!(S.scene && V.strip);
  c.hidden = !on; $("lanesEmpty").hidden = on;
  if (!on) return;
  const ratio = window.devicePixelRatio || 1, w = $("lanes").clientWidth;
  const W = Math.round(w * ratio), H = Math.round(LANES_H * ratio);
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; V.layers = null; }
  const ctx = c.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, w, LANES_H);
  drawLanes(ctx, w, ratio);
}

/* ------------------------------------------------------------------------------------------------ recording */
/* A recording is rendered by its own off-screen renderer at 1920 x 1080 from the view's camera, then the title, the
   strips and the legend are drawn over it; the window's own view is not resized. */
const REC_W = 1920, REC_H = 1080, REC_TEXT = 1.45, REC_HEAD = 62, REC_TOP = Math.round(REC_HEAD * REC_TEXT), REC_VIEW_H = REC_H - REC_TOP - Math.round(LANES_H * REC_TEXT);
function composite() {
  const r = V.rec, ctx = r.ctx, cam = r.camera, w = REC_W / REC_TEXT, h = REC_VIEW_H / REC_TEXT;
  /* The recording has a wider picture than the window. It keeps the window's viewpoint and everything the window's view
     holds, fitted in the room beside the selected hinge's loops. */
  const live = V.live && !$("live").hidden ? V.live : null, gap = 14, liveScale = live ? Math.min(1, (h - 2 * gap) / live.height) : 0;
  const room = REC_W - (live ? (LIVE_W * liveScale + gap) * REC_TEXT : 0), widen = Math.max(1, REC_VIEW_H * V.camera.aspect / room);
  cam.position.copy(V.camera.position); cam.quaternion.copy(V.camera.quaternion); cam.up.copy(V.camera.up);
  cam.fov = 2 * THREE.MathUtils.radToDeg(Math.atan(widen * Math.tan(THREE.MathUtils.degToRad(V.camera.fov / 2))));
  cam.setViewOffset(REC_W, REC_VIEW_H, (REC_W - room) / 2, 0, REC_W, REC_VIEW_H);
  const names = [V.main, V.twin].filter((x) => x && x.label).map((x) => [x.label, x.label.center.y, x.label.material.opacity]);
  for (const [label] of names) { label.center.y = 0.5; label.material.opacity = 1; }          /* nothing covers them here */
  r.renderer.render(V.scene, cam);
  for (const [label, y, opacity] of names) { label.center.y = y; label.material.opacity = opacity; }
  const grad = ctx.createLinearGradient(0, REC_TOP, 0, REC_TOP + REC_VIEW_H);
  grad.addColorStop(0, T().bgTop); grad.addColorStop(1, T().bgBottom);
  ctx.fillStyle = grad; ctx.fillRect(0, REC_TOP, REC_W, REC_VIEW_H);
  ctx.drawImage(r.renderer.domElement, 0, REC_TOP);
  const mo = S.run.run.motion, g = S.model.geometry;
  const text = (t, x, y, font, color, align) => { ctx.font = `${font} ${UI}`; ctx.fillStyle = color; ctx.textAlign = align || "left"; ctx.fillText(t, x, y); };
  const panel = (x, y, width, height) => { ctx.fillStyle = T().panel; ctx.fillRect(x, y, width, height); ctx.strokeStyle = T().border; ctx.lineWidth = 1; ctx.strokeRect(x, y, width, height); };
  ctx.save(); ctx.scale(REC_TEXT, REC_TEXT);
  /* the title bar: the building and its motion on the left, what is drawn and how on the right */
  panel(-1, -1, w + 2, REC_HEAD + 1);
  text(S.model.design_id, 26, 28, "600 20px", T().font);
  text(`${g.NUM_BAY_X} × ${g.NUM_BAY_Y} bays, ${g.NUM_FLOOR} stories. ${S.motion ? ev(S.motion.row.event) + ", " : ""}${mo.record_x} + ${mo.record_y} ×${Number(mo.scale_x).toFixed(2)}`, 26, 49, "13px", T().dim);
  text(describeSource(false), w - 26, 28, "600 15px", T().font, "right");
  text(`${S.groundOn ? "Ground and building" : "Building"} motion drawn at ×${S.dScale}. Floor marks are 10 ft apart.`, w - 26, 49, "13px", T().dim, "right");
  ctx.translate(0, REC_HEAD);
  if (live) { ctx.save(); ctx.translate(w - gap - LIVE_W * liveScale, gap); ctx.scale(liveScale, liveScale); paintLive(ctx, live); ctx.restore(); }
  /* the hinge colours, on the foundation as in the window */
  const stops = S.colorBy === "moment" ? MOMENT_RAMP : PLASTIC_RAMP, lg = ctx.createLinearGradient(26, 0, 294, 0);
  stops.forEach((c, i) => lg.addColorStop(i / (stops.length - 1), c));
  const hi = S.colorBy === "moment" ? S.scene.moment_bound : S.scene.plastic_scale_mrad;
  panel(-1, h - 74, 321, 76);
  text($("colorBy").selectedOptions[0].text, 26, h - 52, "600 13px", T().font);
  ctx.fillStyle = lg; ctx.fillRect(26, h - 43, 268, 12);
  text((S.colorBy === "moment" ? 0 : 1).toFixed(1), 26, h - 14, "13px", T().font);
  text(`${hi.toFixed(1)}${S.colorBy === "moment" ? "" : " mrad"}`, 294, h - 14, "13px", T().font, "right");
  /* the foundation, as in the window: the clock, the lanes and the values at the time line */
  ctx.translate(0, h);
  ctx.fillStyle = THEME === "dark" ? "#061529" : "#0b2545"; ctx.fillRect(0, 0, w, LANES_H + 1);
  text(S.t.toFixed(2), 26, 88, "300 44px", ON_NAVY.text); text(`s, at ${$("speed").value}× speed`, 26, 112, "13px", ON_NAVY.dim);
  const left = 160, right = 300;
  ctx.save(); ctx.translate(left, 0); drawLanes(ctx, w - left - right, REC_TEXT); ctx.restore();
  const s = V.strip, o = s.opsRoof, at = (series, k) => series[k][Math.min(series[k].length - 1, Math.round(S.t / series.dt))];
  const row = (i) => LANE.head + (i + 0.5) * LANE.height + 5, a = w - 140, b = w - 50;
  text("SeisFrame", a, 16, "12px", "#ff9a3d", "right"); if (o) text("OpenSees", b, 16, "12px", "#7dbcff", "right");
  ["x", "y"].forEach((k, i) => {
    if (s.acc) { text(plain(at(s.acc, k), 3), a, row(i), "15px", ON_NAVY.text, "right"); text("g", a + 7, row(i), "12px", ON_NAVY.dim); }
    text(plain(at(s.roof, k), 2), a, row(i + 2), "15px", "#ff9a3d", "right"); if (o) text(plain(at(o, k), 2), b, row(i + 2), "15px", "#7dbcff", "right");
    text("in", (o ? b : a) + 7, row(i + 2), "12px", ON_NAVY.dim);
  });
  text(String(V.yieldCount[S.frame]), a, LANES_H - 6, "13px", "#ff9a3d", "right"); if (o) text(String(V.yieldCountOps[S.frame]), b, LANES_H - 6, "13px", "#7dbcff", "right");
  text("past 1 mrad", a - 44, LANES_H - 6, "12px", ON_NAVY.dim, "right");
  ctx.restore();
}
function startRecording() {
  if (!S.scene || V.rec) return;
  const canvas = document.createElement("canvas");
  canvas.width = REC_W; canvas.height = REC_H;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1); renderer.setSize(REC_W, REC_VIEW_H, false);
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const camera = V.camera.clone(); camera.aspect = REC_W / REC_VIEW_H; camera.updateProjectionMatrix();
  const type = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((m) => MediaRecorder.isTypeSupported(m));
  const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 20e6 });
  const chunks = [];
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  recorder.onstop = () => { renderer.dispose(); offerRecording(new Blob(chunks, { type: "video/webm" })); };
  V.rec = { canvas, ctx: canvas.getContext("2d"), recorder, renderer, camera };
  composite();
  recorder.start(1000);
  setTime(0); setPlaying(true);
  $("recordLabel").textContent = "Stop"; $("record").classList.add("rec");
  message(`recording at ${$("speed").value}× until the end of the record; keep this window visible`);
}
function finishRecording() {
  if (!V.rec) return;
  const r = V.rec; V.rec = null;
  setPlaying(false);
  r.recorder.stop();
  $("recordLabel").textContent = "Record"; $("record").classList.remove("rec");
  message("recording finished: save it or discard it");
}
/* A finished recording stays in this window's memory until the user chooses: Save writes ONE MP4 into the run's
   folder, Discard (or closing the dialog) drops it. Nothing is written to disk before Save. */
function offerRecording(blob) {
  const url = URL.createObjectURL(blob), project = S.projectId, run = S.runId;
  const drop = () => { URL.revokeObjectURL(url); closeModal(); message("recording discarded; nothing was saved"); };
  modal("Recording ready: save it?", `<video src="${url}" controls autoplay muted loop></video>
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
  S.projectId = projectId; S.sections = null;           /* never the last building's sections under this one */
  S.project = await api(`/api/project/${encodeURIComponent(projectId)}`);
  if (V.rec) finishRecording();
  S.model = S.project.model || null; S.run = S.scene = null; S.runId = null; S.selected = null; S.hinge = null; S.hingeAxes = null;
  V.strip = null; S.t = 0; S.source = "pred"; markSource(false);
  S.recorded = null;
  if (S.model) { try { S.recorded = await api(`/api/project/${encodeURIComponent(projectId)}/recorded`); } catch (err) { S.recorded = null; } }
  setPlaying(false); $("play").disabled = $("slider").disabled = $("record").disabled = true;
  S.frame = 0; $("slider").max = 0; $("slider").value = 0; $("clock").textContent = "0.00"; put($("clockEnd"), "s");
  loadSections(projectId);                              /* read beside the rest: the record of an accepted design takes a few seconds */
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
  markSource(!!sc.opensees);
  prepareSimulation();
  const mo = data.run.motion, row = (S.motions || []).find((x) => x.record_x === mo.record_x && x.record_y === mo.record_y);
  if (row) S.motion = { row, record_x: mo.record_x, record_y: mo.record_y, scale: mo.scale_x, scale_y: mo.scale_y,
    preview: { peak_g: mo.peak_g, duration_sec: (mo.samples - 1) * mo.dt_sec, rows: data.run.rows } };
  S.selected = null; S.hinge = null; S.hingeAxes = null;
  $("slider").max = sc.frames - 1; $("play").disabled = $("slider").disabled = $("record").disabled = false;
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
    $("stJob").innerHTML = `<span class="job">${esc(label)}: ${esc(last || job.status)}</span>`;
    if (job.status === "done") { delete S.jobs[id]; $("stJob").textContent = `${label}: done in ${job.seconds} s`; done(job.result); }
    else if (job.status === "failed") {
      delete S.jobs[id];
      $("stJob").innerHTML = `<span class="err">${esc(label)} failed</span>`; message("");
      const text = (job.error || "").replace(/^[A-Za-z]*Error: /, "");
      const parts = [...new Set(text.split(/;\s*/).map((s) => s.trim()).filter(Boolean))];
      modal(`${capital(label)}: not done`, `<div class="warnings"><b>The ${label.startsWith("predict") ? "prediction" : "structural code"} refused it:</b><ul>${parts.slice(0, 12).map((p) => `<li>${esc(p)}</li>`).join("")}</ul></div>
        <div class="note">Nothing was changed: the open project is as it was.</div>`, `<button data-act="close">Close</button>`);
    }
    else setTimeout(tick, 700);
  };
  tick();
}

/* ------------------------------------------------------------------------------------------------ modals */
function modal(title, body, foot) { document.querySelector("#modal header button").onclick = null; $("modalTitle").textContent = title; $("modalBody").innerHTML = body; $("modalFoot").innerHTML = foot || "";
  const box = $("modal").firstElementChild; box.classList.toggle("narrow", !/<table|<video|nTies/.test(body)); box.classList.toggle("wide", body.includes('class="choose"'));
  $("modalBody").scrollTop = 0; $("modal").classList.add("on"); }
function closeModal() { $("modal").classList.remove("on"); }

async function chooseBuilding() {
  if (!S.buildings) S.buildings = await api("/api/buildings");
  const stories = [...new Set(S.buildings.map((b) => b.stories))].sort((a, b) => a - b);
  modal("New project from an accepted design", `
    <div class="note">The model's <b>${S.status.buildings.train}</b> training and <b>${S.status.buildings.validation}</b> validation buildings${S.status.buildings.test ? `, and the <b>${S.status.buildings.test}</b> held-out test buildings (never seen in training or used to choose the model; scored once, then opened here)` : ". The held-out test buildings are not listed"}.
      Building one runs the structural code on this computer: saved design → OpenSees model → gravity → modes (about 1 s to 1 min).</div>
    <div class="filters"><input id="fText" placeholder="Search design id"> <select id="fSplit"><option value="">All splits</option><option>train</option><option>validation</option>${S.status.buildings.test ? "<option>test</option>" : ""}</select>
      <select id="fStories"><option value="">Any stories</option>${stories.map((s) => `<option>${s}</option>`).join("")}</select>
      <select id="fSite"><option value="">Any site</option><option value="0.4">SDS 0.40</option><option value="0.75">SDS 0.75</option><option value="1">SDS 1.00</option></select>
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
    <div class="choose"><div>${S.recorded && S.recorded.cases.length ? `<h4>Recorded OpenSees cases of this building</h4>
      <div class="note">Choose one to run SeisFrame-LSTM under the same two records and exact scale factors as a stored OpenSees run of ${esc(S.recorded.design_id)}; the prediction is then shown beside it.</div>
      <div class="table-wrap" style="max-height:22vh"><table class="grid" id="mRec"><tr><th>Run</th><th>Earthquake</th><th>Intensity</th><th class="num">Scale X / Y</th><th class="num">Length (s)</th><th>Split</th></tr>
        ${S.recorded.cases.map((c, i) => `<tr data-c="${i}"><td>${esc(c.run_id)}</td><td>${esc(ev(c.event))}</td><td>${esc(c.intensity || "")}</td><td class="num">${fmt(c.scale_x, 4)} / ${fmt(c.scale_y, 4)}</td><td class="num">${fmt(c.duration_sec, 1)}</td><td><span class="tag ${c.split}">${c.split}</span></td></tr>`).join("")}</table></div>
      <h4>All record pairs</h4>`
      : S.recorded && S.recorded.reason ? `<div class="note"><span class="tag ops">OpenSees</span> no recorded cases: ${esc(S.recorded.reason)}.</div>` : ""}
    <div class="table-wrap" style="max-height:42vh"><table class="grid" id="mTable"><tr><th>Earthquake</th><th class="num">Year</th><th class="num">M</th><th class="num">Rrup (km)</th><th>Station</th><th class="num">dt (s)</th><th>Split</th><th class="num">Scales used</th><th class="num">Runs</th></tr>
      ${S.motions.map((m, i) => `<tr data-i="${i}"><td>${esc(ev(m.event))}</td><td class="num">${m.event_year || ""}</td><td class="num">${m.magnitude ?? ""}</td><td class="num">${fmt(m.rrup_km, 1)}</td><td>${esc(m.station || "")}</td><td class="num">${m.dt_sec}</td><td><span class="tag ${m.split.split(" ")[0]}">${m.split}</span></td><td class="num">${fmt(m.scale_range[0], 2)}–${fmt(m.scale_range[1], 2)}</td><td class="num">${m.runs}</td></tr>`).join("")}</table></div>
    </div><div><h4 id="mName">Select a record pair.</h4>
      <div class="scale-row"><label>Scale X <input id="mSX" type="number" step="0.05" min="0.05" value="1"></label>
      <label>Scale Y <input id="mSY" type="number" step="0.05" min="0.05" value="1"></label><label><input id="mSame" type="checkbox" checked> Same for both</label></div>
      <div id="mInfo"></div>
    <div id="mWarn"></div>
    <div id="mCharts" hidden><div><h4>Acceleration (g)</h4><div class="keys" style="margin:8px 0 0">${XY_KEYS()}</div><div class="plot" id="pPrevA"></div></div>
      <div><h4>5 % damped spectra (g)</h4><div class="keys" style="margin:8px 0 0">${XY_KEYS()}${S.model ? `<span><i class="key faint"></i>The building's first two periods</span>` : ""}</div><div class="plot" id="pPrevS"></div></div></div></div></div>`,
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
    $("mInfo").textContent = `PGA X ${fmt(preview.peak_g[0], 3)} g, Y ${fmt(preview.peak_g[1], 3)} g. ${fmt(preview.duration_sec, 1)} s (${preview.rows} steps of 0.02 s).${rc ? ` OpenSees run ${rc.run_id} is on file.` : ""}`;
    $("mWarn").innerHTML = preview.warnings.length ? `<div class="warnings"><b>Outside the training motions:</b> ${preview.warnings.map((w) => `${esc(w.item)} ${fmt(w.value, 3)} (training ${fmt(w.range[0], 3)}–${fmt(w.range[1], 3)})`).join("; ")}</div>` : "";
    $("mUse").disabled = false;
    if (!window.Plotly) return;
    $("mCharts").hidden = false;
    const t = preview.x_g.map((_, i) => i * preview.dt * preview.stride);
    Plotly.newPlot("pPrevA", [{ x: t, y: preview.x_g, name: "X", line: { color: inputLine(0), width: 1 } }, { x: t, y: preview.y_g, name: "Y", line: { color: inputLine(1), width: 1 } }],
      layout({ xaxis: axis("Time (s)") }), PLOT);
    const T1 = S.model ? S.model.modes.period_sec.slice(0, 2) : [];
    Plotly.newPlot("pPrevS", [{ x: preview.periods, y: preview.sa_x_g, name: "Sa X", line: { color: inputLine(0), width: 2 } }, { x: preview.periods, y: preview.sa_y_g, name: "Sa Y", line: { color: inputLine(1), width: 2 } }],
      layout({ xaxis: axis("Period (s)", { type: "log", tickvals: [0.05, 0.1, 0.2, 0.5, 1, 2, 5] }),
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
const FIELDS = [["b_in", "b (in)", 0.5], ["h_in", "h (in)", 0.5], ["fc_ksi", "f'c (ksi)", 0.5], ["bar_size", "Bar #", 1], ["top_bars", "Top", 1],
  ["bot_bars", "Bottom", 1], ["side_bars", "Side", 1], ["stirrup_bar_size", "Tie #", 1], ["stirrup_legs", "Legs", 1], ["stirrup_spacing_in", "s (in)", 0.5]];
const RANGE_FIELD = { stirrup_bar_size: "tie_bar_size", stirrup_legs: "tie_legs", stirrup_spacing_in: "tie_spacing_in" };
function tieKind(tie) { return tie.split("__").slice(1).join("__"); }

function tieTableHtml(ties) {
  const rg = (S.ranges && S.ranges.members) || {};
  let lastBand = null;
  const rows = ties.map((t) => {
    const kind = tieKind(t.tie), role = ROLE_OF[kind], d = t.design;
    const band = t.band !== lastBand ? `<tr class="band"><td colspan="15">${t.stories.length > 1 ? "Stories" : "Story"} ${storyRange(t.stories[0], t.stories[t.stories.length - 1])} (band ${esc(t.band)})</td></tr>` : "";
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
    return `${band}<tr><td>${capital(TIE_LABEL[kind] || kind)}</td><td class="num">${t.members}</td>${cells}${legCells}</tr>`;
  }).join("");
  return `<div class="legend-inline"><span><i class="changed"></i>Changed</span><span><i class="outside"></i>Outside the training buildings (hover for the range)</span></div>
    <div class="table-wrap" style="max-height:44vh"><table class="grid assign" id="aTable"><tr><th>Tie</th><th class="num">Members</th>${FIELDS.map(([, l]) => `<th>${l}</th>`).join("")}<th>Hoop legs, b / h face</th></tr>${rows}</table></div>`;
}
/* Wires the tie table in the page: marks changed and out-of-range cells, keeps one beam f'c per band, and reads
   the values back as edits (changed fields only) or as full designs. */
function wireTieTable(onMark, slab, known) {
  const inputs = [...document.querySelectorAll("#aTable input")];
  let redraw = null;
  const mark = () => {
    if (redraw) redraw();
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
  redraw = liveSection(inputs, slab, known);
  return { mark, reset: () => { inputs.forEach((el) => { el.value = el.dataset.was; }); mark(); }, edits: () => read(true), full: () => read(false) };
}

function chooseAssign() {
  if (!S.project || !S.project.ties) return;
  const edited = S.project.project.edits && Object.keys(S.project.project.edits).length, typed = !!S.project.project.spec;
  modal("Assign: sections and reinforcement by band and system", `
    <div class="with-section"><div class="note">One design per three-story band and system tie, as in the training buildings. ${edited ? `This project is already an edit of <b>${esc(S.project.project.base_design_id)}</b>; new edits add to it.` : ""}
      ${typed ? "This is a typed building: applying builds it again with these sections, slab stage included." : ""}
      Applying builds a <b>new project</b>; the open one is kept. The structural code re-checks the values (no upward section growth, columns at most 36 in) and solves the floor transfer again when beam or column sections change.
      All beams of a band keep one f'c. An edited design is <b>not checked against ACI 318 or ASCE 7</b>; the model's training buildings all passed those checks.</div>
    <figure id="aSection" class="live-section" aria-live="polite"></figure></div>
    ${tieTableHtml(S.project.ties)}`,
    `<span class="grow" id="aCount">No change.</span><button data-act="close">Cancel</button><button id="aReset">Reset</button><button class="primary" id="aApply" disabled>Apply and rebuild</button>`);
  const table = wireTieTable((n) => { $("aCount").textContent = n ? `${n} value${n > 1 ? "s" : ""} changed` : "No change."; $("aApply").disabled = !n; }, S.sections && S.sections.slab_in, S.sections && S.sections.sections);
  $("aReset").addEventListener("click", table.reset);
  $("aApply").addEventListener("click", async () => {
    const edits = table.edits();
    try {
      const { job } = await api("/api/edit", { project_id: S.projectId, edits });
      closeModal(); message("rebuilding the edited building…");
      watchJob(job, "rebuild with edits", (result) => openProject(result.project));
    } catch (err) { $("aCount").innerHTML = `<span style="color:var(--bad)">${esc(err.message)}</span>`; }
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
    <div class="with-section"><div><div class="note">A regular grid with one bay length per direction and one story height: perimeter special moment frames, interior gravity frames, rigid floors, as in the training buildings.
      Sections start from the <b>nearest training building with the same number of stories</b> (same three-story bands); change them below.
      Building it runs the generator's own setup and slab stage (slab thickness, floor transfer, slab bars) and then the OpenSees model, gravity and modes: about half a minute to several minutes.
      The sections are <b>not checked against ACI 318 or ASCE 7</b>.</div>
    <div class="scale-row">${field("nBx", "Bays X", 4, 1, "bays_x")}${field("nBy", "Bays Y", 3, 1, "bays_y")}${field("nSt", "Stories", 5, 1, "stories")}
      ${field("nH", "Story height (ft)", 14, 0.5, "story_height_ft")}${field("nLx", "Bay X (ft)", 29.5, 0.5, "bay_x_ft")}${field("nLy", "Bay Y (ft)", 21.5, 0.5, "bay_y_ft")}
      <label>Site <select id="nSite">${sites.map(([l, s, d]) => `<option value="${l}">${l}: SDS ${s}, SD1 ${d}${trained.has(`${s}|${d}`) ? "" : " (not in training)"}</option>`).join("")}</select></label></div>
    <div id="nInfo" class="note">Looking up the nearest training building…</div><div id="nWarn"></div></div><figure id="aSection" class="live-section" aria-live="polite"></figure></div><div id="nTies"></div>`,
    `<span class="grow" id="nCount"></span><button data-act="close">Cancel</button><button class="primary" id="nBuild" disabled>Build</button>`);
  let found = null, table = null, timer = null;
  const spec = () => ({ bays_x: $("nBx").value, bays_y: $("nBy").value, stories: $("nSt").value, story_height_ft: $("nH").value,
    bay_x_ft: $("nLx").value, bay_y_ft: $("nLy").value, site: $("nSite").value });
  const lookup = async () => {
    $("nBuild").disabled = true;
    try {
      found = await api(`/api/nearest?${new URLSearchParams(spec())}`);
    } catch (err) { $("nInfo").innerHTML = `<span style="color:var(--bad)">${esc(err.message)}</span>`; $("nTies").innerHTML = ""; return; }
    const t = found.template_row;
    $("nInfo").innerHTML = `Sections start from <b>${esc(t.design_id)}</b>: ${t.bays_x}×${t.bays_y} bays of ${fmt(t.bay_x_ft, 1)} × ${fmt(t.bay_y_ft, 1)} ft, ${t.stories} stories of ${fmt(t.story_height_ft, 1)} ft, SDS ${t.sds}
      (the nearest training building with ${t.stories} stories).`;
    $("nWarn").innerHTML = found.warnings.length ? outsideHtml("Outside the training buildings", found.warnings) : `<p class="fit">${CHECK}Geometry and site are inside the ranges of the training buildings.</p>`;
    $("nTies").innerHTML = tieTableHtml(found.ties);
    table = wireTieTable((n) => { $("nCount").textContent = n ? `${n} section value${n > 1 ? "s" : ""} changed from ${found.template}` : `Sections of ${found.template}`; });
    $("nBuild").disabled = false;
  };
  const later = () => { clearTimeout(timer); timer = setTimeout(lookup, 400); };
  ["nBx", "nBy", "nSt", "nH", "nLx", "nLy", "nSite"].forEach((id) => $(id).addEventListener("input", later));
  $("nBuild").addEventListener("click", async () => {
    try {
      const { job } = await api("/api/new", { spec: found.spec, template: found.template, ties: table.full() });
      closeModal(); message("building the typed building…"); S.motion = S.motion || null;
      watchJob(job, "build typed building", (result) => openProject(result.project));
    } catch (err) { $("nCount").innerHTML = `<span style="color:var(--bad)">${esc(err.message)}</span>`; }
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
    sections: showSections, "tab-props": () => selectTab("props"),
    groups: () => { selectTab("props"); const g = $("groups"); if (g) g.scrollIntoView(); },
    "color-peak": () => setColor("peak"), "color-now": () => setColor("now"), "color-moment": () => setColor("moment"),
    "source-pred": () => setSource("pred", true), "source-ops": () => setSource("ops", true), "source-side": () => setSource("side", true),
    "tab-results": () => selectTab("results"), "tab-hinge": () => selectTab("hinge"),
    "about-results": () => about("results"), "about-model": () => about("model"),
  };
  const f = actions[name]; if (f) Promise.resolve(f()).catch((err) => message(err.message, "err"));
}
/* A value with d decimals, without the minus sign when it rounds to zero. */
function plain(v, d) { const s = v.toFixed(d); return Number(s) === 0 ? (0).toFixed(d) : s; }
function XY_KEYS() { return `<span><i class="key" style="border-color:${inputLine(0)}"></i>X</span><span><i class="key" style="border-color:${inputLine(1)}"></i>Y</span>`; }
function recordName(t) { return esc(t).replace(/_/g, "_<wbr>"); }        /* a long name breaks after an underscore, not inside a word */
function capital(t) { return t.charAt(0).toUpperCase() + t.slice(1); }
function put(el, html) { if (el.drawnHtml !== html) { el.drawnHtml = html; el.innerHTML = html; } }        /* written only when it changes */
function press(button, on) { button.classList.toggle("on", on); button.setAttribute("aria-pressed", String(on)); }
/* The three responses the 3D view can draw; the two that need an OpenSees run are off when none is on file. */
function markSource(available) {
  document.querySelectorAll("#source [data-source]").forEach((b) => {
    press(b, b.dataset.source === S.source);
    if (b.dataset.source !== "pred") b.disabled = !available;
  });
  $("source").title = available ? "" : "No stored OpenSees run for this building and motion";
}
function setColor(kind) { S.colorBy = kind; $("colorBy").value = kind; update(); }
function setSource(kind, chosen) {
  if (kind !== "pred" && !ops()) { message("no recorded OpenSees run for this prediction: choose a recorded case in the ground-motion dialog", "err"); kind = "pred"; }
  if (chosen) S.sourceChosen = true;
  S.source = kind; markSource(!!ops()); update();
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
$("source").addEventListener("click", (e) => { const b = e.target.closest("[data-source]"); if (b && !b.disabled) setSource(b.dataset.source, true); });
$("dScale").addEventListener("change", (e) => { S.dScale = Number(e.target.value); update(); });
$("tGravity").addEventListener("click", (e) => { S.gravity = !S.gravity; press(e.currentTarget, S.gravity); update(); });
$("tSlabs").addEventListener("click", (e) => { S.slabs = !S.slabs; press(e.currentTarget, S.slabs); update(); });
$("play").addEventListener("click", () => setPlaying(!S.playing));
$("record").addEventListener("click", () => (V.rec ? finishRecording() : startRecording()));
$("tGround").addEventListener("click", (e) => { S.groundOn = !S.groundOn; press(e.currentTarget, S.groundOn); update(); });
$("slider").addEventListener("input", (e) => { setPlaying(false); setFrame(Number(e.target.value)); });

async function start() {
  if (!window.THREE) { $("empty").innerHTML = `<div class="big">The 3D library did not load</div><div>three.js should be in the folder web\\vendor beside this page. Copy that folder back and reload.</div>`; return; }
  let saved = null;
  try { saved = localStorage.getItem("seisframe-theme"); } catch (err) { saved = null; }
  applyTheme(saved || "light");
  let panels = null;
  try { panels = JSON.parse(localStorage.getItem("seisframe-panels") || "null"); } catch (err) { panels = null; }
  setPanels(!panels || panels.left !== false, !panels || panels.right !== false);
  setPlaying(false);
  init3D(); buildScene();
  renderTree(); renderProps(); renderResults(); renderHinge();
  try {
    S.status = await api("/api/status");
    $("modelBadge").innerHTML = `Model <b>${esc(S.status.run)}</b>, ${esc(S.status.file)}`;
    $("stModel").textContent = `${S.status.buildings.train} training + ${S.status.buildings.validation} validation${S.status.buildings.test ? ` + ${S.status.buildings.test} test` : ""} buildings, ${S.status.threads} threads`;
    [S.ranges, S.motions] = await Promise.all([api("/api/ranges"), api("/api/motions")]);
    const list = (await api("/api/projects")).filter((p) => p.built);
    if (list.length) { const last = list[list.length - 1]; await openProject(last.project_id); }
  } catch (err) { message(err.message, "err"); }
}
start();
