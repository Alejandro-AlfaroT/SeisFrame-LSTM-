/**
 * Procedural brain-shaped point cloud.
 *
 * The surface is the zero level of a signed-distance field. Each hemisphere is a parietal dome
 * blended with a narrower frontal lobe and a tapering occipital lobe, cut flat underneath (orbital
 * surface in front, tentorial surface behind), plus a tilted temporal lobe joined with a tight
 * blend so that the lateral (Sylvian) fissure stays a notch. The hemispheres meet at a narrow
 * longitudinal fissure. A two-lobed cerebellum with a vermis sits under the occipital lobes, a
 * brainstem (midbrain, pons, medulla) descends in front of it, and olfactory bulbs lie under the
 * frontal lobes.
 *
 * Particles are sampled on that surface. Sulci are carved by thinning, darkening and sinking
 * particles along lines that follow the main gyral directions: the central sulcus between the pre-
 * and postcentral sulci, frontal and parietal sulci running front to back, temporal sulci parallel
 * to the Sylvian fissure, and meandering secondary sulci from warped noise, all interrupted by
 * gyral bridges. The cerebellum gets fine concentric folia. The hippocampi are curved tubes of
 * interior particles.
 *
 * Axes: x = left(-)/right(+), y = inferior(-)/superior(+), z = posterior(-)/anterior(+).
 * Regions are a navigation metaphor for memory categories, not anatomy claims.
 */

import type { RegionId } from "../types";
import { createNoise3D, hashString, mulberry32 } from "./noise";

export const REGION_CODES: RegionId[] = ["prefrontal", "frontal", "temporal", "hippocampus", "occipital"];
export const UNMAPPED = 5;
export const regionCode = (region: RegionId): number => REGION_CODES.indexOf(region);

export interface BrainCloud {
  count: number;
  positions: Float32Array;
  normals: Float32Array;
  brightness: Float32Array;
  region: Float32Array;
  size: Float32Array;
  /** Particle indices per region code (0..4), well-lit gyri first-class candidates for anchors. */
  regionIndices: number[][];
}

// ------------------------------------------------------------------ distance field

function sdEllipsoid(x: number, y: number, z: number, cx: number, cy: number, cz: number, rx: number, ry: number, rz: number) {
  const px = x - cx;
  const py = y - cy;
  const pz = z - cz;
  const k0 = Math.sqrt((px / rx) ** 2 + (py / ry) ** 2 + (pz / rz) ** 2);
  const k1 = Math.sqrt((px / (rx * rx)) ** 2 + (py / (ry * ry)) ** 2 + (pz / (rz * rz)) ** 2);
  return k1 === 0 ? -Math.min(rx, ry, rz) : (k0 * (k0 - 1)) / k1;
}

function sdCapsule(x: number, y: number, z: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, r: number) {
  const pax = x - ax, pay = y - ay, paz = z - az;
  const bax = bx - ax, bay = by - ay, baz = bz - az;
  const h = Math.max(0, Math.min(1, (pax * bax + pay * bay + paz * baz) / (bax * bax + bay * bay + baz * baz)));
  return Math.hypot(pax - bax * h, pay - bay * h, paz - baz * h) - r * (1 - 0.25 * h);
}

const smoothstep = (a: number, b: number, v: number) => {
  const t = Math.max(0, Math.min(1, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

const smin = (a: number, b: number, k: number) => {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
};
const smax = (a: number, b: number, k: number) => -smin(-a, -b, k);

/** Ellipsoid whose long (z) axis is tilted about x; a positive tilt lowers its anterior end. */
function sdEllipsoidTilted(x: number, y: number, z: number, cx: number, cy: number, cz: number, rx: number, ry: number, rz: number, tilt: number) {
  const py = y - cy;
  const pz = z - cz;
  const c = Math.cos(tilt);
  const s = Math.sin(tilt);
  return sdEllipsoid(x, c * py + s * pz, -s * py + c * pz, cx, 0, 0, rx, ry, rz);
}

/** Underside of the frontal, parietal and occipital lobes: orbital surface in front, tentorium behind. */
const baseY = (z: number) => -0.4 + 0.13 * smoothstep(0.12, 0.45, z) + 0.1 * (1 - smoothstep(-0.6, -0.32, z));

/** Half-width of the longitudinal fissure. */
const FISSURE = 0.014;

// The temporal lobe: pole forward and down, long axis rising toward the back.
const TEMPORAL = { cx: 0.5, cy: -0.27, cz: -0.03, rx: 0.27, ry: 0.2, rz: 0.53, tilt: 0.2 };

/** Frontal, parietal and occipital lobes of one hemisphere (ax = |x|). */
function upperLobes(ax: number, y: number, z: number): number {
  let d = sdEllipsoid(ax, y, z, 0.34, 0.13, -0.18, 0.43, 0.55, 0.7); // parietal dome, widest behind the middle
  d = smin(d, sdEllipsoid(ax, y, z, 0.28, 0.1, 0.4, 0.38, 0.47, 0.56), 0.18); // frontal lobe, rounded pole
  d = smin(d, sdEllipsoid(ax, y, z, 0.27, 0.02, -0.62, 0.33, 0.4, 0.42), 0.16); // occipital lobe, tapering pole
  return smax(d, baseY(z) - y, 0.08);
}

const temporalLobe = (ax: number, y: number, z: number) =>
  sdEllipsoidTilted(ax, y, z, TEMPORAL.cx, TEMPORAL.cy, TEMPORAL.cz, TEMPORAL.rx, TEMPORAL.ry, TEMPORAL.rz, TEMPORAL.tilt);

/** Blend radius between the temporal lobe and the lobes above: tight in front (the Sylvian notch), wide behind. */
const temporalBlend = (z: number) => 0.05 + 0.17 * (1 - smoothstep(-0.45, -0.1, z));

function hemisphere(ax: number, y: number, z: number): number {
  let d = smin(upperLobes(ax, y, z), temporalLobe(ax, y, z), temporalBlend(z));
  d = smax(d, FISSURE - ax, 0.02); // medial wall: longitudinal fissure
  return smax(d, -0.58 - y, 0.05);
}

function cerebellum(x: number, y: number, z: number): number {
  let d = smin(
    sdEllipsoid(x, y, z, 0.22, -0.55, -0.57, 0.3, 0.22, 0.33),
    sdEllipsoid(x, y, z, -0.22, -0.55, -0.57, 0.3, 0.22, 0.33),
    0.14,
  );
  d = smin(d, sdEllipsoid(x, y, z, 0, -0.52, -0.6, 0.13, 0.19, 0.3), 0.06); // vermis
  return smax(d, y + 0.31, 0.05); // upper surface flattened under the tentorium
}

function brainstem(x: number, y: number, z: number): number {
  let d = sdCapsule(x, y, z, 0, -0.3, -0.1, 0, -0.72, -0.2, 0.12); // midbrain into pons
  d = smin(d, sdEllipsoid(x, y, z, 0, -0.6, -0.1, 0.17, 0.14, 0.13), 0.08); // pons bulging forward
  d = smin(d, sdCapsule(x, y, z, 0, -0.7, -0.2, 0, -1.0, -0.3, 0.085), 0.06); // medulla
  const ax = Math.abs(x);
  return Math.min(d, sdCapsule(ax, y, z, 0.07, -0.29, 0.8, 0.06, -0.3, 0.42, 0.022)); // olfactory bulbs and tracts
}

const CEREBRUM = 0;
const CEREBELLUM = 1;
const STEM = 2;

function field(x: number, y: number, z: number): [number, number] {
  const cerebrum = hemisphere(Math.abs(x), y, z);
  const cb = cerebellum(x, y, z);
  const stem = brainstem(x, y, z);
  if (cerebrum <= cb && cerebrum <= stem) return [cerebrum, CEREBRUM];
  if (cb <= stem) return [cb, CEREBELLUM];
  return [stem, STEM];
}

const fieldValue = (x: number, y: number, z: number) => field(x, y, z)[0];

/** Signed distance to the brain surface (negative inside). */
export const brainDistance = fieldValue;

function gradient(x: number, y: number, z: number, out: Float32Array): void {
  const e = 0.002;
  const gx = fieldValue(x + e, y, z) - fieldValue(x - e, y, z);
  const gy = fieldValue(x, y + e, z) - fieldValue(x, y - e, z);
  const gz = fieldValue(x, y, z + e) - fieldValue(x, y, z - e);
  const len = Math.hypot(gx, gy, gz) || 1;
  out[0] = gx / len;
  out[1] = gy / len;
  out[2] = gz / len;
}

// ------------------------------------------------------------------ landmarks and regions

/** Approximate height of the lateral (Sylvian) fissure on the lateral surface along the anterior-posterior axis. */
export const sylvianY = (z: number) => -0.13 - 0.22 * z;
/** Anterior-posterior position of the central sulcus at a given height: from the vertex down and forward. */
export const centralZ = (y: number) => 0.1 - 0.32 * y;

/** True where the temporal lobe forms the surface (below the Sylvian fissure). */
const onTemporalLobe = (ax: number, y: number, z: number) => temporalLobe(ax, y, z) < upperLobes(ax, y, z);

/** Region code for a point on the cerebral surface (UNMAPPED for parietal and the rest). */
export function classifyCortex(x: number, y: number, z: number): number {
  const ax = Math.abs(x);
  if (ax > 0.2 && onTemporalLobe(ax, y, z)) return regionCode("temporal");
  if (z < -0.55 + 0.1 * y) return regionCode("occipital");
  // Prefrontal includes the orbital surface under the frontal lobe.
  if (z > 0.48 - 0.12 * y || (z > 0.25 && y < baseY(z) + 0.06)) return regionCode("prefrontal");
  if (z > centralZ(y)) return regionCode("frontal");
  return UNMAPPED;
}

// ------------------------------------------------------------------ sulci

/** Distance (0..0.5, in cycles) from v to the nearest integer. */
const offLine = (v: number) => Math.abs(v - Math.round(v));
/** 1 on a sulcus line (integer values of v), falling to 0 at `w` cycles from it. */
const line = (v: number, w: number) => 1 - smoothstep(w * 0.35, w, offLine(v));

type Noise3 = (x: number, y: number, z: number) => number;

/**
 * Groove depth (0 = gyral crown, 1 = bottom of a sulcus) at a point on the cerebral surface with
 * outward normal (nx, ny, nz). Sulci are isolines of fields that follow the main gyral directions,
 * warped so they meander and broken by gyral bridges.
 */
function cortexGroove(x: number, y: number, z: number, nx: number, ny: number, noise: Noise3): number {
  const ax = Math.abs(x);
  const side = x >= 0 ? 0 : 41.7; // each hemisphere folds a little differently
  const qx = ax + noise(ax * 1.9 + side, y * 1.9, z * 1.9) * 0.055;
  const qy = y + noise(ax * 1.9, y * 1.9 + 13.1 + side, z * 1.9) * 0.055;
  const qz = z + noise(ax * 1.9, y * 1.9, z * 1.9 + 27.4 + side) * 0.055;
  const bridge = smoothstep(-0.7, -0.45, noise(qx * 2.4 + 5.5 + side, qy * 2.4, qz * 2.4));

  const dT = temporalLobe(ax, y, z);
  const dU = upperLobes(ax, y, z);
  const temporal = smoothstep(0.012, -0.012, dT - dU);
  const upper = 1 - temporal;

  // Central sulcus, flanked by the precentral (in front) and postcentral (behind) sulci.
  const dc = qz - centralZ(qy);
  const phiC = dc / 0.115;
  const central = Math.abs(phiC) < 1.45 ? line(phiC, 0.27) * (Math.round(phiC) === 0 ? 1 : 0.85 * bridge) : 0;
  // Frontal (superior, middle, inferior) and parietal (intraparietal) sulci run front to back:
  // lines of constant angle around the hemisphere's long axis.
  const theta = Math.atan2(qy + 0.1, qx - 0.04);
  const phiF = (theta - 0.3) / 0.36;
  const frontal = line(phiF, 0.18) * bridge;
  const phiP = (theta - 0.95) / 0.45;
  const parietal = line(phiP, 0.17) * (Math.round(phiP) === 0 ? 1 : 0.8) * bridge;
  // Temporal sulci (superior, inferior, occipitotemporal) parallel to the temporal lobe's long axis.
  const c = Math.cos(TEMPORAL.tilt);
  const s = Math.sin(TEMPORAL.tilt);
  const m = c * (qy - TEMPORAL.cy) + s * (qz - TEMPORAL.cz);
  const psi = Math.atan2(m / TEMPORAL.ry, (qx - TEMPORAL.cx) / TEMPORAL.rx);
  const phiT = (psi - 0.45) / 0.85;
  const temporalLines = psi < 1.0 ? line(phiT, 0.17) * bridge : 0;
  // Meandering secondary sulci from warped ridged noise.
  const f = 5.0;
  const n1 = noise(qx * f + side, qy * f, qz * f);
  const n2 = noise(qx * f * 2.3 + 3.3, qy * f * 2.3, qz * f * 2.3 + side);
  const ridges = 1 - smoothstep(0.02, 0.075, Math.abs(n1 + 0.2 * n2));
  const bridge2 = smoothstep(-0.68, -0.4, noise(qx * 3.1 + 9.1, qy * 3.1 + side, qz * 3.1));

  const wCentral = Math.exp(-((dc / 0.2) ** 2));
  const wFrontal = smoothstep(0.12, 0.3, dc);
  const wParietal = smoothstep(0.12, 0.3, -dc) * smoothstep(-0.8, -0.56, qz);
  const wOccipital = 1 - smoothstep(-0.8, -0.56, qz);
  const wSum = wCentral + wFrontal + wParietal + wOccipital + 1e-6;
  const convexity = (wCentral * central + wFrontal * frontal + wParietal * parietal + wOccipital * ridges * bridge2) / wSum;

  const medial = smoothstep(0.7, 0.92, -Math.sign(x || 1) * nx) * (1 - smoothstep(0.05, 0.12, ax));
  const underside = smoothstep(-0.45, -0.8, ny);
  const lateral = (1 - underside) * (1 - medial);

  let groove = (convexity * upper + temporalLines * temporal) * lateral;
  groove = Math.max(groove, ridges * bridge2 * (1 - 0.65 * wCentral * upper));
  // The Sylvian fissure: the crease where the temporal lobe meets the lobes above it.
  const crease = 1 - smoothstep(0, 0.035, Math.abs(dT - dU));
  groove = Math.max(groove, crease * smoothstep(0.26, 0.4, ax) * smoothstep(-0.5, -0.3, z));
  // Longitudinal fissure: the medial walls stay dim and sparse (they are hidden in a solid brain).
  groove = Math.max(groove, medial * 0.85);
  return Math.min(1, groove);
}

// ------------------------------------------------------------------ generation

export interface BrainOptions {
  surface?: number;
  hippocampus?: number;
  dust?: number;
  seed?: number;
}

export function generateBrain({ surface = 80000, hippocampus = 2600, dust = 2200, seed = 7 }: BrainOptions = {}): BrainCloud {
  const random = mulberry32(seed);
  const noise = createNoise3D(mulberry32(seed * 31 + 5));
  const total = surface + hippocampus + dust;
  const positions = new Float32Array(total * 3);
  const normals = new Float32Array(total * 3);
  const brightness = new Float32Array(total);
  const region = new Float32Array(total);
  const size = new Float32Array(total);
  const regionIndices: number[][] = REGION_CODES.map(() => []);
  const g = new Float32Array(3);
  let n = 0;

  const put = (x: number, y: number, z: number, nx: number, ny: number, nz: number, b: number, r: number, s: number) => {
    positions.set([x, y, z], n * 3);
    normals.set([nx, ny, nz], n * 3);
    brightness[n] = b;
    region[n] = r;
    size[n] = s;
    if (r !== UNMAPPED) regionIndices[r].push(n);
    n++;
  };

  const SHELL = 0.03;
  let tries = 0;
  while (n < surface && tries < surface * 80) {
    tries++;
    let x = -0.86 + random() * 1.72;
    let y = -1.1 + random() * 1.85;
    let z = -1.1 + random() * 2.15;
    const [d0] = field(x, y, z);
    if (Math.abs(d0) > SHELL) continue;
    // Two Newton steps onto the surface.
    for (let it = 0; it < 2; it++) {
      const d = fieldValue(x, y, z);
      gradient(x, y, z, g);
      x -= g[0] * d;
      y -= g[1] * d;
      z -= g[2] * d;
    }
    gradient(x, y, z, g);
    const [, component] = field(x, y, z);
    const [nx, ny, nz] = g;
    if (component === CEREBRUM) {
      const groove = cortexGroove(x, y, z, nx, ny, noise);
      if (random() < groove * 0.9) continue;
      // Classify on the crown position so sinking into a sulcus never changes the region.
      const code = classifyCortex(x, y, z);
      x -= nx * 0.05 * groove;
      y -= ny * 0.05 * groove;
      z -= nz * 0.05 * groove;
      const crown = 0.94 + 0.06 * noise(x * 14, y * 14, z * 14);
      const shade = (0.12 + 0.88 * (1 - groove) ** 1.8) * crown;
      put(x, y, z, nx, ny, nz, shade, code, 0.75 + random() * 0.55);
    } else if (component === CEREBELLUM) {
      // Folia: fine leaves fanning out concentrically from the cerebellar peduncles in front.
      const r = Math.hypot(y + 0.5, z + 0.12);
      const folia = 0.5 + 0.5 * Math.sin(r * 140 + noise(x * 5, y * 5, z * 5) * 1.6);
      const groove = smoothstep(0.55, 0.95, folia);
      if (random() < groove * 0.62) continue;
      x -= nx * 0.012 * groove;
      y -= ny * 0.012 * groove;
      z -= nz * 0.012 * groove;
      put(x, y, z, nx, ny, nz, 0.3 + 0.55 * (1 - groove), UNMAPPED, 0.6 + random() * 0.4);
    } else {
      put(x, y, z, nx, ny, nz, 0.42 + random() * 0.15, UNMAPPED, 0.6 + random() * 0.4);
    }
  }

  // Hippocampi: C-shaped tubes inside each temporal lobe, head anterior, tail curving up and back.
  const hippo = regionCode("hippocampus");
  const perSide = Math.floor(hippocampus / 2);
  for (const s of [1, -1]) {
    for (let i = 0; i < perSide; i++) {
      const t = random();
      const cx = s * (0.27 - 0.09 * t);
      const cy = -0.25 + 0.2 * t ** 1.6;
      const cz = 0.3 - 0.62 * t;
      const r = 0.05 * (1 - 0.55 * t) * Math.sqrt(random());
      const a = random() * Math.PI * 2;
      const b = random() * Math.PI;
      put(
        cx + r * Math.cos(a) * Math.sin(b),
        cy + r * Math.sin(a) * Math.sin(b),
        cz + r * Math.cos(b),
        0, 0, 0,
        0.5 + random() * 0.25,
        hippo,
        0.8 + random() * 0.5,
      );
    }
  }

  // Faint interior dust for depth.
  let dustTries = 0;
  const dustEnd = n + dust;
  while (n < dustEnd && dustTries < dust * 50) {
    dustTries++;
    const x = -0.8 + random() * 1.6;
    const y = -0.5 + random() * 1.1;
    const z = -0.95 + random() * 1.9;
    if (field(x, y, z)[0] < -0.06) put(x, y, z, 0, 0, 0, 0.1 + random() * 0.08, UNMAPPED, 0.5 + random() * 0.3);
  }

  return {
    count: n,
    positions: positions.subarray(0, n * 3),
    normals: normals.subarray(0, n * 3),
    brightness: brightness.subarray(0, n),
    region: region.subarray(0, n),
    size: size.subarray(0, n),
    regionIndices,
  };
}

// ------------------------------------------------------------------ placing clusters and records

export interface Placement {
  anchors: Map<string, [number, number, number]>;
  nodes: Map<string, [number, number, number]>;
}

const dist2 = (p: Float32Array, i: number, q: [number, number, number]) => {
  const dx = p[i * 3] - q[0];
  const dy = p[i * 3 + 1] - q[1];
  const dz = p[i * 3 + 2] - q[2];
  return dx * dx + dy * dy + dz * dz;
};

const at = (p: Float32Array, i: number): [number, number, number] => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]];

/**
 * Spread cluster anchors over their region (farthest-point sampling, seeded by cluster id) and
 * put each record onto real surface particles of its cluster's cell, nearest to the anchor
 * first. Deterministic for the same inputs.
 */
export function placeClusters(
  cloud: BrainCloud,
  clusters: { id: string; region: RegionId; record_ids: string[] }[],
  ownRecords: (clusterId: string) => string[],
): Placement {
  const anchors = new Map<string, [number, number, number]>();
  const nodes = new Map<string, [number, number, number]>();
  const byRegion = new Map<number, typeof clusters>();
  for (const c of clusters) {
    const code = regionCode(c.region);
    if (!byRegion.has(code)) byRegion.set(code, []);
    byRegion.get(code)!.push(c);
  }
  for (const [code, list] of byRegion) {
    const pool = cloud.regionIndices[code].filter((i) => cloud.brightness[i] > 0.6 || code === regionCode("hippocampus"));
    if (pool.length === 0) continue;
    const sorted = [...list].sort((a, b) => (a.id < b.id ? -1 : 1));
    const stride = Math.max(1, Math.floor(pool.length / 700));
    const candidates = pool.filter((_, k) => k % stride === 0);
    const chosen: number[] = [candidates[hashString(sorted[0].id) % candidates.length]];
    const best = candidates.map((i) => dist2(cloud.positions, i, at(cloud.positions, chosen[0])));
    while (chosen.length < sorted.length) {
      let arg = 0;
      for (let k = 1; k < candidates.length; k++) if (best[k] > best[arg]) arg = k;
      chosen.push(candidates[arg]);
      const q = at(cloud.positions, candidates[arg]);
      for (let k = 0; k < candidates.length; k++) best[k] = Math.min(best[k], dist2(cloud.positions, candidates[k], q));
    }
    const anchorPos = chosen.map((i) => at(cloud.positions, i));
    sorted.forEach((c, k) => anchors.set(c.id, anchorPos[k]));

    // Voronoi cells over the region's particles, then fill each cluster outward from its anchor.
    const cells: number[][] = sorted.map(() => []);
    for (const i of pool) {
      let arg = 0;
      let bestD = Infinity;
      for (let k = 0; k < anchorPos.length; k++) {
        const d = dist2(cloud.positions, i, anchorPos[k]);
        if (d < bestD) {
          bestD = d;
          arg = k;
        }
      }
      cells[arg].push(i);
    }
    sorted.forEach((c, k) => {
      const members = ownRecords(c.id);
      if (!members.length) return;
      const cell = cells[k].sort((a, b) => dist2(cloud.positions, a, anchorPos[k]) - dist2(cloud.positions, b, anchorPos[k]));
      const step = Math.max(1, Math.min(6, Math.floor(cell.length / (members.length * 1.5))));
      members.forEach((rid, m) => {
        const idx = cell.length ? cell[Math.min(cell.length - 1, m * step)] : chosen[k];
        const p = at(cloud.positions, idx);
        const nx = cloud.normals[idx * 3], ny = cloud.normals[idx * 3 + 1], nz = cloud.normals[idx * 3 + 2];
        nodes.set(rid, [p[0] + nx * 0.012, p[1] + ny * 0.012, p[2] + nz * 0.012]);
      });
    });
  }
  return { anchors, nodes };
}

/** Mean position of a region's particles; `rightOnly` keeps the hemisphere facing the default camera. */
export function regionCentroid(cloud: BrainCloud, code: number, rightOnly = false): [number, number, number] {
  const idx = rightOnly ? cloud.regionIndices[code].filter((i) => cloud.positions[i * 3] > 0) : cloud.regionIndices[code];
  let x = 0, y = 0, z = 0;
  for (const i of idx) {
    x += cloud.positions[i * 3];
    y += cloud.positions[i * 3 + 1];
    z += cloud.positions[i * 3 + 2];
  }
  const k = Math.max(idx.length, 1);
  return [x / k, y / k, z / k];
}
