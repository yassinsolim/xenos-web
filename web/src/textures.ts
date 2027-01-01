import { normalize, type Vec3 } from "./math";

// Every image of the preview is computed here; nothing is loaded.

export type Image =
  | { kind: "rgba8"; size: number; data: Uint8Array<ArrayBuffer> }
  | { kind: "hdr"; size: number; data: Float32Array<ArrayBuffer> }
  /** Raw 2:10:10:10 words holding 7e3 floats. */
  | { kind: "7e3"; size: number; data: Uint32Array<ArrayBuffer> }
  | { kind: "cube"; size: number; faces: Uint8Array<ArrayBuffer>[] }
  | { kind: "volume"; size: number; data: Uint8Array<ArrayBuffer> };

const clamp = (v: number, low = 0, high = 1): number => Math.min(Math.max(v, low), high);
const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
const step = (low: number, high: number, v: number): number => {
  const t = clamp((v - low) / (high - low));
  return t * t * (3 - 2 * t);
};

function hash(x: number, y: number, z = 0): number {
  let h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ Math.imul(z, 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 0xffffffff;
}

/** Smooth noise that repeats after `period` cells. */
function noise(x: number, y: number, period: number, seed: number): number {
  const [ix, iy] = [Math.floor(x), Math.floor(y)];
  const wrap = (v: number): number => ((v % period) + period) % period;
  const [u, v] = [step(0, 1, x - ix), step(0, 1, y - iy)];
  const at = (i: number, j: number): number => hash(wrap(ix + i), wrap(iy + j), seed);
  return mix(mix(at(0, 0), at(1, 0), u), mix(at(0, 1), at(1, 1), u), v);
}

function fractal(u: number, v: number, period: number, octaves: number, seed: number): number {
  let [sum, weight, total] = [0, 1, 0];
  for (let o = 0; o < octaves; o++) {
    const p = period << o;
    sum += weight * noise(u * p, v * p, p, seed + o);
    total += weight;
    weight /= 2;
  }
  return sum / total;
}

function paint(size: number, at: (u: number, v: number) => number[]): Image {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = at((x + 0.5) / size, (y + 0.5) / size);
      for (let k = 0; k < 4; k++) data[(y * size + x) * 4 + k] = Math.round(clamp(c[k] ?? 1) * 255);
    }
  }
  return { kind: "rgba8", size, data };
}

/** Normal map from a height field that repeats over the unit square. */
function normals(size: number, strength: number, height: (u: number, v: number) => number): Image {
  const e = 1 / size;
  return paint(size, (u, v) => {
    const dx = (height(u + e, v) - height(u - e, v)) * strength;
    const dy = (height(u, v + e) - height(u, v - e)) * strength;
    const n = normalize([-dx, -dy, 1]);
    return [n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5, n[2] * 0.5 + 0.5, 1];
  });
}

function panels(u: number, v: number): number {
  const fract = (x: number): number => x - Math.floor(x);
  const edge = (x: number): number => Math.min(x, 1 - x);
  const row = Math.floor(fract(v) * 2);
  const groove = Math.min(edge(fract(u * 2 + row * 0.5)) / 2, edge(fract(v * 2)) / 2);
  const rivet = Math.hypot(edge(fract(u * 2 + row * 0.5)) / 2 - 0.05, edge(fract(v * 2)) / 2 - 0.05);
  return step(0.004, 0.014, groove) * 0.7 + (1 - step(0.008, 0.016, rivet)) * 0.35;
}

/** Linear colour of a night street with bright lamps; values go far above 1. */
export function hdrScene(u: number, v: number): Vec3 {
  const sky = step(0.35, 1, v);
  let [r, g, b] = [mix(0.05, 0.008, sky), mix(0.045, 0.014, sky), mix(0.06, 0.045, sky)];
  const column = Math.floor(u * 9);
  const top = 0.42 + 0.3 * hash(column, 3);
  if (v < top && v > 0.3) {
    [r, g, b] = [0.012, 0.014, 0.02];
    const [wx, wy] = [u * 9 * 5 - column * 5, v * 42];
    const lit = hash(Math.floor(u * 45), Math.floor(wy), 7) > 0.62;
    if (lit && wx % 1 > 0.25 && wx % 1 < 0.8 && wy % 1 > 0.3 && wy % 1 < 0.8) {
      const warm = hash(Math.floor(u * 45), Math.floor(wy), 9);
      [r, g, b] = [1.6 + warm, 1.2 + 0.4 * warm, 0.5];
    }
  }
  if (v <= 0.3) {
    const road = 0.02 + 0.03 * fractal(u, v, 32, 3, 5);
    const stripe = Math.abs(u - 0.5) < 0.006 + 0.02 * (0.3 - v) && (v * 30) % 1 > 0.45 ? 0.5 : 0;
    [r, g, b] = [road + stripe, road + stripe, road * 1.2 + stripe];
  }
  const lamps: [number, number, number, Vec3][] = [
    [0.18, 0.62, 0.016, [26, 15, 5]],
    [0.82, 0.62, 0.016, [26, 15, 5]],
    [0.36, 0.5, 0.01, [6, 12, 30]],
    [0.64, 0.5, 0.01, [30, 5, 9]],
    [0.5, 0.86, 0.03, [9, 10, 12]],
  ];
  for (const [x, y, radius, color] of lamps) {
    const on = 1 - step(radius * 0.8, radius, Math.hypot(u - x, v - y));
    const wet = v < 0.3 ? 0.05 * Math.exp(-(((u - x) / 0.02) ** 2)) * (v / 0.3) : 0;
    [r, g, b] = [r + color[0] * (on + wet), g + color[1] * (on + wet), b + color[2] * (on + wet)];
  }
  return [r, g, b];
}

/** Nearest 7e3 float: 3 exponent bits with a bias of 3, 7 mantissa bits, no sign. Top is 31.875. */
export function encode7e3(value: number): number {
  if (!(value > 0)) return 0;
  if (value >= 31.875) return 1023;
  if (value < 0.25) return Math.round(value * 512);
  const exponent = Math.floor(Math.log2(value)) + 3;
  // Rounding up may carry into the exponent, which is the right result.
  return Math.min((exponent << 7) + Math.round((value / 2 ** (exponent - 3) - 1) * 128), 1023);
}

export function decode7e3(bits: number): number {
  const [exponent, mantissa] = [bits >> 7, bits & 127];
  return exponent === 0 ? mantissa / 512 : (1 + mantissa / 128) * 2 ** (exponent - 3);
}

function hdr(size: number): Image {
  const data = new Float32Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      data.set([...hdrScene((x + 0.5) / size, (y + 0.5) / size), 1], (y * size + x) * 4);
    }
  }
  return { kind: "hdr", size, data };
}

function packed7e3(size: number): Image {
  const data = new Uint32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const [r, g, b] = hdrScene((x + 0.5) / size, (y + 0.5) / size).map(encode7e3) as Vec3;
      data[y * size + x] = ((3 << 30) | (b << 20) | (g << 10) | r) >>> 0;
    }
  }
  return { kind: "7e3", size, data };
}

function skyColor(d: Vec3): number[] {
  const up = d[1];
  const sun = Math.max(0, d[0] * 0.5 + d[1] * 0.45 - d[2] * 0.74);
  const glow = sun ** 8 * 0.5 + sun ** 400 * 2;
  const cloud = step(0.5, 0.75, fractal(d[0] / (Math.abs(up) + 0.25) * 0.12 + 0.5, d[2] / (Math.abs(up) + 0.25) * 0.12 + 0.5, 6, 4, 21));
  if (up < 0) return [0.07 + 0.1 * (1 + up) ** 8, 0.08 + 0.09 * (1 + up) ** 8, 0.1 + 0.08 * (1 + up) ** 8, 1];
  const t = Math.sqrt(up);
  const sky = [mix(0.95, 0.12, t) + glow, mix(0.62, 0.26, t) + glow * 0.7, mix(0.42, 0.55, t) + glow * 0.4];
  return [...sky.map((c) => mix(c, 0.85, cloud * 0.5 * t)), 1];
}

function sky(size: number): Image {
  // Direction of a texel on each face, in the order of TEXTURE_CUBE_MAP_POSITIVE_X and so on.
  const faces: ((s: number, t: number) => Vec3)[] = [
    (s, t) => [1, -t, -s],
    (s, t) => [-1, -t, s],
    (s, t) => [s, 1, t],
    (s, t) => [s, -1, -t],
    (s, t) => [s, -t, 1],
    (s, t) => [-s, -t, -1],
  ];
  return {
    kind: "cube",
    size,
    faces: faces.map((at) => {
      const image = paint(size, (u, v) => skyColor(normalize(at(u * 2 - 1, v * 2 - 1))));
      return (image as Extract<Image, { kind: "rgba8" }>).data;
    }),
  };
}

function volume(size: number): Image {
  const data = new Uint8Array(size ** 3 * 4);
  for (let i = 0; i < size ** 3; i++) {
    const v = Math.round(hash(i % size, Math.floor(i / size) % size, Math.floor(i / size / size)) * 255);
    data.set([v, v, v, 255], i * 4);
  }
  return { kind: "volume", size, data };
}

const IMAGES = {
  metal: () =>
    paint(256, (u, v) => {
      const brushed = fractal(u, v * 0.12, 64, 2, 1);
      const wear = step(0.5, 0.72, fractal(u, v, 5, 5, 2));
      const groove = step(0.004, 0.02, panels(u, v));
      const base = (0.3 + 0.1 * brushed) * mix(0.35, 1, groove);
      return [mix(base, 0.62, wear * 0.6), mix(base, 0.57, wear * 0.6), mix(base * 1.06, 0.5, wear * 0.6), mix(0.45, 0.95, wear)];
    }),
  "panels-normal": () => normals(256, 9, (u, v) => panels(u, v) * 0.5 + fractal(u, v, 48, 2, 3) * 0.02),
  "waves-normal": () => normals(256, 20, (u, v) => fractal(u, v, 5, 4, 11)),
  asphalt: () =>
    paint(256, (u, v) => {
      const grain = fractal(u, v, 64, 2, 31);
      const base = 0.13 + 0.16 * grain;
      const height = clamp(0.72 * fractal(u, v, 3, 3, 33) + 0.28 * grain);
      return [base, base, base * 1.05, height];
    }),
  noise: () => paint(256, (u, v) => [41, 42, 43, 44].map((seed) => fractal(u, v, 6, 4, seed))),
  "scene-hdr": () => hdr(512),
  "scene-7e3": () => packed7e3(512),
  sky: () => sky(128),
  volume: () => volume(16),
} satisfies Record<string, () => Image>;

export type ImageId = keyof typeof IMAGES;

export function buildImage(id: string): Image {
  const build = (IMAGES as Record<string, () => Image>)[id];
  if (!build) throw new Error(`no image called ${id}`);
  return build();
}

/** What to bind when a shader says nothing about a slot. */
export function defaultImage(slot: number, dim: string): ImageId {
  if (dim === "Cube") return "sky";
  if (dim === "3D") return "volume";
  return slot === 0 ? "metal" : slot === 1 ? "panels-normal" : "noise";
}
