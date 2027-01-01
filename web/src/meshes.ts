import { add, cross, dot, normalize, scale, sub, type Vec3 } from "./math";

/** Vertex layout shared by all meshes, in dwords. It matches what the vertex presets fetch. */
export const STRIDE = 14;
export const LAYOUT = { position: 0, normal: 3, uv: 6, tangent: 8, weights: 12, bones: 13 } as const;

export interface Mesh {
  /** Raw dwords: floats, except weights and bone indices, which are four bytes each. */
  vertices: ArrayBuffer;
  indices: Uint32Array<ArrayBuffer>;
  /** Index pairs of every triangle edge, each edge once. */
  edges: Uint32Array<ArrayBuffer>;
}

export const MESH_NAMES = {
  sphere: "Sphere",
  torusknot: "Torus knot",
  gun: "Hard surface",
  quad: "Quad",
  plane: "Plane",
} as const;
export type MeshId = keyof typeof MESH_NAMES;

/** Bone pivots along x; weights blend between the two nearest. */
export const BONE_X = [-0.9, -0.3, 0.3, 0.9] as const;

class Builder {
  readonly vertices: { p: Vec3; n: Vec3; t: Vec3; uv: [number, number] }[] = [];
  readonly indices: number[] = [];

  vertex(p: Vec3, n: Vec3, t: Vec3, uv: [number, number]): number {
    return this.vertices.push({ p, n: normalize(n), t: normalize(t), uv }) - 1;
  }

  /** A grid over the unit square; `at` maps (u, v) to a vertex. */
  grid(columns: number, rows: number, at: (u: number, v: number) => number): void {
    const ids: number[] = [];
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= columns; i++) ids.push(at(i / columns, j / rows));
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < columns; i++) {
        const a = j * (columns + 1) + i;
        const [p, q, r, s] = [ids[a]!, ids[a + 1]!, ids[a + columns + 2]!, ids[a + columns + 1]!];
        this.indices.push(p, q, r, p, r, s);
      }
    }
  }

  /** A flat convex polygon whose texture is projected along its normal. */
  facet(points: Vec3[], outward: Vec3): void {
    let n = normalize(cross(sub(points[1]!, points[0]!), sub(points[2]!, points[0]!)));
    if (dot(n, outward) < 0) {
      points = points.toReversed();
      n = scale(n, -1);
    }
    const t = normalize(cross(Math.abs(n[1]) > 0.9 ? [0, 0, -Math.sign(n[1])] : [0, 1, 0], n));
    const b = cross(n, t);
    const ids = points.map((p) => this.vertex(p, n, t, [dot(p, t), dot(p, b)]));
    for (let i = 2; i < ids.length; i++) this.indices.push(ids[0]!, ids[i - 1]!, ids[i]!);
  }

  /** A box with chamfered edges. */
  box(center: Vec3, half: Vec3, bevel: number): void {
    const corner = (s: Vec3, full: number): Vec3 =>
      add(center, [0, 1, 2].map((k) => s[k as 0] * (half[k as 0] - (k === full ? 0 : bevel))) as Vec3);
    const signs = [-1, 1];
    for (let axis = 0; axis < 3; axis++) {
      const [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
      const make = (a: number, b: number, c: number): Vec3 => {
        const s: Vec3 = [0, 0, 0];
        [s[axis], s[u], s[v]] = [a, b, c];
        return s;
      };
      for (const a of signs) {
        const face = [make(a, -1, -1), make(a, 1, -1), make(a, 1, 1), make(a, -1, 1)];
        this.facet(face.map((s) => corner(s, axis)), make(a, 0, 0));
        // The edges along `v`, between the faces of `axis` and `u`.
        for (const b of signs) {
          const [low, high] = [make(a, b, -1), make(a, b, 1)];
          this.facet([corner(low, axis), corner(low, u), corner(high, u), corner(high, axis)], make(a, b, 0));
        }
      }
    }
    for (const x of signs) for (const y of signs) for (const z of signs) {
      const s: Vec3 = [x, y, z];
      this.facet([corner(s, 0), corner(s, 1), corner(s, 2)], s);
    }
  }

  /** A tube along x with flat ends. `inner` leaves a bore at the +x end. */
  cylinder(from: Vec3, length: number, radius: number, inner = 0): void {
    const sides = 28;
    const ring = (a: number, r: number, x: number): Vec3 => add(from, [x, r * Math.cos(a), r * Math.sin(a)]);
    this.grid(sides, 1, (u, v) => {
      const a = u * 2 * Math.PI;
      return this.vertex(ring(a, radius, v * length), [0, Math.cos(a), Math.sin(a)], [1, 0, 0], [v * length, u * 2 * Math.PI * radius]);
    });
    for (let i = 0; i < sides; i++) {
      const [a, b] = [(i / sides) * 2 * Math.PI, ((i + 1) / sides) * 2 * Math.PI];
      this.facet([ring(a, 0, 0), ring(a, radius, 0), ring(b, radius, 0)], [-1, 0, 0]);
      if (inner > 0) {
        this.facet([ring(a, inner, length), ring(a, radius, length), ring(b, radius, length), ring(b, inner, length)], [1, 0, 0]);
        const mid = (a + b) / 2;
        const inward: Vec3 = [0, -Math.cos(mid), -Math.sin(mid)];
        const deep = length * 0.7;
        this.facet([ring(a, inner, length), ring(b, inner, length), ring(b, inner, deep), ring(a, inner, deep)], inward);
        this.facet([ring(a, 0, deep), ring(a, inner, deep), ring(b, inner, deep)], [1, 0, 0]);
      } else {
        this.facet([ring(a, 0, length), ring(a, radius, length), ring(b, radius, length)], [1, 0, 0]);
      }
    }
  }

  finish(): Mesh {
    const vertices = new ArrayBuffer(this.vertices.length * STRIDE * 4);
    const floats = new Float32Array(vertices);
    const bytes = new Uint8Array(vertices);
    this.vertices.forEach(({ p, n, t, uv }, i) => {
      const at = i * STRIDE;
      floats.set([...p, ...n, ...uv, ...t, 1], at);
      const { weights, bones } = skin(p[0]);
      bytes.set(weights, (at + LAYOUT.weights) * 4);
      bytes.set(bones, (at + LAYOUT.bones) * 4);
    });
    const indices = new Uint32Array(this.indices);
    return { vertices, indices, edges: edges(indices) };
  }
}

/** Weights (sum 255) and indices of the bones that move a vertex at `x`. */
export function skin(x: number): { weights: number[]; bones: number[] } {
  const at = Math.min(Math.max((x - BONE_X[0]) / (BONE_X[1] - BONE_X[0]), 0), BONE_X.length - 1);
  const first = Math.min(Math.floor(at), BONE_X.length - 2);
  const second = Math.round((at - first) * 255);
  return { weights: [255 - second, second, 0, 0], bones: [first, first + 1, 0, 0] };
}

function edges(indices: Uint32Array): Uint32Array<ArrayBuffer> {
  const seen = new Set<number>();
  const out: number[] = [];
  for (let i = 0; i < indices.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const [a, b] = [indices[i + k]!, indices[i + ((k + 1) % 3)]!];
      const key = Math.min(a, b) * 0x200000 + Math.max(a, b);
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(a, b);
    }
  }
  return new Uint32Array(out);
}

function sphere(b: Builder): void {
  b.grid(48, 24, (u, v) => {
    const [a, h] = [u * 2 * Math.PI, (v - 0.5) * Math.PI];
    const n: Vec3 = [Math.cos(h) * Math.sin(a), Math.sin(h), Math.cos(h) * Math.cos(a)];
    return b.vertex(n, n, [Math.cos(a), 0, -Math.sin(a)], [u * 2, v]);
  });
}

function torusKnot(b: Builder): void {
  const center = (t: number): Vec3 => {
    const r = 0.62 * (2 + Math.cos(3 * t)) * 0.5;
    return [r * Math.cos(2 * t), r * Math.sin(2 * t), 0.62 * Math.sin(3 * t) * 0.5];
  };
  b.grid(160, 12, (u, v) => {
    const [t, a] = [u * 2 * Math.PI, -v * 2 * Math.PI];
    const p = center(t);
    const along = normalize(sub(center(t + 0.001), center(t - 0.001)));
    const side = normalize(cross(along, add(center(t + 0.001), p)));
    const up = cross(side, along);
    const n = add(scale(side, Math.cos(a)), scale(up, Math.sin(a)));
    return b.vertex(add(p, scale(n, 0.19)), n, along, [u * 12, v]);
  });
}

function flat(b: Builder, size: number, cells: number, up: boolean): void {
  b.grid(cells, cells, (u, v) => {
    const [x, y] = [(u - 0.5) * 2 * size, (v - 0.5) * 2 * size];
    return b.vertex(up ? [x, 0, -y] : [x, y, 0], up ? [0, 1, 0] : [0, 0, 1], [1, 0, 0], [u, v]);
  });
}

/** An invented carbine-like shape: enough flat faces, bevels and tubes to judge a surface shader. */
function gun(b: Builder): void {
  b.box([-0.1, 0.1, 0], [0.5, 0.15, 0.085], 0.025); // receiver
  b.box([0.62, 0.11, 0], [0.3, 0.1, 0.075], 0.03); // handguard
  b.cylinder([0.9, 0.12, 0], 0.34, 0.032); // barrel
  b.cylinder([1.2, 0.12, 0], 0.16, 0.055, 0.03); // muzzle brake
  b.box([0.1, 0.28, 0], [0.78, 0.022, 0.04], 0.008); // rail
  for (let i = 0; i < 12; i++) b.box([-0.6 + i * 0.125, 0.31, 0], [0.03, 0.016, 0.045], 0.005);
  b.box([-0.05, 0.37, 0], [0.13, 0.03, 0.045], 0.01); // sight mount
  b.cylinder([-0.22, 0.465, 0], 0.36, 0.078, 0.06); // sight
  b.box([0.08, -0.22, 0], [0.085, 0.22, 0.05], 0.018); // magazine
  b.box([-0.36, -0.19, 0], [0.065, 0.19, 0.05], 0.022); // grip
  b.box([-0.14, -0.14, 0], [0.16, 0.012, 0.02], 0.004); // trigger guard
  b.cylinder([-0.86, 0.12, 0], 0.28, 0.05); // stock tube
  b.box([-1.0, 0.05, 0], [0.19, 0.13, 0.06], 0.03); // stock
  b.box([-1.2, 0.02, 0], [0.025, 0.19, 0.065], 0.012); // butt pad
}

const SHAPES: Record<MeshId, (b: Builder) => void> = {
  sphere,
  torusknot: torusKnot,
  gun,
  quad: (b) => flat(b, 1, 2, false),
  plane: (b) => flat(b, 1.4, 48, true),
};

export function buildMesh(id: MeshId): Mesh {
  const builder = new Builder();
  SHAPES[id](builder);
  return builder.finish();
}
