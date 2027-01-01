import type { Vec4 } from "./types";

export type Vec3 = [number, number, number];
/** Four rows; a point is transformed by one dot product per row, as `dp4` does. */
export type Mat4 = [Vec4, Vec4, Vec4, Vec4];

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const normalize = (a: Vec3): Vec3 => scale(a, 1 / (Math.hypot(...a) || 1));

export function multiply(a: Mat4, b: Mat4): Mat4 {
  return a.map((row) =>
    [0, 1, 2, 3].map((c) => row.reduce((sum, v, k) => sum + v * b[k as 0][c as 0], 0)),
  ) as Mat4;
}

export function transform(m: Mat4, p: Vec4): Vec4 {
  return m.map((row) => row.reduce((sum, v, k) => sum + v * p[k as 0], 0)) as Vec4;
}

/** OpenGL clip space: z runs from -w to w. */
export function perspective(fovY: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1 / Math.tan(fovY / 2);
  return [
    [f / aspect, 0, 0, 0],
    [0, f, 0, 0],
    [0, 0, (far + near) / (near - far), (2 * far * near) / (near - far)],
    [0, 0, -1, 0],
  ];
}

export function lookAt(eye: Vec3, target: Vec3, up: Vec3): Mat4 {
  const z = normalize(sub(eye, target));
  const x = normalize(cross(up, z));
  const y = cross(z, x);
  return [
    [...x, -dot(x, eye)],
    [...y, -dot(y, eye)],
    [...z, -dot(z, eye)],
    [0, 0, 0, 1],
  ];
}

export const IDENTITY: Mat4 = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];

/** Rotation about the z axis through a point on the x axis. */
export function rotateZAt(angle: number, x: number): Mat4 {
  const [s, c] = [Math.sin(angle), Math.cos(angle)];
  return [
    [c, -s, 0, x - c * x],
    [s, c, 0, -s * x],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
}
