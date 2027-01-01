import { describe, expect, test } from "vitest";
import { tokenize } from "../src/highlight";
import { IDENTITY, lookAt, multiply, perspective, rotateZAt, transform } from "../src/math";
import { buildMesh, MESH_NAMES, STRIDE, type MeshId } from "../src/meshes";
import { fillConstants, fillFlow } from "../src/preview";
import { buildImage, decode7e3, encode7e3 } from "../src/textures";
import type { Vec4 } from "../src/types";
import { core, presets, report } from "./load";

describe("meshes", () => {
  test.each(Object.keys(MESH_NAMES) as MeshId[])("%s is well formed", (id) => {
    const { vertices, indices, edges } = buildMesh(id);
    const f = new Float32Array(vertices);
    const count = f.length / STRIDE;
    expect(Number.isInteger(count)).toBe(true);
    expect(indices.length % 3).toBe(0);
    expect(edges.length % 2).toBe(0);
    for (const i of indices) if (i >= count) throw new Error(`index ${i} of ${count}`);
    for (let v = 0; v < count; v++) {
      const at = v * STRIDE;
      const n = Math.hypot(f[at + 3]!, f[at + 4]!, f[at + 5]!);
      if (Math.abs(n - 1) > 1e-3) throw new Error(`normal of vertex ${v} has length ${n}`);
    }
  });
});

describe("maths", () => {
  test("the camera looks at the origin", () => {
    const clip = transform(multiply(perspective(0.8, 1.5, 0.1, 10), lookAt([1, 2, 3], [0, 0, 0], [0, 1, 0])), [0, 0, 0, 1]);
    expect(clip[0]).toBeCloseTo(0);
    expect(clip[1]).toBeCloseTo(0);
    expect(clip[3]).toBeCloseTo(Math.sqrt(14));
  });

  test("a joint does not move under its own rotation", () => {
    const p = transform(rotateZAt(0.7, 0.3), [0.3, 0, 0, 1]);
    [0.3, 0, 0, 1].forEach((v, i) => expect(p[i as 0]).toBeCloseTo(v));
  });
});

test("7e3 floats", () => {
  expect(decode7e3(0)).toBe(0);
  expect(decode7e3(0x3ff)).toBe(31.875);
  for (let bits = 0; bits < 1024; bits++) expect(encode7e3(decode7e3(bits))).toBe(bits);
  expect(encode7e3(1000)).toBe(0x3ff);
});

test("every texture a preset names exists", () => {
  for (const [, id] of presets.flatMap((p) => p.textures)) expect(() => buildImage(id)).not.toThrow();
});

describe("constants", () => {
  const frame = { time: 2, eye: [1, 2, 3] as [number, number, number], clip: IDENTITY, world: IDENTITY };

  test("literals win over sliders", () => {
    const r = report(core.text("xps_3_0\ndef c0, 1, 2, 3, 4\n    alloc colors\n    exece\n    mov oC0, c0\n"));
    const out = new Float32Array(1024);
    fillConstants(out, r, new Map<number, Vec4>([[0, [9, 9, 9, 9]], [1, [5, 6, 7, 8]]]), [], frame);
    expect([...out.slice(0, 8)]).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });

  test("flow constants are packed for std140", () => {
    const r = report(
      core.text("xps_3_0\ndefb b33, true\ndefi i2, 5, 1, -2\n    alloc colors\n    exece\n    mov oC0, c0\n"),
    );
    const buffer = fillFlow(r);
    expect(new Uint32Array(buffer)[1]).toBe(2);
    expect([...new Int32Array(buffer, 32 + 2 * 16, 3)]).toEqual([5, 1, -2]);
  });
});

test("highlighting never changes the text", () => {
  for (const p of presets) {
    const r = report(core.text(p.source));
    for (const [text, language] of [[p.source, "xenos"], [r.targets.wgsl.code, "wgsl"], [r.targets.hlsl.code, "hlsl"]] as const) {
      for (const line of text.split("\n")) expect(tokenize(line, language).map(([, t]) => t).join("")).toBe(line);
    }
  }
});
