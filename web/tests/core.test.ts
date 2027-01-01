import { describe, expect, test } from "vitest";
import { fromHex, toHex } from "../src/core";
import type { BackendId, TargetId } from "../src/types";
import { core, errors, preset, presets, report } from "./load";

describe.each(presets.map((p) => [p.id, p] as const))("preset %s", (_, p) => {
  const r = report(core.text(p.source));

  test("survives assembly, bytes and disassembly", () => {
    const again = report(core.file(fromHex(r.hex), {}, r.stage));
    expect(again.hex).toBe(r.hex);
    expect(report(core.text(again.source)).hex).toBe(r.hex);
  });

  test("source map spans stay inside the code and cover every instruction", () => {
    for (const output of Object.values(r.targets)) {
      const lines = output.code.trimEnd().split("\n").length;
      const mapped = new Set<number>();
      for (const { ir, start, end } of output.spans) {
        expect(start).toBeGreaterThan(0);
        expect(end).toBeGreaterThanOrEqual(start);
        expect(end).toBeLessThanOrEqual(lines);
        mapped.add(ir);
      }
      const missing = r.lines.filter((l) => l.kind !== "cf" && l.text !== "nop" && !mapped.has(l.ir));
      expect(missing).toEqual([]);
    }
  });

  test("findings point at listed instructions", () => {
    const known = new Set(r.lines.map((l) => l.ir));
    for (const finding of Object.values(r.lint).flat()) {
      for (const node of finding.nodes) expect(known.has(node)).toBe(true);
    }
  });
});

describe("bridge", () => {
  test("each target is written in its own language", () => {
    const { targets } = report(core.text(preset("surface").source));
    const marks: Record<TargetId, RegExp> = {
      wgsl: /@fragment/,
      glsl: /^#version 300 es/,
      glsl450: /^#version 450/,
      hlsl: /SV_Target/i,
    };
    for (const [id, mark] of Object.entries(marks)) expect(targets[id as TargetId].code).toMatch(mark);
  });

  test("the hazard showcase trips every backend", () => {
    const { lint } = report(core.text(preset("hazards").source));
    const has = (id: BackendId, rule: string) => lint[id].some((f) => f.rule === rule);
    expect(has("turnip", "unguarded-reciprocal")).toBe(true);
    expect(has("nvk", "dependent-fetches")).toBe(true);
    expect(has("metal", "late-depth")).toBe(true);
  });

  test("options and workload reach the core", () => {
    const { source } = preset("surface");
    const strict = report(core.text(source, { options: { legacyMul: false } }));
    const legacy = report(core.text(source, { options: { legacyMul: true } }));
    expect(strict.targets.glsl.code).not.toBe(legacy.targets.glsl.code);
    const at = (width: number, height: number) => report(core.text(source, { workload: { width, height } })).x1_ms[0];
    expect(at(1920, 1080) / at(1280, 720)).toBeCloseTo(2.25, 5);
  });

  test("errors name their line", () => {
    const [first] = errors(core.text("xps_3_0\n    exece\n    bogus r0, r1\n"));
    expect(first?.line).toBe(3);
  });

  test("malformed files are reported and leave the core usable", () => {
    let seed = 7;
    const random = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 16;
    for (let n = 0; n < 150; n++) {
      const result = core.file(Uint8Array.from({ length: random() % 200 }, () => random() & 255));
      if ("errors" in result) {
        expect(result.errors.length).toBeGreaterThan(0);
        for (const e of result.errors) expect(e.message).not.toMatch(/internal error/);
      }
    }
    expect(errors(core.file(new Uint8Array())).length).toBeGreaterThan(0);
    expect(report(core.text(preset("bloom").source)).stage).toBe("pixel");
  });

  test("hex conversion", () => {
    expect(toHex(Uint8Array.of(0, 10, 255))).toBe("000aff");
    expect(fromHex("00 0A\nFF")).toEqual(Uint8Array.of(0, 10, 255));
  });
});
