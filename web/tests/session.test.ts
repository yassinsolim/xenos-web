import { describe, expect, test } from "vitest";
import { fromHex } from "../src/core";
import { keepDefs, sourceOf, uniformsFor } from "../src/session";
import { core, preset, report } from "./load";

describe("editing", () => {
  test("literals survive an edit of the hex dump", () => {
    const before = report(core.text(preset("surface").source));
    const bare = report(core.text(before.hex, {}, before.stage));
    expect(bare.defs.floats).toEqual({});
    const merged = report(core.text(keepDefs(bare.source, before.source)));
    expect(merged.defs).toEqual(before.defs);
    expect(merged.hex).toBe(before.hex);
  });

  test("assembly files keep their comments, binaries are disassembled", () => {
    const text = preset("water").source;
    const r = report(core.text(text));
    expect(sourceOf(new TextEncoder().encode(text.replaceAll("\n", "\r\n")), r)).toBe(text);
    expect(sourceOf(fromHex(r.hex), r)).toBe(r.source);
  });

  test("constants without a preset get sliders, defined ones do not", () => {
    const r = report(
      core.text("xps_3_0\ndef c1, 1, 2, 3, 4\n    alloc colors\n    exece\n    mad oC0, c0, c1, c7\n"),
    );
    expect(uniformsFor(r, null).map((u) => [u.reg, u.kind])).toEqual([[0, "values"], [7, "time"]]);
  });
});
