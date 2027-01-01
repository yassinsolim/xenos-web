import type { Preset, Report, Uniform } from "./types";

const DEF = /^\s*def[ib]?\s/i;

/** Puts the literal definitions of `old` into `source`, which was made from bare microcode. */
export function keepDefs(source: string, old: string): string {
  const defs = old.split("\n").filter((line) => DEF.test(line));
  const [stage = "", ...rest] = source.split("\n").filter((line) => !DEF.test(line));
  return [stage, ...defs, ...rest].join("\n");
}

/** What the editor shows for a file: its own text when it is assembly, else the disassembly. */
export function sourceOf(bytes: Uint8Array, report: Report): string {
  const text = new TextDecoder().decode(bytes);
  return /^\s*x?[vp]s_3_0\b/m.test(text) ? text.replaceAll("\r\n", "\n") : report.source;
}

/**
 * Controls of the constants c0 to c7: those of the preset, then a plain set of sliders for every
 * other one the shader names and does not define. Without a preset, c6 is the camera and c7 time.
 */
export function uniformsFor(report: Report, preset: Preset | null): Uniform[] {
  const known = preset?.uniforms ?? [];
  const taken = new Set([...known.map((u) => u.reg), ...Object.keys(report.defs.floats).map(Number)]);
  const named = new Set([...report.source.matchAll(/\bc(\d+)\b/g)].map((m) => Number(m[1])));
  const extra = [0, 1, 2, 3, 4, 5, 6, 7].filter((reg) => named.has(reg) && !taken.has(reg));
  return [
    ...known,
    ...extra.map((reg): Uniform => {
      const kind = preset || reg < 6 ? "values" : reg === 6 ? "camera" : "time";
      const name = { values: "Constant", color: "", camera: "Camera", time: "Time" }[kind];
      return { reg, name, kind, value: [0.5, 0.5, 0.5, 1], min: -2, max: 2, labels: ["x", "y", "z", "w"] };
    }),
  ];
}
