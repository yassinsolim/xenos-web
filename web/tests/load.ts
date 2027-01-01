import { readFileSync } from "node:fs";
import { Core, type Result } from "../src/core";
import type { Message, Preset, Report } from "../src/types";

export const core = new Core(new WebAssembly.Module(readFileSync(new URL("../src/wasm/xenos.wasm", import.meta.url))));
export const presets: Preset[] = core.presets();

export function preset(id: string): Preset {
  const found = presets.find((p) => p.id === id);
  if (!found) throw new Error(`no preset ${id}`);
  return found;
}

export function report(result: Result): Report {
  if ("errors" in result) throw new Error(JSON.stringify(result.errors));
  return result.report;
}

export function errors(result: Result): Message[] {
  if ("report" in result) throw new Error("expected an error");
  return result.errors;
}
