import type { Message, Preset, Report, Stage } from "./types";

interface Exports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  xe_alloc(length: number): number;
  xe_call(): number;
}

export interface Settings {
  options?: { legacyMul?: boolean };
  workload?: { width?: number; height?: number; fps?: number };
}

export type Result = { report: Report } | { errors: Message[] };

/** The Rust core. Requests and responses are JSON in the memory of the module. */
export class Core {
  #module: WebAssembly.Module;
  #wasm: Exports;

  constructor(module: WebAssembly.Module) {
    this.#module = module;
    this.#wasm = this.#start();
  }

  static async fetch(url: string): Promise<Core> {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    return new Core(await WebAssembly.compile(await response.arrayBuffer()));
  }

  presets(): Preset[] {
    return (this.#call({ op: "presets" }) as { presets: Preset[] }).presets;
  }

  /** Assembly or a hex dump. */
  text(text: string, settings: Settings = {}, stage?: Stage): Result {
    return this.#call({ op: "text", text, stage, settings }) as Result;
  }

  /** The bytes of a file: container, microcode, hex dump or assembly. */
  file(bytes: Uint8Array, settings: Settings = {}, stage?: Stage): Result {
    return this.#call({ op: "file", hex: toHex(bytes), stage, settings }) as Result;
  }

  #start(): Exports {
    return new WebAssembly.Instance(this.#module).exports as Exports;
  }

  #call(request: object): unknown {
    const input = new TextEncoder().encode(JSON.stringify(request));
    try {
      const at = this.#wasm.xe_alloc(input.length);
      // The memory can move on every call, so views are made fresh each time.
      new Uint8Array(this.#wasm.memory.buffer, at, input.length).set(input);
      const out = this.#wasm.xe_call();
      const length = new DataView(this.#wasm.memory.buffer).getUint32(out, true);
      return JSON.parse(new TextDecoder().decode(new Uint8Array(this.#wasm.memory.buffer, out + 4, length)));
    } catch (error) {
      // After a trap the instance is in an unknown state.
      this.#wasm = this.#start();
      return { errors: [{ line: 0, message: `internal error: ${String(error)}` }] };
    }
  }
}

export function toHex(bytes: Uint8Array): string {
  let out = "";
  for (const byte of bytes) out += byte.toString(16).padStart(2, "0");
  return out;
}

export function fromHex(text: string): Uint8Array<ArrayBuffer> {
  const digits = text.replace(/\s+/g, "");
  return Uint8Array.from({ length: digits.length / 2 }, (_, i) => parseInt(digits.slice(2 * i, 2 * i + 2), 16));
}
