// Mirrors the JSON of `xenos_core::report::Report` and `xenos_core::presets::Preset`.

export type Stage = "vertex" | "pixel";
export type TargetId = "wgsl" | "glsl" | "glsl450" | "hlsl";
export type BackendId = "turnip" | "nvk" | "metal";
export type Severity = "info" | "warning" | "error";
export type Vec4 = [number, number, number, number];

export interface Line {
  ir: number;
  kind: "cf" | "alu" | "vfetch" | "tfetch" | "raw";
  addr: number;
  label: string | null;
  serialize: boolean;
  pred: boolean | null;
  /** The whole instruction, or the vector half of an ALU instruction. */
  text: string;
  scalar: string | null;
  residue: string | null;
  hex: string;
}

export interface Attribute {
  name: string;
  location: number;
  slot: number;
  /** In dwords, like `stride`. */
  offset: number;
  stride: number;
  format: string;
  signed: boolean;
  integer: boolean;
  packed: boolean;
}

export interface TextureUse {
  slot: number;
  dim: "1D" | "2D" | "3D" | "Cube";
  name: string;
}

export interface Output {
  target: TargetId;
  stage: Stage;
  code: string;
  spans: { ir: number; start: number; end: number }[];
  warnings: { ir: number | null; message: string }[];
  attributes: Attribute[];
  textures: TextureUse[];
  interpolators: number[];
  colors: number[];
  writes_depth: boolean;
  constants: number[];
  uses_memory: boolean;
}

export interface Finding {
  rule: string;
  severity: Severity;
  title: string;
  detail: string;
  fix: string;
  nodes: number[];
}

export interface Analysis {
  counts: {
    cf: number;
    exec: number;
    alu: number;
    vfetch: number;
    tfetch: number;
    unknown: number;
    vector: number;
    scalar: number;
    dual: number;
    predicated: number;
    kills: number;
    memexports: number;
  };
  opcodes: Record<string, number>;
  dual_issue_percent: number;
  lane_percent: number;
  alu_tex_ratio: number | null;
  gpr_allocated: number;
  gpr_peak: number;
  gpr_peak_at: number;
  pressure: number[];
  /** Cells are a combination of LIVE, READ and WRITE, one per node. */
  lifetimes: { reg: number; cells: number[] }[];
  deps: { from: number; to: number; reg: number; mask: number }[];
  inputs: [number, number][];
  fetch_depth: number;
  dependent_fetches: number[];
  work: { alu: number; tfetch: number; scalar_ops: number; unknown_loops: boolean };
  throughput: { per_clock: number; bound_by: string } | null;
}

export interface Report {
  stage: Stage;
  source: string;
  hex: string;
  /** Non-finite floats arrive as null. */
  defs: {
    floats: Record<string, (number | null)[]>;
    loops: Record<string, [number, number, number]>;
    bools: Record<string, boolean>;
  };
  lines: Line[];
  analysis: Analysis;
  targets: Record<TargetId, Output>;
  preview: Output;
  lint: Record<BackendId, Finding[]>;
  x1_ms: [number, number];
}

export interface Uniform {
  reg: number;
  name: string;
  kind: "values" | "color" | "time" | "camera";
  value: Vec4;
  min: number;
  max: number;
  labels: string[];
}

export interface Preset {
  id: string;
  name: string;
  summary: string;
  stage: Stage;
  mesh: string;
  source: string;
  uniforms: Uniform[];
  textures: [number, string][];
}

export interface Message {
  /** 1-based; 0 when the message is about the whole input. */
  line: number;
  message: string;
}

export const LIVE = 1;
export const READ = 2;
export const WRITE = 4;
