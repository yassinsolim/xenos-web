import { IDENTITY, lookAt, multiply, normalize, perspective, rotateZAt, scale, type Mat4, type Vec3 } from "./math";
import { BONE_X, buildMesh, STRIDE, type MeshId } from "./meshes";
import { buildImage, defaultImage, type Image } from "./textures";
import type { Attribute, Output, Report, Uniform, Vec4 } from "./types";

export type Overlay = "off" | "cost" | "pressure";

export interface View {
  yaw: number;
  pitch: number;
  distance: number;
}

const VIEWS: Record<MeshId, View> = {
  sphere: { yaw: 0, pitch: 0.2, distance: 3.1 },
  torusknot: { yaw: 0, pitch: 0.15, distance: 3.6 },
  gun: { yaw: 0.45, pitch: 0.25, distance: 3.5 },
  quad: { yaw: 0, pitch: 0, distance: 2.75 },
  plane: { yaw: 0.5, pitch: 0.26, distance: 3.5 },
};

/** Full scale of the overlays: instructions per pixel and live registers. */
export const COST_SCALE = 128;
export const PRESSURE_SCALE = 32;

// Constant registers the preview fills in for vertex shaders.
const CLIP_ROWS = 8;
const WORLD_ROWS = 12;
const BONE_ROWS = 16;

const FOV = 0.75;

/** Values for all 256 constants. `def` wins over everything, as on the console. */
export function fillConstants(
  out: Float32Array,
  report: Report,
  values: ReadonlyMap<number, Vec4>,
  uniforms: readonly Uniform[],
  frame: { time: number; eye: Vec3; clip: Mat4; world: Mat4 },
): void {
  out.fill(0);
  const set = (reg: number, value: readonly number[]): void => out.set(value, reg * 4);
  for (const [reg, value] of values) set(reg, value);
  for (const u of uniforms) {
    if (u.kind === "camera") set(u.reg, [...frame.eye, 1]);
    if (u.kind === "time") set(u.reg, [frame.time, Math.sin(frame.time), Math.cos(frame.time), 1]);
  }
  if (report.stage === "vertex") {
    frame.clip.forEach((row, i) => set(CLIP_ROWS + i, row));
    frame.world.slice(0, 3).forEach((row, i) => set(WORLD_ROWS + i, row));
    BONE_X.forEach((x, bone) => {
      const swing = 0.3 * Math.sin(frame.time * 1.6) * (bone - 1.5);
      rotateZAt(swing, x).slice(0, 3).forEach((row, i) => set(BONE_ROWS + bone * 3 + i, row));
    });
  }
  for (const [reg, value] of Object.entries(report.defs.floats)) set(Number(reg), value.map((v) => v ?? 0));
}

/** The boolean and loop constants: 256 bits, then 32 loops of count, start and step. */
export function fillFlow(report: Report): ArrayBuffer {
  const buffer = new ArrayBuffer(2 * 16 + 32 * 16);
  const words = new Uint32Array(buffer);
  for (const [index, on] of Object.entries(report.defs.bools)) {
    if (on) words[Number(index) >> 5]! |= 1 << (Number(index) & 31);
  }
  const loops = new Int32Array(buffer, 32);
  // A loop without a known count runs once, so that its body is visible.
  for (let i = 0; i < 32; i++) loops.set(report.defs.loops[i] ?? [1, 0, 1], i * 4);
  return buffer;
}

/** A vertex shader that feeds a pixel shader: uv, normal, tangent, world position, depth. */
export function companionVertex(interpolators: readonly number[]): string {
  const values: Record<number, string> = {
    0: "vec4(uv, 0.0, 1.0)",
    1: "vec4(turn(normal), 0.0)",
    2: "vec4(turn(tangent.xyz), tangent.w)",
    3: "vec4(world, 1.0)",
    4: "vec4(gl_Position.z / gl_Position.w * 0.5 + 0.5)",
  };
  return `#version 300 es
precision highp float;
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec4 tangent;
uniform vec4 clip_rows[4];
uniform vec4 world_rows[3];
${interpolators.map((i) => `out vec4 v${i};`).join("\n")}
vec3 turn(vec3 d) {
    return vec3(dot(world_rows[0].xyz, d), dot(world_rows[1].xyz, d), dot(world_rows[2].xyz, d));
}
void main() {
    vec4 p = vec4(position, 1.0);
    vec3 world = vec3(dot(world_rows[0], p), dot(world_rows[1], p), dot(world_rows[2], p));
    gl_Position = vec4(dot(clip_rows[0], p), dot(clip_rows[1], p), dot(clip_rows[2], p), dot(clip_rows[3], p));
${interpolators.map((i) => `    v${i} = ${values[i] ?? "vec4(0.0)"};`).join("\n")}
}
`;
}

/** A pixel shader that shows what a vertex shader exports: uv in o0, normal in o1, colour in o2. */
export function companionPixel(interpolators: readonly number[]): string {
  const has = (i: number): boolean => interpolators.includes(i);
  return `#version 300 es
precision highp float;
${interpolators.map((i) => `in vec4 v${i};`).join("\n")}
in vec2 xe_stats;
uniform vec4 xe_view;
out vec4 color;
vec3 heat(float t) {
    vec3 c = mix(vec3(0.05, 0.08, 0.20), vec3(0.00, 0.55, 0.60), smoothstep(0.0, 0.35, t));
    c = mix(c, vec3(0.95, 0.75, 0.15), smoothstep(0.35, 0.7, t));
    return mix(c, vec3(0.90, 0.15, 0.10), smoothstep(0.7, 1.0, t));
}
void main() {
    vec3 n = ${has(1) ? "normalize(v1.xyz)" : "vec3(0.0, 0.0, 1.0)"};
    float light = 0.25 + 0.75 * max(dot(n, normalize(vec3(0.5, 0.7, 0.6))), 0.0) + 0.15 * max(-n.y, 0.0);
    vec3 base = ${has(2) ? "clamp(v2.xyz + v2.w * 0.5, 0.0, 1.0)" : "vec3(0.7)"};
    vec2 cell = floor(${has(0) ? "v0.xy" : "vec2(0.0)"} * 4.0);
    base *= 0.8 + 0.2 * mod(cell.x + cell.y, 2.0);
    color = vec4(base * light, 1.0);
    if (xe_view.x > 0.5) {
        float t = xe_view.x < 1.5 ? xe_stats.x / xe_view.y : xe_stats.y / xe_view.z;
        color = vec4(heat(clamp(t, 0.0, 1.0)), 1.0);
    }
}
`;
}

/** Components, GL type and bytes of a vertex format. */
function glFormat(gl: WebGL2RenderingContext, a: Attribute): [number, number, number] {
  const pick = (signed: number, unsigned: number): number => (a.signed ? signed : unsigned);
  const int = pick(gl.INT, gl.UNSIGNED_INT);
  const short = pick(gl.SHORT, gl.UNSIGNED_SHORT);
  switch (a.format) {
    case "FMT_8_8_8_8": return [4, pick(gl.BYTE, gl.UNSIGNED_BYTE), 4];
    case "FMT_2_10_10_10": return [4, pick(gl.INT_2_10_10_10_REV, gl.UNSIGNED_INT_2_10_10_10_REV), 4];
    case "FMT_16_16": return [2, short, 4];
    case "FMT_16_16_16_16": return [4, short, 8];
    case "FMT_16_16_FLOAT": return [2, gl.HALF_FLOAT, 4];
    case "FMT_16_16_16_16_FLOAT": return [4, gl.HALF_FLOAT, 8];
    case "FMT_32": return [1, int, 4];
    case "FMT_32_32": return [2, int, 8];
    case "FMT_32_32_32_32": return [4, int, 16];
    case "FMT_32_FLOAT": return [1, gl.FLOAT, 4];
    case "FMT_32_32_FLOAT": return [2, gl.FLOAT, 8];
    case "FMT_32_32_32_FLOAT": return [3, gl.FLOAT, 12];
    case "FMT_32_32_32_32_FLOAT": return [4, gl.FLOAT, 16];
    default: return [1, gl.UNSIGNED_INT, 4];
  }
}

interface GpuMesh {
  vertices: WebGLBuffer;
  indices: WebGLBuffer;
  edges: WebGLBuffer;
  triangles: number;
  lines: number;
}

interface Active {
  report: Report;
  uniforms: readonly Uniform[];
  images: ReadonlyMap<number, string>;
}

const COMPANION_ATTRIBUTES: Attribute[] = (
  [[0, "FMT_32_32_32_FLOAT"], [3, "FMT_32_32_32_FLOAT"], [6, "FMT_32_32_FLOAT"], [8, "FMT_32_32_32_32_FLOAT"]] as const
).map(([offset, format], location) => ({
  name: "", location, slot: 0, offset, stride: STRIDE, format, signed: false, integer: false, packed: false,
}));

export class Preview {
  readonly values = new Map<number, Vec4>();
  wireframe = false;
  overlay: Overlay = "off";
  spinning = true;
  playing = true;

  #gl: WebGL2RenderingContext;
  #canvas: HTMLCanvasElement;
  #program: WebGLProgram | null = null;
  #active: Active | null = null;
  #mesh: MeshId = "sphere";
  #view: View = { ...VIEWS.sphere };
  #meshes = new Map<MeshId, GpuMesh>();
  #textures = new Map<string, { target: number; texture: WebGLTexture }>();
  #constants = new Float32Array(256 * 4);
  #constantBuffer!: WebGLBuffer;
  #flowBuffer!: WebGLBuffer;
  #vao!: WebGLVertexArrayObject;
  #time = 0;
  #last = 0;

  constructor(canvas: HTMLCanvasElement) {
    // The buffer is kept so that the picture can be read back or saved at any time.
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    if (!gl) throw new Error("This browser has no WebGL2, which the preview needs.");
    [this.#gl, this.#canvas] = [gl, canvas];
    this.#setup();
    canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
    canvas.addEventListener("webglcontextrestored", () => {
      this.#meshes.clear();
      this.#textures.clear();
      this.#program = null;
      this.#setup();
      if (this.#active) this.show(this.#active.report, this.#active.uniforms, this.#active.images);
    });
    this.#controls();
    requestAnimationFrame((now) => this.#frame(now));
  }

  get mesh(): MeshId {
    return this.#mesh;
  }

  set mesh(id: MeshId) {
    this.#mesh = id;
    this.#view = { ...VIEWS[id] };
  }

  /** Compiles and shows a shader. Returns the compiler log when that fails; the old one stays. */
  show(report: Report, uniforms: readonly Uniform[], images: ReadonlyMap<number, string>): string | null {
    const gl = this.#gl;
    const { code, interpolators } = report.preview;
    const [vertex, pixel] =
      report.stage === "vertex" ? [code, companionPixel(interpolators)] : [companionVertex(interpolators), code];
    const program = gl.createProgram();
    const shaders = ([[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, pixel]] as const).map(([type, source]) => {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      return shader;
    });
    gl.linkProgram(program);
    const ok = gl.getProgramParameter(program, gl.LINK_STATUS) as boolean;
    const log = [...shaders.map((s) => gl.getShaderInfoLog(s)), gl.getProgramInfoLog(program)];
    for (const shader of shaders) gl.deleteShader(shader);
    if (!ok) {
      gl.deleteProgram(program);
      return log.filter(Boolean).join("\n").trim() || "the shader did not link";
    }
    gl.deleteProgram(this.#program);
    this.#program = program;
    this.#active = { report, uniforms, images };
    gl.useProgram(program);
    const stage = report.stage === "vertex" ? "XeVertex" : "XePixel";
    (["Constants", "Flow"] as const).forEach((name, binding) => {
      const index = gl.getUniformBlockIndex(program, stage + name);
      if (index !== gl.INVALID_INDEX) gl.uniformBlockBinding(program, index, binding);
    });
    report.preview.textures.forEach((t, unit) => gl.uniform1i(gl.getUniformLocation(program, t.name), unit));
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.#flowBuffer);
    gl.bufferData(gl.UNIFORM_BUFFER, fillFlow(report), gl.DYNAMIC_DRAW);
    return null;
  }

  #setup(): void {
    const gl = this.#gl;
    this.#constantBuffer = gl.createBuffer();
    this.#flowBuffer = gl.createBuffer();
    this.#vao = gl.createVertexArray();
    gl.bindVertexArray(this.#vao);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0.035, 0.043, 0.06, 1);
  }

  #controls(): void {
    const canvas = this.#canvas;
    canvas.addEventListener("pointerdown", (e) => canvas.setPointerCapture(e.pointerId));
    canvas.addEventListener("pointermove", (e) => {
      if (!canvas.hasPointerCapture(e.pointerId)) return;
      this.#view.yaw -= e.movementX * 0.008;
      this.#view.pitch = Math.min(Math.max(this.#view.pitch + e.movementY * 0.008, -1.5), 1.5);
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.#view.distance = Math.min(Math.max(this.#view.distance * Math.exp(e.deltaY * 0.001), 1.2), 12);
      },
      { passive: false },
    );
  }

  #gpuMesh(): GpuMesh {
    const known = this.#meshes.get(this.#mesh);
    if (known) return known;
    const gl = this.#gl;
    const mesh = buildMesh(this.#mesh);
    const upload = (target: number, data: BufferSource): WebGLBuffer => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(target, buffer);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return buffer;
    };
    const made = {
      vertices: upload(gl.ARRAY_BUFFER, mesh.vertices),
      indices: upload(gl.ELEMENT_ARRAY_BUFFER, mesh.indices),
      edges: upload(gl.ELEMENT_ARRAY_BUFFER, mesh.edges),
      triangles: mesh.indices.length,
      lines: mesh.edges.length,
    };
    this.#meshes.set(this.#mesh, made);
    return made;
  }

  #texture(id: string): { target: number; texture: WebGLTexture } {
    const known = this.#textures.get(id);
    if (known) return known;
    const gl = this.#gl;
    const image: Image = buildImage(id);
    const { size } = image;
    const target =
      image.kind === "cube" ? gl.TEXTURE_CUBE_MAP : image.kind === "volume" ? gl.TEXTURE_3D : gl.TEXTURE_2D;
    const texture = gl.createTexture();
    gl.bindTexture(target, texture);
    let [min, mag]: [number, number] = [gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR];
    switch (image.kind) {
      case "rgba8":
        gl.texImage2D(target, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, image.data);
        break;
      case "volume":
        gl.texImage3D(target, 0, gl.RGBA8, size, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, image.data);
        break;
      case "cube":
        image.faces.forEach((face, i) => {
          gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, gl.RGBA8, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, face);
        });
        break;
      case "hdr":
        gl.texImage2D(target, 0, gl.RGBA16F, size, size, 0, gl.RGBA, gl.FLOAT, image.data);
        min = gl.LINEAR;
        break;
      case "7e3":
        // Filtering the bits of a float would be meaningless.
        gl.texImage2D(target, 0, gl.RGB10_A2, size, size, 0, gl.RGBA, gl.UNSIGNED_INT_2_10_10_10_REV, image.data);
        min = mag = gl.NEAREST;
        break;
    }
    if (min === gl.LINEAR_MIPMAP_LINEAR) gl.generateMipmap(target);
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, min);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, mag);
    const made = { target, texture };
    this.#textures.set(id, made);
    return made;
  }

  #bindTextures(output: Output, images: ReadonlyMap<number, string>): void {
    const gl = this.#gl;
    const targets = { "1D": gl.TEXTURE_2D, "2D": gl.TEXTURE_2D, "3D": gl.TEXTURE_3D, Cube: gl.TEXTURE_CUBE_MAP };
    output.textures.forEach(({ slot, dim }, unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      let bound = this.#texture(images.get(slot) ?? defaultImage(slot, dim));
      // An edited shader may fetch a slot with another dimension than the preset did.
      if (bound.target !== targets[dim]) bound = this.#texture(defaultImage(slot, dim));
      gl.bindTexture(bound.target, bound.texture);
    });
  }

  #bindAttributes(attributes: readonly Attribute[], mesh: GpuMesh): void {
    const gl = this.#gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.vertices);
    const limit = gl.getParameter(gl.MAX_VERTEX_ATTRIBS) as number;
    for (let i = 0; i < limit; i++) gl.disableVertexAttribArray(i);
    for (const a of attributes) {
      const [size, type, bytes] = glFormat(gl, a);
      const outside = a.slot !== 0 || a.offset < 0 || a.offset * 4 + bytes > STRIDE * 4;
      if (a.location >= limit) continue;
      if (outside) {
        // Only vf0 has data; everything else reads 0, 0, 0, 1.
        if (a.packed) gl.vertexAttribI4ui(a.location, 0, 0, 0, 1);
        else gl.vertexAttrib4f(a.location, 0, 0, 0, 1);
        continue;
      }
      gl.enableVertexAttribArray(a.location);
      if (a.packed) gl.vertexAttribIPointer(a.location, size, type, STRIDE * 4, a.offset * 4);
      else gl.vertexAttribPointer(a.location, size, type, !a.integer, STRIDE * 4, a.offset * 4);
    }
  }

  #frame(now: number): void {
    requestAnimationFrame((next) => this.#frame(next));
    const elapsed = Math.min((now - this.#last) / 1000, 0.1);
    this.#last = now;
    if (this.playing) this.#time += elapsed;
    if (this.spinning && this.#mesh !== "quad") this.#view.yaw += elapsed * 0.35;
    const gl = this.#gl;
    if (!this.#program || !this.#active || gl.isContextLost()) return;

    const ratio = Math.min(devicePixelRatio, 2);
    const [width, height] = [this.#canvas.clientWidth, this.#canvas.clientHeight].map((v) => Math.round(v * ratio));
    if (!width || !height) return;
    if (this.#canvas.width !== width || this.#canvas.height !== height) {
      [this.#canvas.width, this.#canvas.height] = [width, height];
    }

    const { report, uniforms, images } = this.#active;
    const { yaw, pitch, distance } = this.#view;
    const away: Vec3 = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
    // In a narrow viewport the camera steps back, so the mesh still fits.
    const eye = scale(normalize(away), distance * Math.max(1, height / width));
    const up: Vec3 = Math.abs(pitch) > 1.49 ? [-Math.sin(yaw), 0, -Math.cos(yaw)] : [0, 1, 0];
    const clip = multiply(perspective(FOV, width / height, 0.1, 40), lookAt(eye, [0, 0, 0], up));

    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.#program);
    fillConstants(this.#constants, report, this.values, uniforms, { time: this.#time, eye, clip, world: IDENTITY });
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.#constantBuffer);
    gl.bufferData(gl.UNIFORM_BUFFER, this.#constants, gl.DYNAMIC_DRAW);
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, this.#constantBuffer);
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 1, this.#flowBuffer);
    const at = (name: string): WebGLUniformLocation | null => gl.getUniformLocation(this.#program!, name);
    gl.uniform4fv(at("clip_rows"), clip.flat());
    gl.uniform4fv(at("world_rows"), IDENTITY.slice(0, 3).flat());
    const mode = { off: 0, cost: 1, pressure: 2 }[this.overlay];
    gl.uniform4f(at("xe_view"), mode, COST_SCALE, PRESSURE_SCALE, 0);

    const mesh = this.#gpuMesh();
    this.#bindAttributes(report.stage === "vertex" ? report.preview.attributes : COMPANION_ATTRIBUTES, mesh);
    this.#bindTextures(report.preview, images);
    // For wires the triangles only fill the depth buffer, slightly further away, to hide the back.
    if (this.wireframe) {
      gl.colorMask(false, false, false, false);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(2, 2);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.indices);
    gl.drawElements(gl.TRIANGLES, mesh.triangles, gl.UNSIGNED_INT, 0);
    if (this.wireframe) {
      gl.colorMask(true, true, true, true);
      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.edges);
      gl.drawElements(gl.LINES, mesh.lines, gl.UNSIGNED_INT, 0);
    }
  }
}
