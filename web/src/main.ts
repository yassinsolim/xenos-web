import { Core, fromHex, type Result } from "./core";
import { paint, type Language } from "./highlight";
import { Lifetimes } from "./lifetimes";
import { MESH_NAMES, type MeshId } from "./meshes";
import { COST_SCALE, Preview, PRESSURE_SCALE, type Overlay } from "./preview";
import { keepDefs, sourceOf, uniformsFor } from "./session";
import type { BackendId, Message, Preset, Report, TargetId, Uniform } from "./types";
import wasmUrl from "./wasm/xenos.wasm?url";

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className = "",
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

/** Turns a row of `data-tab` buttons into tabs and reports the chosen one. */
function tabs<T extends string>(id: string, choose: (tab: T) => void): (tab: T) => void {
  const buttons = [...$(id).querySelectorAll<HTMLButtonElement>("[data-tab]")];
  const select = (tab: T): void => {
    for (const b of buttons) b.setAttribute("aria-selected", String(b.dataset["tab"] === tab));
    choose(tab);
  };
  for (const b of buttons) b.addEventListener("click", () => select(b.dataset["tab"] as T));
  return select;
}

class App {
  #core: Core;
  #preview: Preview;
  #presets: Preset[];
  #lifetimes = new Lifetimes($<HTMLCanvasElement>("lifetimes"), $("register"));

  #preset: Preset | null = null;
  #fileName = "shader";
  #source = "";
  #report: Report | null = null;
  #uniforms: Uniform[] = [];
  #tab: "asm" | "hex" = "asm";
  #target: TargetId = "glsl";
  #backend: BackendId = "turnip";
  #pinned: number[] = [];
  #timer = 0;

  #rows: HTMLElement[] = [];
  #codeLines: HTMLElement[] = [];
  #showEditorTab: (tab: "asm" | "hex") => void;

  constructor(core: Core) {
    this.#core = core;
    this.#preview = new Preview($<HTMLCanvasElement>("view"));
    this.#presets = core.presets();
    this.#showEditorTab = tabs<"asm" | "hex">("editor-tabs", (tab) => {
      this.#tab = tab;
      this.#fillEditor();
    });
    tabs<TargetId>("target-tabs", (target) => {
      this.#target = target;
      this.#renderCode();
    });
    tabs<BackendId>("backend-tabs", (backend) => {
      this.#backend = backend;
      this.#renderFindings();
    });
    this.#buildPresets();
    this.#bindEditor();
    this.#bindFiles();
    this.#bindPreview();
    this.#bindHover();
    const fromHash = (): Preset | undefined => this.#presets.find((p) => `#${p.id}` === location.hash);
    addEventListener("hashchange", () => {
      const preset = fromHash();
      if (preset && preset !== this.#preset) this.#openPreset(preset);
    });
    this.#openPreset(fromHash() ?? this.#presets[0]!);
  }

  // -- opening ---------------------------------------------------------------------------------

  #settings() {
    const [width, height] = $<HTMLSelectElement>("workload").value.split("x").map(Number);
    return {
      options: { legacyMul: $<HTMLInputElement>("legacy").checked },
      workload: { width: width!, height: height!, fps: 60 },
    };
  }

  #openPreset(preset: Preset): void {
    this.#preset = preset;
    this.#fileName = preset.id;
    this.#setMesh(preset.mesh as MeshId);
    this.#preview.values.clear();
    for (const u of preset.uniforms) this.#preview.values.set(u.reg, [...u.value]);
    history.replaceState(null, "", `#${preset.id}`);
    this.#source = preset.source;
    this.#apply(this.#core.text(preset.source, this.#settings()));
    this.#showEditorTab("asm");
  }

  async #openFile(file: File): Promise<void> {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const result = this.#core.file(bytes, this.#settings());
    if ("errors" in result) {
      const where = result.errors[0]!.line ? `, line ${result.errors[0]!.line}` : "";
      this.#showErrors([{ line: 0, message: `${file.name}${where}: ${result.errors[0]!.message}` }]);
      return;
    }
    this.#preset = null;
    this.#fileName = file.name.replace(/\.[^.]*$/, "") || "shader";
    this.#preview.values.clear();
    history.replaceState(null, "", location.pathname + location.search);
    this.#source = sourceOf(bytes, result.report);
    this.#apply(result);
    this.#showEditorTab("asm");
  }

  /** Shows a result. After an error the last good shader stays on screen. */
  #apply(result: Result): void {
    if ("errors" in result) {
      this.#showErrors(result.errors);
      return;
    }
    this.#showErrors([]);
    const { report } = result;
    this.#report = report;
    this.#pinned = [];
    this.#uniforms = uniformsFor(report, this.#preset);
    for (const u of this.#uniforms) {
      if (!this.#preview.values.has(u.reg)) this.#preview.values.set(u.reg, [...u.value]);
    }
    for (const b of $("presets").querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.dataset["id"] === this.#preset?.id));
    }
    $("stage").textContent = report.stage === "vertex" ? "Vertex shader" : "Pixel shader";
    const words = report.hex.trim().split(/\s+/).length / 3;
    $("size").textContent = `${words} words, ${words * 12} bytes`;
    this.#renderStats();
    this.#renderRows();
    this.#renderCode();
    this.#renderUniforms();
    this.#renderFindings();
    const log = this.#preview.show(report, this.#uniforms, new Map(this.#preset?.textures));
    $("preview-error").hidden = log === null;
    $("preview-error").textContent = log;
  }

  // -- left pane -------------------------------------------------------------------------------

  #buildPresets(): void {
    for (const preset of this.#presets) {
      const button = el("button", "", preset.name, el("small", "", preset.summary));
      button.dataset["id"] = preset.id;
      button.addEventListener("click", () => this.#openPreset(preset));
      $("presets").append(button);
    }
  }

  #fillEditor(): void {
    const editor = $<HTMLTextAreaElement>("editor");
    editor.value = this.#tab === "asm" ? this.#source : (this.#report?.hex ?? "");
    editor.scrollTo(0, 0);
    this.#paintEditor();
  }

  #paintEditor(bad: ReadonlySet<number> = new Set()): void {
    const lines = $<HTMLTextAreaElement>("editor").value.split("\n").map((text, i) => {
      const line = el("div", bad.has(i + 1) ? "bad" : "");
      if (this.#tab === "asm") paint(line, text, "xenos");
      else line.append(text);
      return line;
    });
    $("paint").replaceChildren(...lines);
    this.#syncScroll();
  }

  #syncScroll(): void {
    const editor = $("editor");
    $("paint").scrollTo(editor.scrollLeft, editor.scrollTop);
  }

  #bindEditor(): void {
    const editor = $<HTMLTextAreaElement>("editor");
    editor.addEventListener("scroll", () => this.#syncScroll());
    editor.addEventListener("input", () => {
      this.#paintEditor();
      clearTimeout(this.#timer);
      this.#timer = window.setTimeout(() => this.#edited(), 200);
    });
    $("legacy").addEventListener("change", () => this.#refresh());
    $("workload").addEventListener("change", () => this.#refresh());
  }

  #refresh(): void {
    this.#apply(this.#core.text(this.#source, this.#settings()));
  }

  #edited(): void {
    const text = $<HTMLTextAreaElement>("editor").value;
    if (this.#tab === "asm") {
      this.#source = text;
      this.#refresh();
      return;
    }
    const result = this.#core.text(text, this.#settings(), this.#report?.stage);
    if ("errors" in result) {
      this.#apply(result);
      return;
    }
    // Microcode has no literals, so those of the assembly stay.
    this.#source = keepDefs(result.report.source, this.#source);
    this.#refresh();
  }

  #showErrors(errors: Message[]): void {
    this.#paintEditor(new Set(errors.map((e) => e.line)));
    $("errors").replaceChildren(
      ...errors.map((e) => {
        const item = el("li", "", e.line ? `Line ${e.line}: ${e.message}` : e.message);
        item.addEventListener("click", () => {
          if (e.line) $("editor").scrollTo({ top: (e.line - 4) * 18 });
        });
        return item;
      }),
    );
  }

  #bindFiles(): void {
    const input = $<HTMLInputElement>("file");
    $("open").addEventListener("click", () => input.click());
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      if (file) void this.#openFile(file);
      input.value = "";
    });
    let depth = 0;
    const show = (change: number): void => {
      depth = Math.max(0, depth + change);
      $("drop").hidden = depth === 0;
    };
    addEventListener("dragenter", () => show(1));
    addEventListener("dragleave", () => show(-1));
    addEventListener("dragover", (e) => e.preventDefault());
    addEventListener("drop", (e) => {
      e.preventDefault();
      show(-depth);
      const file = e.dataTransfer?.files[0];
      if (file) void this.#openFile(file);
    });
    $("save").addEventListener("click", () => {
      if (!this.#report) return;
      const link = el("a");
      link.href = URL.createObjectURL(new Blob([fromHex(this.#report.hex)]));
      link.download = `${this.#fileName}.bin`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    });
  }

  // -- center pane -----------------------------------------------------------------------------

  #renderStats(): void {
    const { analysis: a, x1_ms, stage } = this.#report!;
    const tile = (name: string, value: string, title: string, percent?: number): HTMLElement => {
      const box = el("div", "", el("dt", "", name), el("dd", "", value));
      box.title = title;
      if (percent !== undefined) {
        const meter = el("meter");
        [meter.max, meter.value] = [100, percent];
        meter.setAttribute("aria-label", name);
        box.append(meter);
      }
      return box;
    };
    const c = a.counts;
    const tiles = [
      tile("Dual issue", `${a.dual_issue_percent.toFixed(0)}%`, `Vector and scalar slots in use; ${c.dual} of ${c.alu} ALU instructions are pairs`, a.dual_issue_percent),
      tile("Lanes", `${a.lane_percent.toFixed(0)}%`, "Share of the five component lanes that produce a used result", a.lane_percent),
      tile("ALU:TEX", a.alu_tex_ratio === null ? "no TEX" : a.alu_tex_ratio.toFixed(1), "ALU instructions per texture fetch"),
      tile("Registers", `${a.gpr_peak} / ${a.gpr_allocated}`, "Most registers live at once / registers allocated"),
      tile("CF · ALU · fetch", `${c.cf} · ${c.alu} · ${c.vfetch + c.tfetch}`, `${c.vfetch} vertex and ${c.tfetch} texture fetches`),
      tile("Fetch chain", String(a.fetch_depth), "Longest chain of fetches that feed each other's coordinates"),
    ];
    if (a.throughput) {
      tiles.push(tile("Xbox 360 peak", `${a.throughput.per_clock.toFixed(2)}/clk`, `${a.throughput.bound_by} bound; from unit counts, without latency or cache misses`));
    }
    if (stage === "pixel") {
      tiles.push(tile("Tegra X1", `${Math.max(...x1_ms).toFixed(1)} ms`, `Best case of one full-screen pass at 307 MHz: ${x1_ms[0].toFixed(2)} ms ALU, ${x1_ms[1].toFixed(2)} ms texture`));
    }
    $("stats").replaceChildren(...tiles);
  }

  #renderRows(): void {
    const report = this.#report!;
    this.#rows = [];
    const heights: number[] = [];
    for (const line of report.lines) {
      const row = el("div", `row ${line.kind}${line.serialize ? " sync" : ""}`);
      row.dataset["ir"] = String(line.ir);
      row.title = `${line.hex}${line.serialize ? "\nserialize: waits for earlier fetches" : ""}`;
      const isAlu = line.kind === "alu";
      const pipes = el("span", "pipes");
      if (isAlu) pipes.append(el("i", line.text && line.text !== "nop" ? "v" : ""), el("i", line.scalar ? "s" : ""));
      else if (line.kind !== "cf") pipes.append(el("i", "f"));
      const text = el("span");
      const half = (content: string): void => {
        const part = el("span", "half");
        paint(part, content, "xenos");
        text.append(part);
      };
      const predicate = line.pred === null ? "" : line.pred ? "(p0) " : "(!p0) ";
      const indent = line.kind === "cf" ? "" : "  ";
      const label = line.label ? `${line.label.replace(/:?$/, ":")} ` : "";
      const residue = line.residue ? ` ${line.residue}` : "";
      const halves = [line.text, line.scalar && `${line.text ? "+ " : ""}${line.scalar}`].filter((t) => !!t) as string[];
      halves.forEach((t, i) => half(`${indent}${i === 0 ? label + predicate : ""}${t}${i === halves.length - 1 ? residue : ""}`));
      row.append(el("span", "addr", String(line.addr)), pipes, text);
      this.#rows[line.ir] = row;
      heights.push(halves.length);
    }
    $("rows").replaceChildren(...report.lines.map((l) => this.#rows[l.ir]!));
    $("listing").scrollTop = 0;
    this.#lifetimes.draw(report, heights);
  }

  #renderCode(): void {
    if (!this.#report) return;
    const output = this.#report.targets[this.#target];
    const language: Language = this.#target === "glsl450" ? "glsl" : this.#target;
    this.#codeLines = output.code.trimEnd().split("\n").map((text, i) => {
      const line = el("div");
      line.dataset["n"] = String(i + 1);
      paint(line, text, language);
      return line;
    });
    for (const { ir, start, end } of output.spans) {
      for (let n = start; n <= end; n++) this.#codeLines[n - 1]!.dataset["ir"] = String(ir);
    }
    $("code").replaceChildren(...this.#codeLines);
    const notes = $("notes");
    notes.hidden = output.warnings.length === 0;
    notes.querySelector("summary")!.textContent = `${output.warnings.length} note${output.warnings.length === 1 ? "" : "s"} on this translation`;
    notes.querySelector("ul")!.replaceChildren(...output.warnings.map((w) => el("li", "", w.message)));
    this.#highlight(this.#pinned);
  }

  /** Marks instructions in both panes, and where a single one gets its inputs and sends its result. */
  #highlight(nodes: readonly number[], scrollTo?: "rows" | "code"): void {
    for (const node of document.querySelectorAll(".hot, .row.source, .row.user")) {
      node.classList.remove("hot", "source", "user");
    }
    if (nodes.length === 0) return;
    const wanted = new Set(nodes.map(String));
    for (const ir of nodes) this.#rows[ir]?.classList.add("hot");
    const lines = this.#codeLines.filter((l) => wanted.has(l.dataset["ir"] ?? ""));
    for (const line of lines) line.classList.add("hot");
    if (nodes.length === 1) {
      for (const { from, to } of this.#report!.analysis.deps) {
        if (to === nodes[0]) this.#rows[from]?.classList.add("source");
        if (from === nodes[0]) this.#rows[to]?.classList.add("user");
      }
    }
    if (scrollTo === "rows") reveal($("listing"), this.#rows[nodes[0]!]);
    if (scrollTo === "code") reveal($("code"), lines[0]);
  }

  #bindHover(): void {
    const nodeAt = (e: Event): number | null => {
      const ir = (e.target as Element).closest<HTMLElement>("[data-ir]")?.dataset["ir"];
      return ir === undefined ? null : Number(ir);
    };
    for (const [id, other] of [["rows", "code"], ["code", "rows"]] as const) {
      $(id).addEventListener("mouseover", (e) => {
        const ir = nodeAt(e);
        this.#highlight(ir === null ? this.#pinned : [ir], ir === null ? undefined : other);
      });
      $(id).addEventListener("mouseleave", () => this.#highlight(this.#pinned));
      $(id).addEventListener("click", (e) => {
        const ir = nodeAt(e);
        this.#pinned = ir === null || this.#pinned[0] === ir ? [] : [ir];
        this.#highlight(this.#pinned, other);
      });
    }
    $("copy").addEventListener("click", async () => {
      if (!this.#report) return;
      const button = $("copy");
      const done = await navigator.clipboard.writeText(this.#report.targets[this.#target].code).then(() => true, () => false);
      button.textContent = done ? "Copied" : "Blocked";
      setTimeout(() => (button.textContent = "Copy"), 1200);
    });
  }

  // -- right pane ------------------------------------------------------------------------------

  #setMesh(id: MeshId): void {
    this.#preview.mesh = id;
    $<HTMLSelectElement>("mesh").value = id;
  }

  #bindPreview(): void {
    const mesh = $<HTMLSelectElement>("mesh");
    mesh.append(...Object.entries(MESH_NAMES).map(([id, name]) => new Option(name, id)));
    mesh.addEventListener("change", () => this.#setMesh(mesh.value as MeshId));
    const overlay = $<HTMLSelectElement>("overlay");
    overlay.addEventListener("change", () => {
      this.#preview.overlay = overlay.value as Overlay;
      $("scale").hidden = overlay.value === "off";
      $("scale-max").textContent =
        overlay.value === "cost" ? `${COST_SCALE} instructions` : `${PRESSURE_SCALE} registers`;
    });
    const toggle = (id: string, set: (on: boolean) => void): void => {
      const box = $<HTMLInputElement>(id);
      box.addEventListener("change", () => set(box.checked));
    };
    toggle("wireframe", (on) => (this.#preview.wireframe = on));
    toggle("spin", (on) => (this.#preview.spinning = on));
    toggle("play", (on) => (this.#preview.playing = on));
  }

  #renderUniforms(): void {
    const sets = this.#uniforms.map((u) => {
      const set = el("fieldset", "", el("legend", "", el("code", "", `c${u.reg}`), ` ${u.name}`));
      if (u.kind === "time" || u.kind === "camera") {
        set.querySelector("legend")!.append(el("span", "dim", u.kind === "time" ? " seconds, sin, cos" : " position"));
        return set;
      }
      const value = this.#preview.values.get(u.reg)!;
      const swatch = el("i", "swatch");
      const tint = (): void => {
        const peak = Math.max(1, value[0], value[1], value[2]);
        swatch.style.background = `rgb(${value.slice(0, 3).map((v) => Math.round((v / peak) * 255)).join(" ")})`;
      };
      if (u.kind === "color") {
        tint();
        set.querySelector("legend")!.append(swatch);
      }
      u.labels.forEach((label, i) => {
        const k = i as 0 | 1 | 2 | 3;
        const input = el("input");
        [input.type, input.min, input.max, input.step] = ["range", String(u.min), String(u.max), String((u.max - u.min) / 400)];
        input.value = String(value[k]);
        input.setAttribute("aria-label", `c${u.reg} ${label}`);
        const shown = el("output", "", value[k].toFixed(2));
        input.addEventListener("input", () => {
          value[k] = Number(input.value);
          shown.textContent = value[k].toFixed(2);
          tint();
        });
        set.append(el("span", "dim", label), input, shown);
      });
      return set;
    });
    $("uniforms").replaceChildren(...sets);
  }

  #renderFindings(): void {
    if (!this.#report) return;
    const { lint, lines } = this.#report;
    for (const b of $("backend-tabs").querySelectorAll<HTMLElement>("[data-tab]")) {
      b.querySelector("b")!.textContent = String(lint[b.dataset["tab"] as BackendId].length);
    }
    $("workload").hidden = this.#backend !== "nvk";
    const address = new Map(lines.map((l) => [l.ir, l]));
    const cards = lint[this.#backend].map((f) => {
      const card = el(
        "article", "",
        el("h3", "", el("span", `severity ${f.severity}`, f.severity), f.title),
        el("p", "", f.detail),
        el("p", "fix", `Fix: ${f.fix}`),
      );
      card.dataset["rule"] = f.rule;
      const at = el("div", "at");
      for (const node of f.nodes) {
        const line = address.get(node);
        if (!line) continue;
        const button = el("button", "", `${line.kind === "cf" ? "cf " : ""}${line.addr}`);
        button.title = line.text || line.scalar || "";
        button.addEventListener("click", () => {
          this.#pinned = [node];
          this.#highlight(this.#pinned, "rows");
          this.#highlight(this.#pinned, "code");
        });
        at.append(button);
      }
      card.append(at);
      card.addEventListener("mouseenter", () => this.#highlight(f.nodes));
      card.addEventListener("mouseleave", () => this.#highlight(this.#pinned));
      return card;
    });
    $("findings").replaceChildren(...(cards.length ? cards : [el("p", "dim", "No hazards found for this backend.")]));
  }
}

/** Scrolls `box` only when `item` is out of sight, and never the page. */
function reveal(box: HTMLElement, item: HTMLElement | undefined): void {
  if (!item) return;
  const [outer, inner] = [box.getBoundingClientRect(), item.getBoundingClientRect()];
  if (inner.top >= outer.top && inner.bottom <= outer.bottom) return;
  box.scrollTop += inner.top - outer.top - outer.height / 3;
}

try {
  new App(await Core.fetch(wasmUrl));
} catch (error) {
  $("fatal").hidden = false;
  $("fatal").textContent = error instanceof Error ? error.message : String(error);
}
