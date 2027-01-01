import { LIVE, READ, WRITE, type Report } from "./types";

const ROW = 18;
const CELL = 6;

/** Colour of live cells from calm to hot, by how many registers are live at that instruction. */
export function heatColor(t: number): string {
  const hue = 205 - 190 * Math.min(Math.max(t, 0), 1);
  return `hsl(${hue.toFixed(0)} 62% 42%)`;
}

/** The register columns next to the listing: one column per register, one cell per instruction. */
export class Lifetimes {
  #canvas: HTMLCanvasElement;
  #report: Report | null = null;
  #tops: number[] = [];

  constructor(canvas: HTMLCanvasElement, status: HTMLElement) {
    this.#canvas = canvas;
    canvas.addEventListener("mousemove", (e) => (status.textContent = this.#describe(e.offsetX, e.offsetY)));
    canvas.addEventListener("mouseleave", () => (status.textContent = "registers"));
  }

  /** `heights` has the number of text rows of each listing line. */
  draw(report: Report, heights: readonly number[]): void {
    this.#report = report;
    this.#tops = [0];
    for (const h of heights) this.#tops.push(this.#tops.at(-1)! + h * ROW);
    const { lifetimes, pressure, gpr_peak } = report.analysis;
    const [width, height] = [Math.max(lifetimes.length, 1) * CELL + 8, this.#tops.at(-1)!];
    // Browsers limit canvas sizes, and a very long shader only loses sharpness here.
    const ratio = Math.min(devicePixelRatio, 16000 / Math.max(height, 1));
    const canvas = this.#canvas;
    [canvas.width, canvas.height] = [Math.round(width * ratio), Math.round(height * ratio)];
    [canvas.style.width, canvas.style.height] = [`${width}px`, `${height}px`];
    const ctx = canvas.getContext("2d")!;
    ctx.scale(ratio, ratio);
    report.lines.forEach((line, i) => {
      const [top, bottom] = [this.#tops[i]!, this.#tops[i + 1]!];
      const color = heatColor((pressure[line.ir] ?? 0) / Math.max(gpr_peak, 8));
      lifetimes.forEach(({ cells }, column) => {
        const cell = cells[line.ir] ?? 0;
        const x = 4 + column * CELL;
        if (cell & LIVE) {
          ctx.fillStyle = color;
          ctx.fillRect(x, top, CELL - 1, bottom - top);
        }
        if (cell & READ) {
          ctx.fillStyle = "#cfe4f7";
          ctx.fillRect(x, top + 3, CELL - 1, 3);
        }
        if (cell & WRITE) {
          ctx.fillStyle = "#f2c15c";
          ctx.fillRect(x, bottom - 6, CELL - 1, 3);
        }
      });
    });
  }

  #describe(x: number, y: number): string {
    const column = this.#report?.analysis.lifetimes[Math.floor((x - 4) / CELL)];
    const line = this.#report?.lines[this.#tops.findIndex((top) => top > y) - 1];
    if (!column || !line) return "registers";
    const cell = column.cells[line.ir] ?? 0;
    const states = [cell & READ && "read", cell & WRITE && "written", cell & LIVE && "live"].filter(Boolean);
    return `r${column.reg} at ${line.addr}: ${states.join(", ") || "free"}`;
  }
}
