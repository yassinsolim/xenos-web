import { expect, test as base, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";

const PRESETS = ["surface", "skinning", "bloom", "water", "hazards", "memexport"];
const SHOTS = process.env["XENOS_SHOTS"];

/** Every test fails on console errors, page errors and failed requests. */
const test = base.extend<{ problems: string[] }>({
  problems: [
    async ({ page }, use) => {
      const problems: string[] = [];
      page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
      page.on("pageerror", (e) => problems.push(e.message));
      page.on("requestfailed", (r) => problems.push(`${r.url()} ${r.failure()?.errorText}`));
      await use(problems);
      expect(problems).toEqual([]);
    },
    { auto: true },
  ],
});

async function open(page: Page, id: string): Promise<void> {
  await page.goto(`/#${id}`);
  await expect(page.locator(`#presets [data-id="${id}"]`)).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("#preview-error")).toBeHidden();
}

async function shot(page: Page, name: string): Promise<void> {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png` });
}

/** Pixels of the preview that differ from the clear colour, and how many colours there are. */
async function pixels(page: Page): Promise<{ covered: number; colors: number; mean: number[] }> {
  await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
  return page.locator("#view").evaluate((canvas: HTMLCanvasElement) => {
    const gl = canvas.getContext("webgl2")!;
    const data = new Uint8Array(canvas.width * canvas.height * 4);
    gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, data);
    const clear = [9, 11, 15];
    const colors = new Set<number>();
    const mean = [0, 0, 0];
    let covered = 0;
    for (let i = 0; i < data.length; i += 4) {
      const rgb = [data[i]!, data[i + 1]!, data[i + 2]!];
      if (rgb.every((v, k) => Math.abs(v - clear[k]!) < 3)) continue;
      covered++;
      rgb.forEach((v, k) => (mean[k]! += v));
      colors.add((rgb[0]! << 16) | (rgb[1]! << 8) | rgb[2]!);
    }
    return { covered: covered / (data.length / 4), colors: colors.size, mean: mean.map((v) => v / covered) };
  });
}

/** Stops everything that moves, so that two pictures can be compared. */
async function freeze(page: Page): Promise<void> {
  await page.locator("#spin").uncheck();
  await page.locator("#play").uncheck();
}

const editor = (page: Page) => page.locator("#editor");

for (const id of PRESETS) {
  test(`${id}: listing, translations, hazards and picture`, async ({ page }) => {
    await open(page, id);
    expect(await page.locator("#rows .row.alu").count()).toBeGreaterThan(5);
    for (const [target, mark] of [
      ["wgsl", /@(fragment|vertex)/],
      ["glsl", /#version 300 es/],
      ["glsl450", /#version 450/],
      ["hlsl", /SV_(Target|Position)/i],
    ] as const) {
      await page.locator(`#target-tabs [data-tab=${target}]`).click();
      await expect(page.locator("#code")).toContainText(mark);
    }
    for (const backend of ["turnip", "nvk", "metal"]) {
      const tab = page.locator(`#backend-tabs [data-tab=${backend}]`);
      await tab.click();
      await expect(page.locator("#findings article")).toHaveCount(Number(await tab.locator("b").textContent()));
    }
    const picture = await pixels(page);
    expect(picture.covered).toBeGreaterThan(0.08);
    expect(picture.colors).toBeGreaterThan(150);
    await page.locator("#target-tabs [data-tab=wgsl]").click();
    await page.locator("#backend-tabs [data-tab=turnip]").click();
    await shot(page, id);
  });
}

test("presets switch without a reload", async ({ page }) => {
  await open(page, "surface");
  const seen = new Set<string>();
  for (const id of PRESETS) {
    await page.locator(`#presets [data-id="${id}"]`).click();
    await expect(page).toHaveURL(new RegExp(`#${id}$`));
    await expect(page.locator("#preview-error")).toBeHidden();
    seen.add(JSON.stringify((await pixels(page)).mean.map(Math.round)));
  }
  expect(seen.size).toBe(PRESETS.length);
});

test("pointing at a line marks its partner in the other pane", async ({ page }) => {
  await open(page, "surface");
  const row = page.locator("#rows .row.alu").nth(3);
  await row.hover();
  const ir = await row.getAttribute("data-ir");
  const lines = page.locator(`#code [data-ir="${ir}"]`);
  await expect(lines.first()).toHaveClass(/hot/);
  await expect(lines.first()).toBeInViewport();
  expect(await page.locator("#code .hot").count()).toBe(await lines.count());
  await shot(page, "hover-link");
  await lines.first().hover();
  await expect(row).toHaveClass(/hot/);
});

test("the lifetime map names the register under the pointer", async ({ page }) => {
  await open(page, "surface");
  await page.locator("#lifetimes").hover({ position: { x: 6, y: 30 } });
  await expect(page.locator("#register")).toHaveText(/^r\d+ at \d+: /);
});

test("edits run at once and mistakes keep the last picture", async ({ page }) => {
  await open(page, "surface");
  await editor(page).fill("xps_3_0\ndef c20, 1.0, 0.0, 0.0, 1.0\n    alloc colors\n    exece\n    mov oC0, c20\n");
  await expect(page.locator("#rows .row.alu")).toHaveCount(1);
  const red = (await pixels(page)).mean;
  expect(red[0]).toBeGreaterThan(230);
  expect(red[1]).toBeLessThan(20);
  await editor(page).fill("xps_3_0\n    alloc colors\n    exece\n    frobnicate oC0, c20\n");
  await expect(page.locator("#errors li")).toContainText("Line 4");
  await expect(page.locator("#paint .bad")).toHaveCount(1);
  expect((await pixels(page)).mean[0]).toBeGreaterThan(230);
});

test("the hex tab edits the same shader and keeps its literals", async ({ page }) => {
  await open(page, "surface");
  await freeze(page);
  const before = await pixels(page);
  await page.locator("#editor-tabs [data-tab=hex]").click();
  const hex = await editor(page).inputValue();
  expect(hex).toMatch(/^[0-9A-F\s]+$/i);
  await editor(page).fill(`${hex}\n`);
  await page.waitForTimeout(400);
  await expect(page.locator("#errors li")).toHaveCount(0);
  expect((await pixels(page)).mean).toEqual(before.mean);
  await editor(page).fill("12345");
  await expect(page.locator("#errors li")).not.toHaveCount(0);
});

test("a saved binary opens again", async ({ page }) => {
  await open(page, "water");
  const count = await page.locator("#rows .row").count();
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#save").click()]);
  expect(download.suggestedFilename()).toBe("water.bin");
  const bytes = readFileSync(await download.path());
  expect(bytes.length % 12).toBe(0);
  await page.locator("#file").setInputFiles({ name: "water.ucode", mimeType: "application/octet-stream", buffer: bytes });
  await expect(page).not.toHaveURL(/#water/);
  await expect(page.locator("#rows .row")).toHaveCount(count);
  await page.locator("#file").setInputFiles({ name: "junk.bin", mimeType: "application/octet-stream", buffer: Buffer.from([1, 2, 3, 4, 5]) });
  await expect(page.locator("#errors li")).toContainText("junk.bin");
});

test("files can be dropped", async ({ page }) => {
  await open(page, "surface");
  await page.evaluate(() => {
    const data = new DataTransfer();
    data.items.add(new File(["xps_3_0\n    alloc colors\n    exece\n    mov oC0, c0\n"], "flat.xps"));
    dispatchEvent(new DragEvent("drop", { dataTransfer: data, cancelable: true }));
  });
  await expect(page.locator("#rows .row.alu")).toHaveCount(1);
  await expect(editor(page)).toHaveValue(/mov oC0, c0/);
});

test("sliders, overlays, meshes and wireframe change the picture", async ({ page }) => {
  await open(page, "surface");
  await freeze(page);
  const shaded = await pixels(page);
  await page.locator("#uniforms input").first().fill("0");
  await page.locator("#uniforms input").nth(1).fill("0");
  expect((await pixels(page)).mean).not.toEqual(shaded.mean);

  const overlay = page.locator("#overlay");
  await overlay.selectOption("cost");
  const cost = await pixels(page);
  await shot(page, "overlay-cost");
  await overlay.selectOption("pressure");
  const pressure = await pixels(page);
  await shot(page, "overlay-pressure");
  expect(cost.mean).not.toEqual(pressure.mean);
  // Without branches every pixel costs the same, so each overlay is flat apart from edges.
  expect(cost.covered).toBeCloseTo(shaded.covered, 1);

  await overlay.selectOption("off");
  await page.locator("#mesh").selectOption("torusknot");
  const knot = await pixels(page);
  await page.locator("#wireframe").check();
  const wire = await pixels(page);
  expect(wire.covered).toBeLessThan(knot.covered);
  expect(wire.covered).toBeGreaterThan(0.01);
  await shot(page, "wireframe");
});

test("dragging turns the mesh and time moves the water", async ({ page }) => {
  await open(page, "water");
  await page.locator("#spin").uncheck();
  const first = (await pixels(page)).mean;
  await page.waitForTimeout(500);
  expect((await pixels(page)).mean).not.toEqual(first);
  await page.locator("#play").uncheck();
  const still = (await pixels(page)).mean;
  expect((await pixels(page)).mean).toEqual(still);
  const box = (await page.locator("#view").boundingBox())!;
  await page.mouse.move(box.x + 100, box.y + 100);
  await page.mouse.down();
  await page.mouse.move(box.x + 200, box.y + 130, { steps: 4 });
  await page.mouse.up();
  expect((await pixels(page)).mean).not.toEqual(still);
});

test("a finding leads to its instruction", async ({ page }) => {
  await open(page, "hazards");
  await page.locator("#backend-tabs [data-tab=metal]").click();
  const card = page.locator("#findings article").first();
  await expect(card.locator(".fix")).toContainText("Fix:");
  await card.locator(".at button").last().click();
  await expect(page.locator("#rows .hot").first()).toBeInViewport();
});

test("the frame budget follows the resolution", async ({ page }) => {
  await open(page, "surface");
  const x1 = page.locator("#stats div", { hasText: "Tegra X1" }).locator("dd");
  const before = parseFloat((await x1.textContent())!);
  await page.locator("#backend-tabs [data-tab=nvk]").click();
  await page.locator("#workload").selectOption("1920x1080");
  await expect.poll(async () => parseFloat((await x1.textContent())!)).toBeGreaterThan(before * 2);
});

test("narrow screens have no sideways scroll", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page, "surface");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await shot(page, "phone");
});
