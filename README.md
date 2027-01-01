# XenosWeb

A workbench for Xbox 360 (Xenos) GPU shader microcode that runs in the browser:
**<https://yassinsolim.github.io/xenos-web/>**

![The workbench with a surface shader open](docs/screenshot.png)

- **Disassembler and assembler.** Control flow, co-issued vector and scalar ALU operations, vertex
  and texture fetches, exports and memexport. Disassembly assembles back to the same bytes; bits
  without a meaning are kept as a `^` suffix.
- **Translation** to WGSL, GLSL ES 3.00, GLSL 4.50 and HLSL, with a source map from every
  instruction to its output lines. Point at a line on either side to see its partner.
- **Analysis.** Co-issue use, register lifetimes and pressure, data dependencies, ALU:TEX ratio.
- **Hazard linter** for recompilation to Mesa Turnip (Adreno), NVK (Switch, Tegra X1) and
  Metal/MoltenVK, with the instructions concerned and a fix for each finding.
- **Live preview.** The translated GLSL ES runs in WebGL2 on a rotatable mesh, with sliders for
  `c0` to `c7` and overlays for executed instructions and register pressure.

Files never leave the browser. Open or drop a shader container, raw microcode, a hex dump or
assembly.

## Command line

```sh
cargo install --git https://github.com/yassinsolim/xenos-web xenos-cli

xenos-cli disasm shader.bin
xenos-cli asm shader.xps -o shader.bin
xenos-cli transpile shader.bin --target wgsl     # or glsl, glsl450, hlsl
xenos-cli lint shader.bin --backend turnip --deny warning
xenos-cli stats preset:water
```

`xenos-cli help` lists everything. `-` reads standard input.

## Assembly

```
xps_3_0
def c250, 2.0, -1.0, 0.0, 1.0
    exec
        tfetch2D r1, r0.xy, tf0
        serialize                       ; wait for the fetch
        mul r1.xyz, r1, c250.x
      + rcp r1.w, r1.w                  ; second half of the same instruction
    alloc colors
    exece
        mov oC0, r1
```

`def`, `defi` and `defb` give values to constants. Microcode has no room for them, so they are
lost in a raw binary; containers keep them. The [presets](crates/xenos-core/presets) are longer
examples. All of them were written for this project; the repository contains no game code.

## Limits

- Timings are estimates from instruction counts and published unit counts. They leave out latency,
  cache misses and bandwidth, so read them as a best case and not as a measurement.
- The linter knows the microcode only. Findings that depend on render state, such as descriptor
  reuse or the gamma of a render target, say what to check.
- Loop counts and booleans live outside the microcode. Without `defi` the preview runs a loop once.
- WebGL2 cannot write to memory, so the preview leaves memexport out. WGSL, GLSL 4.50 and HLSL
  write to a storage buffer.

## Development

Needs stable Rust and Node 24.

```sh
cargo test --workspace
cd web
npm ci
npm run dev      # builds the WebAssembly module first
npm test         # Vitest against the real module
npm run build && npx playwright install chromium && npm run e2e
```

| Path | Content |
| --- | --- |
| `crates/xenos-core` | Decoder, assembler, disassembler, analysis, linter, translation |
| `crates/xenos-cli` | Command line tool |
| `crates/xenos-wasm` | WebAssembly interface: JSON in, JSON out |
| `web` | The workbench: TypeScript and WebGL2, no framework |

The tests compile the GLSL 4.50 and WGSL output with [naga](https://github.com/gfx-rs/wgpu) and
the GLSL ES output in Chromium.

## Credits

The instruction encoding follows the documentation in
[Xenia](https://github.com/xenia-project/xenia)'s `ucode.h`; the container layout follows
[XenosRecomp](https://github.com/hedge-dev/XenosRecomp). MIT licensed. Not affiliated with
Microsoft or AMD.
