//! Hazards of running a translated shader on three recompilation targets.
//!
//! Every finding is derived from the microcode alone. Where a rule needs a fact the microcode does
//! not contain, such as the resolution or what is bound to a texture slot, the message says so.

use crate::analysis::{access, analyze, Analysis, Dep};
use crate::isa::*;
use crate::program::{NodeKind, Program, Stage};
use crate::transpile;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// Adreno 6xx and 7xx with Mesa Turnip.
    Turnip,
    /// Nintendo Switch: Tegra X1 with NVK.
    Nvk,
    /// Apple GPUs through Metal or MoltenVK.
    Metal,
}

pub const BACKENDS: [Backend; 3] = [Backend::Turnip, Backend::Nvk, Backend::Metal];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Finding {
    pub rule: &'static str,
    pub severity: Severity,
    pub title: String,
    pub detail: String,
    pub fix: String,
    /// Nodes the finding is about; empty when it is about the whole shader.
    pub nodes: Vec<usize>,
}

/// What the frame budget rule assumes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Workload {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl Default for Workload {
    fn default() -> Self {
        Workload { width: 1280, height: 720, fps: 60 }
    }
}

// Tegra X1 in handheld mode: 256 scalar lanes and 16 texture units at 307.2 MHz.
const X1_CLOCK: f64 = 307.2e6;
const X1_LANES: f64 = 256.0;
const X1_TEXELS: f64 = 16.0;
/// Share of a frame one full-screen shader may take before it is reported.
const X1_SHARE: f64 = 0.25;
/// Maxwell runs reciprocals, roots, logarithms, exponentials, sine and cosine at a quarter rate.
const X1_SLOW: f64 = 4.0;

/// Milliseconds for one full-screen pass on a Tegra X1 at its handheld clock, as (ALU, texture).
/// The units are assumed to be fully used, so this is the best case.
pub fn x1_cost_ms(program: &Program, info: &Analysis, load: &Workload) -> (f64, f64) {
    let slow = program
        .instrs()
        .filter(|(_, i)| matches!(i, Instr::Alu(a) if a.scalar_op().is_some_and(is_slow)))
        .count() as f64;
    let pixels = f64::from(load.width) * f64::from(load.height);
    let ops = info.work.scalar_ops + slow * (X1_SLOW - 1.0);
    (pixels * ops / (X1_LANES * X1_CLOCK) * 1e3, pixels * info.work.tfetch / (X1_TEXELS * X1_CLOCK) * 1e3)
}

fn is_slow(op: &ScalarOp) -> bool {
    matches!(
        op.name,
        "exp" | "log" | "logc" | "rcp" | "rcpc" | "rcpf" | "rsq" | "rsqc" | "rsqf" | "sqrt" | "sin" | "cos"
    )
}

struct Lint<'a> {
    program: &'a Program,
    info: &'a Analysis,
    backend: Backend,
    load: Workload,
    out: Vec<Finding>,
}

/// What is known about a value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Known {
    Nothing,
    AtLeastZero,
    Positive,
}

impl Lint<'_> {
    fn add(
        &mut self,
        rule: &'static str,
        severity: Severity,
        nodes: Vec<usize>,
        title: impl Into<String>,
        detail: impl Into<String>,
        fix: impl Into<String>,
    ) {
        let (title, detail, fix) = (title.into(), detail.into(), fix.into());
        self.out.push(Finding { rule, severity, title, detail, fix, nodes });
    }

    fn alus(&self) -> impl Iterator<Item = (usize, &Alu)> {
        self.program.instrs().filter_map(|(i, instr)| match instr {
            Instr::Alu(a) => Some((i, a)),
            _ => None,
        })
    }

    fn textures(&self) -> impl Iterator<Item = (usize, &TextureFetch)> {
        self.program.instrs().filter_map(|(i, instr)| match instr {
            Instr::Texture(t) => Some((i, t)),
            _ => None,
        })
    }

    fn nodes_where(&self, test: impl Fn(&Instr) -> bool) -> Vec<usize> {
        self.program.instrs().filter(|(_, i)| test(i)).map(|(n, _)| n).collect()
    }

    // -- value ranges --------------------------------------------------------------------------

    fn known_src(&self, node: usize, src: &Src, comp: u8, depth: usize) -> Known {
        let raw = if !src.temp {
            match self.program.defs.floats.get(&src.reg).filter(|_| src.rel == Rel::None) {
                Some(v) => {
                    let v = v[usize::from(comp)];
                    let v = if src.abs { v.abs() } else { v };
                    let v = if src.neg { -v } else { v };
                    return match v {
                        v if v > 0.0 => Known::Positive,
                        0.0 => Known::AtLeastZero,
                        _ => Known::Nothing,
                    };
                }
                None => Known::Nothing,
            }
        } else if src.rel == Rel::None {
            self.known_reg(node, src.reg, comp, depth)
        } else {
            Known::Nothing
        };
        match (src.neg, src.abs, raw) {
            (true, ..) => Known::Nothing,
            (false, true, Known::Nothing) => Known::AtLeastZero,
            (false, _, known) => known,
        }
    }

    /// Meet over every write that can reach `node`.
    fn known_reg(&self, node: usize, reg: u8, comp: u8, depth: usize) -> Known {
        if depth == 0 || self.info.inputs.iter().any(|&(r, m)| r == reg && m >> comp & 1 == 1) {
            return Known::Nothing;
        }
        let reaching = |d: &&Dep| d.to == node && d.reg == reg && d.mask >> comp & 1 == 1;
        let mut result: Option<Known> = None;
        for d in self.info.deps.iter().filter(reaching) {
            let known = self.known_write(d.from, reg, comp, depth - 1);
            result = Some(match result {
                Some(r) if r == known => r,
                Some(Known::Nothing) => Known::Nothing,
                Some(_) if known == Known::Nothing => known,
                Some(_) => Known::AtLeastZero,
                None => known,
            });
        }
        result.unwrap_or(Known::Nothing)
    }

    fn known_write(&self, node: usize, reg: u8, comp: u8, depth: usize) -> Known {
        let NodeKind::Instr { instr: Instr::Alu(alu), .. } = &self.program.nodes[node].kind else {
            return Known::Nothing;
        };
        let max = |a: Known, b: Known| match (a, b) {
            (Known::Positive, _) | (_, Known::Positive) => Known::Positive,
            (Known::AtLeastZero, _) | (_, Known::AtLeastZero) => Known::AtLeastZero,
            _ => Known::Nothing,
        };
        // Sums and products: both must be non-negative.
        let sum = |a: Known, b: Known| match (a, b) {
            (Known::Nothing, _) | (_, Known::Nothing) => Known::Nothing,
            (Known::Positive, _) | (_, Known::Positive) => Known::Positive,
            _ => Known::AtLeastZero,
        };
        let product = |a: Known, b: Known| match (a, b) {
            (Known::Nothing, _) | (_, Known::Nothing) => Known::Nothing,
            // The product of two positive values can underflow to zero.
            _ => Known::AtLeastZero,
        };
        let scalar = alu.scalar_writes() >> comp & 1 == 1 && alu.sdst == reg;
        if scalar {
            let args = alu.scalar_args();
            let known = |i: usize| {
                let (src, c): &(Src, u8) = &args[i];
                self.known_src(node, src, *c, depth)
            };
            let same = args.len() == 2 && args[0] == args[1];
            return match alu.scalar_op().map_or("", |op| op.name) {
                "rcpc" | "rsqc" if known(0) != Known::Nothing => Known::AtLeastZero,
                "maxs" | "maxas" | "maxasf" => max(known(0), known(1)),
                "muls" | "mulsc" if same => Known::AtLeastZero,
                "muls" | "mulsc" => product(known(0), known(1)),
                "adds" | "addsc" => sum(known(0), known(1)),
                // exp can underflow to zero.
                "exp" | "sqrt" | "frcs" | "seqs" | "sgts" | "sges" | "snes" => Known::AtLeastZero,
                _ if alu.sclamp => Known::AtLeastZero,
                _ => Known::Nothing,
            };
        }
        let known = |i: usize| {
            let src = alu.src(i);
            self.known_src(node, &src, src.swz[usize::from(comp)], depth)
        };
        let squared = alu.src(0) == alu.src(1);
        match alu.vector_op().map_or("", |op| op.name) {
            "max" | "maxa" => max(known(0), known(1)),
            "add" => sum(known(0), known(1)),
            "mul" if squared => Known::AtLeastZero,
            "mul" => product(known(0), known(1)),
            "mad" => sum(if squared { Known::AtLeastZero } else { product(known(0), known(1)) }, known(2)),
            "dp2add" if squared => {
                let c = alu.src(2);
                sum(Known::AtLeastZero, self.known_src(node, &c, c.swz[0], depth))
            }
            "dp3" | "dp4" if squared => Known::AtLeastZero,
            "frc" | "seq" | "sgt" | "sge" | "sne" => Known::AtLeastZero,
            _ if alu.vclamp => Known::AtLeastZero,
            _ => Known::Nothing,
        }
    }

    // -- rules for every backend ---------------------------------------------------------------

    fn undefined_opcodes(&mut self) {
        let nodes = self.nodes_where(|i| matches!(i, Instr::Unknown { .. }));
        if !nodes.is_empty() {
            self.add(
                "undefined-opcode",
                Severity::Error,
                nodes,
                "Undefined opcode",
                "The word does not decode to a known instruction, so the translation skips it.",
                "Check that the file is microcode and not encrypted, compressed or byte-swapped.",
            );
        }
    }

    fn unguarded_reciprocal(&mut self) {
        let mut nodes = Vec::new();
        let mut names = BTreeSet::new();
        for (i, alu) in self.alus() {
            let Some(op) = alu.scalar_op() else { continue };
            if !matches!(op.name, "rcp" | "rsq" | "log") || alu.scalar_writes() == 0 {
                continue;
            }
            let (src, comp) = alu.scalar_args()[0];
            if self.known_src(i, &src, comp, 8) != Known::Positive {
                nodes.push(i);
                names.insert(op.name);
            }
        }
        if nodes.is_empty() {
            return;
        }
        let names: Vec<&str> = names.into_iter().collect();
        let effect = match self.backend {
            Backend::Turnip => {
                "On Adreno the infinity turns into NaN at the next multiply by zero, and blending \
                 then spreads it over the tile."
            }
            Backend::Nvk => {
                "On Maxwell the infinity turns into NaN at the next multiply by zero, unless the \
                 translation emits the D3D9 multiply (FMULZ)."
            }
            Backend::Metal => {
                "Metal compiles with fast math by default, which assumes that infinity and NaN never \
                 occur; what happens here is undefined, and isnan() checks are removed."
            }
        };
        self.add(
            "unguarded-reciprocal",
            Severity::Warning,
            nodes,
            format!("{} of a value that can be zero", names.join(", ")),
            format!("The Xenos multiplies 0 by infinity to 0, so the original never saw a NaN. {effect}"),
            "Use the clamped form (rcpc, rsqc, logc), or max the operand with a small positive \
             constant first. Keep the \"zero times anything\" multiply on in the translation.",
        );
    }

    fn predicated_derivatives(&mut self) {
        if self.program.stage != Stage::Pixel {
            return;
        }
        // Clauses between a forward jump and its target, or inside a loop that a predicate leaves.
        let mut uneven = vec![false; self.program.cfs.len()];
        for (i, slot) in self.program.cfs.iter().enumerate() {
            match slot.cf {
                Cf::Jump { target, cond: Cond::Pred(_) } => {
                    uneven.iter_mut().take(target.into()).skip(i + 1).for_each(|u| *u = true);
                }
                Cf::LoopEnd { target, pred_break: Some(_), .. } => {
                    uneven.iter_mut().take(i).skip(target.into()).for_each(|u| *u = true);
                }
                Cf::Exec(Exec { cond: Cond::Pred(_), .. }) => uneven[i] = true,
                _ => {}
            }
        }
        let nodes: Vec<usize> = self
            .textures()
            .filter(|(i, t)| {
                t.op == TEX_FETCH
                    && t.computed_lod
                    && !t.register_gradients
                    && (t.pred.is_some() || uneven[self.program.nodes[*i].cf])
            })
            .map(|(i, _)| i)
            .collect();
        if !nodes.is_empty() {
            self.add(
                "predicated-derivatives",
                Severity::Warning,
                nodes,
                "Mip level from derivatives inside a predicated block",
                "When only some pixels of a quad take the block, implicit derivatives are undefined \
                 in Vulkan and Metal. The result is a wrong mip level along the edge.",
                "Compute the gradients before the branch (getGradients, setGradientH/V with \
                 UseRegisterGradients=true), or move the fetch out of it.",
            );
        }
    }

    fn register_indexing(&mut self) {
        let nodes: Vec<usize> =
            self.program.instrs().filter(|(_, i)| access(i).indexed).map(|(n, _)| n).collect();
        if !nodes.is_empty() {
            self.add(
                "indexed-registers",
                Severity::Info,
                nodes,
                "Registers indexed by aL",
                "The translation has to keep all 64 registers in an array. Drivers usually place \
                 such arrays in scratch memory instead of registers.",
                "Unroll the loop when its count is a known constant.",
            );
        }
    }

    fn mixed_dimensions(&mut self) {
        let mut dims: BTreeMap<u8, (BTreeSet<u8>, Vec<usize>)> = BTreeMap::new();
        for (i, t) in self.textures().filter(|(_, t)| t.has_dest()) {
            let entry = dims.entry(t.slot).or_default();
            entry.0.insert(t.dim.max(1));
            entry.1.push(i);
        }
        for (slot, (dims, nodes)) in dims.into_iter().filter(|(_, d)| d.0.len() > 1) {
            let names: Vec<&str> = dims.iter().map(|&d| DIM_NAMES[usize::from(d)]).collect();
            self.add(
                "mixed-dimensions",
                Severity::Error,
                nodes,
                format!("tf{slot} is fetched as {}", names.join(" and ")),
                "One fetch constant holds one texture. A descriptor of the wrong view type is \
                 undefined behaviour in Vulkan and a validation error in Metal.",
                "Bind one view per dimension and a null view for the one that is not in use.",
            );
        }
    }

    fn memexport(&mut self) {
        let nodes = self.nodes_where(|i| {
            matches!(i, Instr::Alu(a) if a.export && (EXPORT_ADDRESS..EXPORT_DATA0 + 5).contains(&a.vdst))
        });
        if nodes.is_empty() {
            return;
        }
        let vertex = self.program.stage == Stage::Vertex;
        let feature = if vertex { "vertexPipelineStoresAndAtomics" } else { "fragmentStoresAndAtomics" };
        let (severity, title, detail, fix) = match self.backend {
            Backend::Turnip => (
                Severity::Warning,
                "memexport makes the pass unsafe to tile",
                format!(
                    "The export becomes a storage buffer write and needs {feature}. {}",
                    if vertex {
                        "With GMEM rendering the vertex shader can run once for binning and again \
                         for every tile, so the writes must be safe to repeat."
                    } else {
                        "Fragment writes also turn off early Z and LRZ for the draw."
                    }
                ),
                "Move the export to a compute dispatch before the render pass, then add a \
                 shader-write to vertex-attribute-read barrier.",
            ),
            Backend::Nvk => (
                Severity::Warning,
                "memexport needs a barrier and a wait for idle",
                format!(
                    "The export becomes a storage buffer write and needs {feature}. A barrier \
                     between the write and the draw that reads it drains the Maxwell pipeline."
                ),
                "Batch all exporting draws first and issue one barrier, or run them as compute.",
            ),
            Backend::Metal => (
                Severity::Warning,
                "memexport has to become a buffer write",
                format!(
                    "MoltenVK only reports {feature} on GPUs that support it, and Metal gives no \
                     order between the writes of different {}.",
                    if vertex { "vertices" } else { "pixels" }
                ),
                "Run the export as a compute kernel in its own encoder before the render encoder.",
            ),
        };
        self.add("memexport", severity, nodes, title, detail, fix);
    }

    fn dispatch_loop(&mut self) {
        let out =
            transpile::transpile(self.program, transpile::Target::Glsl450, transpile::Options::default());
        if out.warnings.iter().any(|w| w.message.starts_with("jumps or calls do not nest")) {
            let nodes = (0..self.program.nodes.len())
                .filter(|&i| {
                    let node = self.program.nodes[i];
                    node.kind == NodeKind::Cf
                        && matches!(self.program.cfs[node.cf].cf, Cf::Jump { .. } | Cf::Call { .. })
                })
                .collect();
            self.add(
                "unstructured-flow",
                Severity::Warning,
                nodes,
                "Control flow does not nest",
                "The translation emulates it with a switch inside a loop. Compilers cannot \
                 schedule or allocate registers well across such a loop.",
                "Duplicate the shared tail, or inline the called clauses, so that branches nest.",
            );
        }
    }

    // -- Turnip --------------------------------------------------------------------------------

    fn turnip_registers(&mut self) {
        // Register file sizes and the wave rule are those of Mesa's ir3 compiler.
        let regs = self.info.gpr_peak;
        let waves = |file: usize| (file / regs.max(1)).min(8) * 2;
        let (severity, title) = if regs > 16 {
            (Severity::Warning, format!("{regs} live vec4 registers limit the waves in flight"))
        } else if regs > 8 {
            (Severity::Info, format!("{regs} live vec4 registers rule out double-width waves"))
        } else {
            return;
        };
        self.add(
            "register-pressure",
            severity,
            vec![self.info.gpr_peak_at],
            title,
            format!(
                "At full precision an Adreno 650 or 660 (64 vec4 per lane) fits {} waves and an \
                 Adreno 7xx (96 vec4) fits {}. Mesa only doubles the wave width up to 8 and 12 \
                 registers, and found that fewer than 8 waves hide latency badly.",
                waves(64),
                waves(96)
            ),
            "Shorten lifetimes: fetch textures closer to their use, and recompute cheap values. \
             Values that fit 16 bits take half a register.",
        );
    }

    fn turnip_half_precision(&mut self) {
        let mut nodes = Vec::new();
        let mut bad = BTreeSet::new();
        for (i, instr) in self.program.instrs() {
            let Instr::Alu(alu) = instr else { continue };
            let mut used: Vec<(Src, u8)> = alu.scalar_args();
            for k in 0..3 {
                let (src, reads) = (alu.src(k), alu.vector_reads(k));
                used.extend((0..4).filter(|c| reads >> c & 1 == 1).map(|c| (src, src.swz[c])));
            }
            for (src, comp) in used {
                if src.temp || src.rel != Rel::None {
                    continue;
                }
                let Some(v) = self.program.defs.floats.get(&src.reg) else { continue };
                let v = v[usize::from(comp)].abs();
                if v > 65504.0 || v > 0.0 && v < 6.103_515_6e-5 {
                    bad.insert(format!("c{}.{} = {v:?}", src.reg, ["x", "y", "z", "w"][usize::from(comp)]));
                    if nodes.last() != Some(&i) {
                        nodes.push(i);
                    }
                }
            }
        }
        if !nodes.is_empty() {
            let list: Vec<String> = bad.into_iter().collect();
            self.add(
                "half-precision-range",
                Severity::Warning,
                nodes,
                "Constant outside the FP16 range",
                format!(
                    "{}. A half float flushes values below 6.1e-5 to zero or a denormal and \
                     overflows above 65504. An epsilon that becomes zero no longer guards anything.",
                    list.join(", ")
                ),
                "Keep these operations at highp (no RelaxedPrecision), or use an epsilon of at \
                 least 1e-4 if the shader is meant to run at 16 bits.",
            );
        }
        let computed: Vec<usize> = self
            .textures()
            .filter(|(i, t)| {
                t.op == TEX_FETCH
                    && self
                        .info
                        .deps
                        .iter()
                        .any(|d| d.to == *i && d.reg == t.src && self.program.stage == Stage::Pixel)
            })
            .map(|(i, _)| i)
            .collect();
        if !computed.is_empty() {
            self.add(
                "half-precision-coordinates",
                Severity::Info,
                computed,
                "Computed texture coordinates need full precision",
                "Above 0.5 a half float has a step of 1/2048. That is half a texel of a 1024-wide \
                 texture, and filtering shows it as stair steps.",
                "Exclude the instructions feeding these coordinates from any 16-bit lowering.",
            );
        }
    }

    fn turnip_descriptors(&mut self) {
        // Reading a resolved surface looks like this: texel coordinates, point filter, top mip.
        let resolved: Vec<(usize, u8)> = self
            .textures()
            .filter(|(_, t)| t.op == TEX_FETCH && t.dim == 1)
            .filter(|(_, t)| t.unnormalized || t.mag == 0 && t.min == 0)
            .map(|(i, t)| (i, t.slot))
            .collect();
        if !resolved.is_empty() {
            let slots: BTreeSet<String> = resolved.iter().map(|r| format!("tf{}", r.1)).collect();
            self.add(
                "stale-resolve",
                Severity::Warning,
                resolved.iter().map(|r| r.0).collect(),
                format!(
                    "{} may be a render target of an earlier pass",
                    slots.into_iter().collect::<Vec<_>>().join(", ")
                ),
                "Point-sampled or texel-addressed fetches usually read a surface resolved from \
                 eDRAM. If the new pass keeps the old descriptor, or the barrier lacks a \
                 colour-write to shader-read dependency, Turnip reads the tile memory of the last \
                 pass or a stale UBWC copy. The microcode does not say what is bound.",
                "End the pass before the resolve, transition the image to SHADER_READ_ONLY_OPTIMAL \
                 and write the descriptor again whenever the resolve target changes.",
            );
        }
        let slots: BTreeSet<u8> =
            self.textures().filter(|(_, t)| t.has_dest()).map(|(_, t)| t.slot).collect();
        if slots.len() > 16 {
            self.add(
                "sampler-count",
                Severity::Warning,
                Vec::new(),
                format!("{} texture slots in one stage", slots.len()),
                "Adreno has 16 sampler states per stage; more of them need bindless descriptors.",
                "Use bindless descriptors or share sampler states between slots.",
            );
        }
    }

    // -- NVK -----------------------------------------------------------------------------------

    fn nvk_budget(&mut self) {
        if self.program.stage != Stage::Pixel {
            return;
        }
        let (alu, tex) = x1_cost_ms(self.program, self.info, &self.load);
        let cost = alu.max(tex);
        let frame = 1000.0 / f64::from(self.load.fps.max(1));
        let share = cost / frame;
        if share <= X1_SHARE {
            return;
        }
        let Workload { width, height, fps } = self.load;
        let severity = if share > 1.0 { Severity::Error } else { Severity::Warning };
        self.add(
            "stock-clock-budget",
            severity,
            Vec::new(),
            format!("{cost:.1} ms of a {frame:.1} ms frame at 307 MHz"),
            format!(
                "One {width}x{height} layer at {fps} fps takes at least {alu:.2} ms of ALU and \
                 {tex:.2} ms of texture work on a Tegra X1 at the handheld clock. This assumes \
                 every lane is busy and every fetch hits the cache; overdraw multiplies it.{}",
                if self.info.work.unknown_loops {
                    " Loops with an unknown count are counted once."
                } else {
                    ""
                }
            ),
            "Move work to the vertex shader, replace pow and normalisation with lookups, or render \
             the effect at a lower resolution.",
        );
    }

    fn nvk_fetches(&mut self) {
        let depth = self.info.fetch_depth;
        if depth < 2 {
            return;
        }
        self.add(
            "dependent-fetches",
            if depth > 2 { Severity::Warning } else { Severity::Info },
            self.info.dependent_fetches.clone(),
            format!("Texture fetches chained {depth} deep"),
            "Each link waits for the one before. The Switch has 25.6 GB/s of memory bandwidth for \
             CPU and GPU together, so a miss costs hundreds of clocks.",
            "Flatten the chain: bake the indirection, or fetch independent textures in between.",
        );
    }

    fn nvk_registers(&mut self) {
        // 2048 scalar registers per lane, shared by up to 64 warps.
        let regs = self.info.gpr_peak * 4;
        let warps = (2048 / regs.max(1)).min(64);
        if warps >= 32 {
            return;
        }
        self.add(
            "register-pressure",
            if warps < 16 { Severity::Warning } else { Severity::Info },
            vec![self.info.gpr_peak_at],
            format!("{} live vec4 registers leave room for {warps} warps", self.info.gpr_peak),
            "A Maxwell SM has 2048 registers per lane for up to 64 warps. With few warps, texture \
             latency is no longer hidden.",
            "Shorten register lifetimes around the peak.",
        );
    }

    // -- Metal ---------------------------------------------------------------------------------

    fn kills(&self) -> Vec<usize> {
        let kill = |e: Option<Effect>| e == Some(Effect::Kill);
        self.nodes_where(|i| match i {
            Instr::Alu(a) => kill(a.vector_op().map(|o| o.effect)) || kill(a.scalar_op().map(|o| o.effect)),
            _ => false,
        })
    }

    fn early_z(&mut self) {
        if self.program.stage != Stage::Pixel {
            return;
        }
        let kills = self.kills();
        let depth = self.nodes_where(|i| matches!(i, Instr::Alu(a) if a.export && a.vdst == EXPORT_DEPTH));
        let (severity, title) = match (!kills.is_empty(), !depth.is_empty()) {
            (true, true) => (Severity::Warning, "Discard and depth write turn off early Z"),
            (false, true) => (Severity::Warning, "Depth write turns off early Z"),
            (true, false) => (Severity::Info, "Discard delays the depth test"),
            _ => return,
        };
        let detail = match self.backend {
            Backend::Metal => {
                "Apple GPUs shade only the visible surface of opaque geometry. A fragment that can \
                 be discarded or moved in depth cannot be resolved before shading, so everything \
                 behind it is shaded too."
            }
            Backend::Turnip => {
                "Adreno has to disable low-resolution Z writes for such draws, so they no longer \
                 hide what is behind them."
            }
            Backend::Nvk => "Maxwell runs the depth test after the shader for such draws.",
        };
        self.add(
            "late-depth",
            severity,
            kills.into_iter().chain(depth).collect(),
            title,
            detail,
            "Draw these surfaces after the opaque ones. If the shader only ever moves depth one \
             way, declare it: [[depth(greater)]] in Metal, layout(depth_greater) in GLSL.",
        );
    }

    fn metal_vertex_formats(&mut self) {
        let (mut odd, mut wide, mut past) = (Vec::new(), Vec::new(), Vec::new());
        let mut strides: BTreeMap<u8, Vec<usize>> = BTreeMap::new();
        let mut stride = 0;
        for (i, instr) in self.program.instrs() {
            let Instr::Vertex(f) = instr else { continue };
            if !f.mini {
                stride = f.stride;
                if !stride.is_power_of_two() && stride != 0 {
                    strides.entry(stride).or_default().push(i);
                }
            }
            let Some((_, _, size)) = f.format_info() else { continue };
            match f.format {
                16 | 17 => odd.push(i),
                57 => wide.push(i),
                _ => {}
            }
            if stride != 0 && (f.offset < 0 || f.offset + i32::from(size) > i32::from(stride)) {
                past.push(i);
            }
        }
        if !past.is_empty() {
            self.add(
                "attribute-past-stride",
                Severity::Error,
                past,
                "Attribute reaches past the stride",
                "Metal requires offset plus size to stay within the stride of a vertex layout; \
                 pipeline creation fails otherwise.",
                "Bind the same buffer a second time with a shifted offset, or read it as a raw \
                 buffer.",
            );
        }
        if !odd.is_empty() {
            self.add(
                "vertex-format",
                Severity::Warning,
                odd,
                "No Metal vertex format for 10_11_11 or 11_11_10",
                "These normalized formats exist on the Xenos only.",
                "Bind the attribute as one uint and unpack it in the shader, as the translation \
                 does.",
            );
        }
        if !wide.is_empty() {
            self.add(
                "vertex-alignment",
                Severity::Info,
                wide,
                "12-byte attribute",
                "Only a 4-byte alignment is guaranteed. As a vertex attribute that is fine, but \
                 float3 in a Metal buffer is 16 bytes wide and aligned to 16.",
                "When pulling vertices from a buffer by hand, declare the member packed_float3.",
            );
        }
        for (stride, nodes) in strides {
            self.add(
                "vertex-stride",
                Severity::Info,
                nodes,
                format!("Stride of {} bytes is not a power of two", u32::from(stride) * 4),
                "Vertices straddle cache lines, so some of them load two lines.",
                "Pad the vertex to the next power of two if the buffer is rebuilt anyway.",
            );
        }
    }

    fn metal_gamma(&mut self) {
        if self.program.stage != Stage::Pixel {
            return;
        }
        // An exponent near 1/2.2 to 1/2.4 that reaches a multiply feeding exp: gamma by hand.
        let is_gamma = |v: f32| (0.41..=0.46).contains(&v);
        let mut nodes = Vec::new();
        for (i, alu) in self.alus() {
            let literal = |src: &Src, comp: u8| {
                !src.temp
                    && src.rel == Rel::None
                    && self.program.defs.floats.get(&src.reg).is_some_and(|v| is_gamma(v[usize::from(comp)]))
            };
            let scalar = alu.scalar_args().iter().any(|(s, c)| literal(s, *c));
            let vector = (0..3).any(|k| {
                let (src, reads) = (alu.src(k), alu.vector_reads(k));
                (0..4).any(|c| reads >> c & 1 == 1 && literal(&src, src.swz[c]))
            });
            let feeds_exp = || {
                self.info.deps.iter().filter(|d| d.from == i).any(|d| {
                    matches!(&self.program.nodes[d.to].kind, NodeKind::Instr { instr: Instr::Alu(a), .. }
                        if a.scalar_op().is_some_and(|o| o.name == "exp"))
                })
            };
            if (scalar || vector) && feeds_exp() {
                nodes.push(i);
            }
        }
        if !nodes.is_empty() {
            self.add(
                "gamma-mismatch",
                Severity::Warning,
                nodes,
                "The shader applies gamma itself",
                "The eDRAM's 8_8_8_8_GAMMA format uses a piecewise linear curve, not sRGB. If the \
                 target becomes an _sRGB pixel format the colour is encoded twice, and blending \
                 happens in the wrong space.",
                "Render to a plain _unorm format for this shader. Use _sRGB only for targets whose \
                 shader writes linear colour, and convert the PWL curve on resolve.",
            );
        }
    }

    fn run(&mut self) {
        self.undefined_opcodes();
        self.mixed_dimensions();
        self.unguarded_reciprocal();
        match self.backend {
            Backend::Turnip => {
                self.turnip_registers();
                self.turnip_descriptors();
                self.turnip_half_precision();
            }
            Backend::Nvk => {
                self.nvk_budget();
                self.nvk_fetches();
                self.nvk_registers();
            }
            Backend::Metal => {
                self.metal_vertex_formats();
                self.metal_gamma();
            }
        }
        self.early_z();
        self.memexport();
        self.predicated_derivatives();
        self.register_indexing();
        self.dispatch_loop();
        self.out.sort_by_key(|f| std::cmp::Reverse(f.severity));
    }
}

pub fn lint(program: &Program, backend: Backend, load: Workload) -> Vec<Finding> {
    let info = analyze(program);
    let mut lint = Lint { program, info: &info, backend, load, out: Vec::new() };
    lint.run();
    lint.out
}
