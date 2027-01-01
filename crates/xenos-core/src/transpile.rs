//! Translation to WGSL, GLSL ES 3.00 (WebGL2), GLSL 4.50 (Vulkan) and HLSL (shader model 5).
//!
//! Registers, exports and the predicate become global variables and the microcode becomes the body
//! of `xe_shader`, so an early `exece` is a plain `return`. Every generated line remembers the node
//! it came from.

use crate::analysis::{analyze, sets_predicate, Analysis};
use crate::disasm;
use crate::isa::*;
use crate::program::{NodeKind, Program, Stage};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Target {
    Wgsl,
    /// GLSL ES 3.00 for WebGL2.
    Glsl,
    /// GLSL 4.50 for Vulkan.
    Glsl450,
    Hlsl,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Options {
    /// Keep the Direct3D 9 rule that zero times anything is zero, infinity and NaN included.
    pub legacy_mul: bool,
    /// Count executed instructions per pixel. GLSL ES only; used by the cost overlay.
    pub instrument: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { legacy_mul: true, instrument: false }
    }
}

/// Lines `start..=end` (1-based) of the output came from node `ir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Span {
    pub ir: usize,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Warning {
    pub ir: Option<usize>,
    pub message: String,
}

/// A vertex input made from a `vfetch`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Attribute {
    pub name: String,
    pub location: usize,
    pub slot: u8,
    /// In dwords.
    pub offset: i32,
    /// In dwords.
    pub stride: u8,
    pub format: String,
    pub signed: bool,
    pub integer: bool,
    /// Bound as one unsigned integer and unpacked in the shader.
    pub packed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Texture {
    pub slot: u8,
    pub dim: String,
    pub name: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Output {
    pub target: Target,
    pub stage: Stage,
    pub code: String,
    pub spans: Vec<Span>,
    pub warnings: Vec<Warning>,
    pub attributes: Vec<Attribute>,
    pub textures: Vec<Texture>,
    /// Interpolators read by a pixel shader or written by a vertex shader.
    pub interpolators: Vec<u8>,
    pub colors: Vec<u8>,
    pub writes_depth: bool,
    /// Float constants read from the uniform buffer.
    pub constants: Vec<u8>,
    pub uses_memory: bool,
}

const COMPS: [char; 4] = ['x', 'y', 'z', 'w'];
const FLT_MAX: &str = "3.4028235e38";

fn bits(mask: u8) -> Vec<u8> {
    (0..4).filter(|c| mask >> c & 1 == 1).collect()
}

fn letters(comps: &[u8]) -> String {
    comps.iter().map(|&c| COMPS[usize::from(c)]).collect()
}

fn literal(v: f32) -> String {
    if v.is_nan() {
        "0.0".into()
    } else if v.is_infinite() {
        if v > 0.0 {
            FLT_MAX.into()
        } else {
            format!("-{FLT_MAX}")
        }
    } else {
        format!("{v:?}")
    }
}

/// Result of an operation: one value per written component, or one for all of them.
enum Val {
    Each(String),
    Same(String),
}

struct Line {
    ir: Option<usize>,
    indent: usize,
    text: String,
}

struct Gen<'a> {
    program: &'a Program,
    info: Analysis,
    t: Target,
    opt: Options,
    body: Vec<Line>,
    indent: usize,
    ir: Option<usize>,
    helpers: BTreeSet<String>,
    warnings: Vec<Warning>,
    attributes: Vec<Attribute>,
    textures: BTreeSet<Texture>,
    constants: BTreeSet<u8>,
    used_defs: BTreeSet<u8>,
    exports: BTreeSet<u8>,
    /// Registers live in an array because something indexes them.
    array: bool,
    uses_al: bool,
    uses_a0: bool,
    uses_ps: bool,
    uses_p0: bool,
    uses_lod: bool,
    uses_grad: bool,
    uses_bools: bool,
    uses_loops: bool,
    dispatch: bool,
    loop_depth: usize,
    /// Slot, stride and index register of the last full vertex fetch, for the mini fetches after it.
    last_full: Option<(VertexFetch, usize)>,
}

/// Whether control flow maps onto loops and if blocks. Jumps must go forward and nest.
fn is_structured(program: &Program) -> bool {
    // Ends of the open blocks, innermost last.
    let mut open: Vec<(usize, bool)> = Vec::new();
    for (i, slot) in program.cfs.iter().enumerate() {
        while open.last().is_some_and(|&(end, is_loop)| !is_loop && end == i) {
            open.pop();
        }
        if open.iter().any(|&(end, _)| end <= i) {
            return false;
        }
        let room = |target: usize| open.last().is_none_or(|&(end, _)| target <= end);
        match slot.cf {
            Cf::Call { .. } => return false,
            Cf::Return if program.cfs.iter().any(|s| matches!(s.cf, Cf::Call { .. })) => return false,
            Cf::Jump { target, cond } => {
                let target = usize::from(target);
                if cond == Cond::Always || target <= i || !room(target) {
                    return false;
                }
                open.push((target, false));
            }
            Cf::LoopStart { target, id, .. } => {
                let target = usize::from(target);
                let closes = target.checked_sub(1).and_then(|e| program.cfs.get(e)).is_some_and(
                    |s| matches!(s.cf, Cf::LoopEnd { target: t, id: e, .. } if usize::from(t) == i + 1 && e == id),
                );
                if target <= i + 1 || !closes || !room(target) {
                    return false;
                }
                open.push((target, true));
            }
            Cf::LoopEnd { .. } => match open.pop() {
                Some((end, true)) if end == i + 1 => {}
                _ => return false,
            },
            _ => {}
        }
    }
    open.iter().all(|&(end, is_loop)| !is_loop && end == program.cfs.len())
}

impl<'a> Gen<'a> {
    fn glsl(&self) -> bool {
        matches!(self.t, Target::Glsl | Target::Glsl450)
    }

    fn line(&mut self, text: impl Into<String>) {
        self.body.push(Line { ir: self.ir, indent: self.indent, text: text.into() });
    }

    fn open(&mut self, text: impl Into<String>) {
        self.line(text);
        self.indent += 1;
    }

    fn close(&mut self) {
        self.indent -= 1;
        self.line("}");
    }

    fn warn(&mut self, message: impl Into<String>) {
        let warning = Warning { ir: self.ir, message: message.into() };
        if !self.warnings.contains(&warning) {
            self.warnings.push(warning);
        }
    }

    /// Float type of `n` components.
    fn ty(&self, n: usize) -> String {
        match (self.t, n) {
            (Target::Wgsl, 1) => "f32".into(),
            (_, 1) => "float".into(),
            (Target::Wgsl, _) => format!("vec{n}f"),
            (Target::Hlsl, _) => format!("float{n}"),
            _ => format!("vec{n}"),
        }
    }

    fn splat(&self, value: &str, n: usize) -> String {
        match (self.t, n) {
            (_, 1) => value.to_string(),
            (Target::Hlsl, _) => format!("({value}).{}", "x".repeat(n)),
            _ => format!("{}({value})", self.ty(n)),
        }
    }

    fn pick(&self, cond: &str, yes: &str, no: &str) -> String {
        if self.t == Target::Wgsl {
            format!("select({no}, {yes}, {cond})")
        } else {
            format!("(({cond}) ? {yes} : {no})")
        }
    }

    /// `a op b` on `n` components, as a condition the target's `any` or select accepts.
    fn compare(&self, op: &str, a: &str, b: &str, n: usize) -> String {
        if n > 1 && self.glsl() {
            let name = match op {
                "==" => "equal",
                "!=" => "notEqual",
                ">" => "greaterThan",
                _ => "greaterThanEqual",
            };
            format!("{name}({a}, {b})")
        } else {
            format!("{a} {op} {b}")
        }
    }

    fn select_n(&self, cond: &str, yes: &str, no: &str, n: usize) -> String {
        if n > 1 && self.glsl() {
            format!("mix({no}, {yes}, {cond})")
        } else {
            self.pick(cond, yes, no)
        }
    }

    fn saturate(&self, value: &str) -> String {
        if self.glsl() {
            format!("clamp({value}, 0.0, 1.0)")
        } else {
            format!("saturate({value})")
        }
    }

    fn helper(&mut self, name: &str) -> String {
        self.helpers.insert(name.to_string());
        format!("xe_{name}")
    }

    // -- operands ------------------------------------------------------------------------------

    fn reg(&self, index: u8, rel: bool) -> String {
        if rel {
            format!("r[(aL + {index}) & 63]")
        } else if self.array {
            format!("r[{index}]")
        } else {
            format!("r{index}")
        }
    }

    fn constant(&mut self, index: u8, rel: Rel) -> String {
        match rel {
            Rel::None if self.program.defs.floats.contains_key(&index) => {
                self.used_defs.insert(index);
                format!("c{index}")
            }
            Rel::None => {
                self.constants.insert(index);
                format!("c[{index}]")
            }
            _ => {
                self.constants.extend(0..=255);
                let base = if rel == Rel::Loop { "aL" } else { "a0" };
                format!("c[clamp({base} + {index}, 0, 255)]")
            }
        }
    }

    /// Source `src` seen through its swizzle at components `comps`.
    fn src(&mut self, src: &Src, comps: &[u8]) -> String {
        let picked: Vec<u8> = comps.iter().map(|&c| src.swz[usize::from(c)]).collect();
        self.operand(src, &picked)
    }

    /// Components `picked` of the register itself.
    fn operand(&mut self, src: &Src, picked: &[u8]) -> String {
        let mut text =
            if src.temp { self.reg(src.reg, src.rel != Rel::None) } else { self.constant(src.reg, src.rel) };
        if picked != [0, 1, 2, 3] {
            let _ = write!(text, ".{}", letters(picked));
        }
        if src.abs {
            text = format!("abs({text})");
        }
        if src.neg {
            text = format!("-{text}");
        }
        text
    }

    /// Whether the components are literals for which `x * y` needs no zero rule.
    fn is_nonzero_literal(&self, src: &Src, picked: &[u8]) -> bool {
        !src.temp
            && src.rel == Rel::None
            && self.program.defs.floats.get(&src.reg).is_some_and(|v| {
                picked.iter().all(|&c| {
                    let v = v[usize::from(c)];
                    v != 0.0 && v.is_finite()
                })
            })
    }

    fn mul(&mut self, a: &Src, b: &Src, comps: &[u8]) -> String {
        let pick = |s: &Src| comps.iter().map(|&c| s.swz[usize::from(c)]).collect::<Vec<_>>();
        // A literal factor cannot turn zero into NaN, but it does not stop 0 * inf from the other
        // side either: 0 is impossible on the literal side and inf * literal is inf on both.
        let plain = self.is_nonzero_literal(a, &pick(a)) || self.is_nonzero_literal(b, &pick(b));
        let (x, y) = (self.src(a, comps), self.src(b, comps));
        if !self.opt.legacy_mul || plain {
            return format!("{x} * {y}");
        }
        let f = self.helper(&format!("mul{}", comps.len()));
        format!("{f}({x}, {y})")
    }

    fn dot(&mut self, a: &Src, b: &Src, n: usize) -> String {
        let comps: Vec<u8> = (0..n as u8).collect();
        let (x, y) = (self.src(a, &comps), self.src(b, &comps));
        if !self.opt.legacy_mul {
            return format!("dot({x}, {y})");
        }
        self.helper(&format!("mul{n}"));
        let f = self.helper(&format!("dp{n}"));
        format!("{f}({x}, {y})")
    }

    // -- writes --------------------------------------------------------------------------------

    /// `name.comps = value`, where `value` has one component per entry of `comps`.
    fn assign(&mut self, name: &str, comps: &[u8], value: &str) {
        let n = comps.len();
        if n == 4 {
            self.line(format!("{name} = {value};"));
        } else if n == 1 || self.t != Target::Wgsl {
            self.line(format!("{name}.{} = {value};", letters(comps)));
        } else if usize::from(comps[n - 1] - comps[0]) == n - 1 {
            let (before, after): (Vec<u8>, Vec<u8>) =
                ((0..comps[0]).collect(), (comps[n - 1] + 1..4).collect());
            let mut parts = Vec::new();
            if !before.is_empty() {
                parts.push(format!("{name}.{}", letters(&before)));
            }
            parts.push(value.to_string());
            if !after.is_empty() {
                parts.push(format!("{name}.{}", letters(&after)));
            }
            self.line(format!("{name} = vec4f({});", parts.join(", ")));
        } else {
            self.open("{");
            self.line(format!("let v = {value};"));
            for (i, &c) in comps.iter().enumerate() {
                self.line(format!("{name}.{} = v.{};", COMPS[usize::from(c)], COMPS[i]));
            }
            self.close();
        }
    }

    fn store(&mut self, name: &str, mask: u8, value: Val, clamp: bool) {
        let comps = bits(mask);
        if comps.is_empty() {
            return;
        }
        let value = match value {
            Val::Each(v) if clamp => self.saturate(&v),
            Val::Each(v) => v,
            Val::Same(v) => {
                let v = if clamp { self.saturate(&v) } else { v };
                self.splat(&v, comps.len())
            }
        };
        self.assign(name, &comps, &value);
    }

    fn export(&mut self, index: u8) -> String {
        self.exports.insert(index);
        disasm::export_name(index, self.program.stage)
    }

    // -- ALU -----------------------------------------------------------------------------------

    fn discard(&mut self, cond: &str) {
        if self.program.stage == Stage::Vertex {
            self.warn("pixel kill in a vertex shader has no effect and was dropped");
            return;
        }
        self.open(format!("if ({cond}) {{"));
        self.line("discard;");
        self.close();
    }

    fn set_address(&mut self, value: &str, round: bool) {
        let value = if round { format!("floor({value} + 0.5)") } else { format!("floor({value})") };
        let cast = if self.t == Target::Wgsl { "i32" } else { "int" };
        self.line(format!("a0 = {cast}(clamp({value}, -256.0, 255.0));"));
    }

    fn vector(&mut self, alu: &Alu, op: &VectorOp) -> Val {
        let mask = alu.vector_writes();
        let comps = bits(mask);
        let n = comps.len().max(1);
        let s: [Src; 3] = std::array::from_fn(|i| alu.src(i));
        let infix = |name: &str| match name {
            "seq" | "cndeq" | "setp_eq_push" | "kill_eq" => "==",
            "sgt" | "cndgt" | "setp_gt_push" | "kill_gt" => ">",
            "sge" | "cndge" | "setp_ge_push" | "kill_ge" => ">=",
            _ => "!=",
        };
        match op.name {
            "maxa" => {
                let w = self.src(&s[0], &[3]);
                self.set_address(&w, true);
            }
            "kill_eq" | "kill_gt" | "kill_ge" | "kill_ne" => {
                let all = [0, 1, 2, 3];
                let (a, b) = (self.src(&s[0], &all), self.src(&s[1], &all));
                let cond = format!("any({})", self.compare(infix(op.name), &a, &b, 4));
                self.discard(&cond);
                // A killed pixel's registers no longer matter.
                return Val::Same("0.0".into());
            }
            "setp_eq_push" | "setp_ne_push" | "setp_gt_push" | "setp_ge_push" => {
                let cmp = infix(op.name);
                let (aw, bw) = (self.src(&s[0], &[3]), self.src(&s[1], &[3]));
                let (ax, bx) = (self.src(&s[0], &[0]), self.src(&s[1], &[0]));
                self.line(format!("p0 = {aw} == 0.0 && {bw} {cmp} 0.0;"));
                let cond = format!("{ax} == 0.0 && {bx} {cmp} 0.0");
                return Val::Same(self.pick(&cond, "0.0", &format!("{ax} + 1.0")));
            }
            _ => {}
        }
        if comps.is_empty() {
            return Val::Same("0.0".into());
        }
        match op.name {
            "dp4" => return Val::Same(self.dot(&s[0], &s[1], 4)),
            "dp3" => return Val::Same(self.dot(&s[0], &s[1], 3)),
            "dp2add" => {
                let sum = self.dot(&s[0], &s[1], 2);
                let c = self.src(&s[2], &[0]);
                return Val::Same(format!("{sum} + {c}"));
            }
            "max4" => {
                let parts: Vec<String> = (0..4).map(|c| self.src(&s[0], &[c])).collect();
                return Val::Same(format!(
                    "max(max({}, {}), max({}, {}))",
                    parts[0], parts[1], parts[2], parts[3]
                ));
            }
            "cube" => {
                // The microcode passes the direction as zzxy.
                let dir = self.src(&s[0], &[2, 3, 0]);
                let f = self.helper("cube");
                let all = if n == 4 { String::new() } else { format!(".{}", letters(&comps)) };
                return Val::Each(format!("{f}({dir}){all}"));
            }
            "dst" => {
                let parts: Vec<String> = comps
                    .iter()
                    .map(|&c| match c {
                        0 => "1.0".into(),
                        1 => self.mul(&s[0], &s[1], &[1]),
                        2 => self.src(&s[0], &[2]),
                        _ => self.src(&s[1], &[3]),
                    })
                    .collect();
                return Val::Each(if n == 1 {
                    parts[0].clone()
                } else {
                    format!("{}({})", self.ty(n), parts.join(", "))
                });
            }
            _ => {}
        }
        let (zero, one) = (self.splat("0.0", n), self.splat("1.0", n));
        let a = self.src(&s[0], &comps);
        Val::Each(match op.name {
            "frc" if self.t == Target::Hlsl => format!("frac({a})"),
            "frc" => format!("fract({a})"),
            "trunc" => format!("trunc({a})"),
            "floor" => format!("floor({a})"),
            "max" | "maxa" if s[0] == s[1] => a,
            "mul" => self.mul(&s[0], &s[1], &comps),
            "mad" => {
                let product = self.mul(&s[0], &s[1], &comps);
                let c = self.src(&s[2], &comps);
                format!("{product} + {c}")
            }
            "cndeq" | "cndge" | "cndgt" => {
                let cond = self.compare(infix(op.name), &a, &zero, n);
                let (yes, no) = (self.src(&s[1], &comps), self.src(&s[2], &comps));
                self.select_n(&cond, &yes, &no, n)
            }
            name => {
                let b = self.src(&s[1], &comps);
                match name {
                    "add" => format!("{a} + {b}"),
                    "max" | "maxa" => format!("max({a}, {b})"),
                    "min" => format!("min({a}, {b})"),
                    _ => {
                        let cond = self.compare(infix(name), &a, &b, n);
                        self.select_n(&cond, &one, &zero, n)
                    }
                }
            }
        })
    }

    fn scalar(&mut self, alu: &Alu, op: &ScalarOp) -> String {
        let args = alu.scalar_args();
        let text: Vec<String> = args.iter().map(|(s, c)| self.operand(s, &[*c])).collect();
        let a = text.first().cloned().unwrap_or_default();
        let b = text.get(1).cloned().unwrap_or_default();
        let hlsl = self.t == Target::Hlsl;
        let set = |g: &Self, cmp: &str| g.pick(&format!("{a} {cmp} 0.0"), "1.0", "0.0");
        match op.name {
            "adds" | "addsc" => format!("{a} + {b}"),
            "subs" | "subsc" => format!("{a} - {b}"),
            "adds_prev" => format!("{a} + ps"),
            "subs_prev" => format!("{a} - ps"),
            "muls" | "mulsc" | "muls_prev" => {
                let other = if op.name == "muls_prev" { "ps" } else { &b };
                let literal = args.iter().any(|(s, c)| self.is_nonzero_literal(s, &[*c]));
                if !self.opt.legacy_mul || literal {
                    format!("{a} * {other}")
                } else {
                    format!("{}({a}, {other})", self.helper("mul1"))
                }
            }
            "muls_prev2" => {
                self.helper("mul1");
                format!("{}({a}, {b}, ps)", self.helper("mulprev2"))
            }
            "maxs" | "maxas" | "maxasf" => {
                if op.effect == Effect::Address {
                    self.set_address(&a, op.name == "maxas");
                }
                if a == b {
                    a
                } else {
                    format!("max({a}, {b})")
                }
            }
            "mins" => format!("min({a}, {b})"),
            "seqs" => set(self, "=="),
            "sgts" => set(self, ">"),
            "sges" => set(self, ">="),
            "snes" => set(self, "!="),
            "frcs" if hlsl => format!("frac({a})"),
            "frcs" => format!("fract({a})"),
            "truncs" => format!("trunc({a})"),
            "floors" => format!("floor({a})"),
            "exp" => format!("exp2({a})"),
            "log" => format!("log2({a})"),
            "logc" | "rcpc" | "rcpf" | "rsqc" | "rsqf" => format!("{}({a})", self.helper(op.name)),
            "rcp" => format!("1.0 / {a}"),
            "rsq" if hlsl => format!("rsqrt({a})"),
            "rsq" if self.t == Target::Wgsl => format!("inverseSqrt({a})"),
            "rsq" => format!("inversesqrt({a})"),
            "sqrt" | "sin" | "cos" => format!("{}({a})", op.name),
            "setp_eq" | "setp_ne" | "setp_gt" | "setp_ge" => {
                let cmp = match op.name {
                    "setp_eq" => "==",
                    "setp_ne" => "!=",
                    "setp_gt" => ">",
                    _ => ">=",
                };
                self.line(format!("p0 = {a} {cmp} 0.0;"));
                self.pick("p0", "0.0", "1.0")
            }
            "setp_inv" => {
                self.line(format!("p0 = {a} == 1.0;"));
                let other = self.pick(&format!("{a} == 0.0"), "1.0", &a);
                self.pick("p0", "0.0", &other)
            }
            "setp_pop" => {
                self.line(format!("p0 = {a} - 1.0 <= 0.0;"));
                self.pick("p0", "0.0", &format!("{a} - 1.0"))
            }
            "setp_clr" => {
                self.line("p0 = false;");
                FLT_MAX.into()
            }
            "setp_rstr" => {
                self.line(format!("p0 = {a} == 0.0;"));
                self.pick("p0", "0.0", &a)
            }
            "kills_eq" | "kills_gt" | "kills_ge" | "kills_ne" | "kills_one" => {
                let cond = match op.name {
                    "kills_eq" => format!("{a} == 0.0"),
                    "kills_gt" => format!("{a} > 0.0"),
                    "kills_ge" => format!("{a} >= 0.0"),
                    "kills_ne" => format!("{a} != 0.0"),
                    _ => format!("{a} == 1.0"),
                };
                self.discard(&cond);
                "0.0".into()
            }
            _ => "ps".into(),
        }
    }

    fn alu(&mut self, alu: &Alu) {
        let (Some(vop), Some(sop)) = (alu.vector_op(), alu.scalar_op()) else { return };
        let (vector, scalar) = (alu.vector_active(), alu.scalar_active());
        let export = alu.export.then(|| self.export(alu.vdst));
        let sname = export.clone().unwrap_or_else(|| self.reg(alu.sdst, alu.sdst_rel));
        let vname = export.clone().unwrap_or_else(|| self.reg(alu.vdst, alu.vdst_rel));
        // Both halves read their operands before either writes. Computing the scalar result into
        // `ps` first and storing it last gives the same outcome.
        let mut pending = None;
        if scalar {
            let value = self.scalar(alu, sop);
            if vector || self.uses_ps {
                if value != "ps" {
                    self.uses_ps = true;
                    self.line(format!("ps = {value};"));
                }
                pending = Some("ps".to_string());
            } else if alu.scalar_writes() != 0 {
                pending = Some(value);
            }
        }
        if vector {
            let value = self.vector(alu, vop);
            self.store(&vname, alu.vector_writes(), value, alu.vclamp);
        }
        if let Some(value) = pending {
            self.store(&sname, alu.scalar_writes(), Val::Same(value), alu.sclamp);
        }
        if let Some(name) = export {
            self.store(&name, alu.const0_writes(), Val::Same("0.0".into()), false);
            self.store(&name, alu.const1_writes(), Val::Same("1.0".into()), false);
            if (EXPORT_DATA0..EXPORT_DATA0 + 5).contains(&alu.vdst) {
                self.memory_store(&name, alu.vdst - EXPORT_DATA0);
            }
        }
        if !vector && !scalar && alu.const0_writes() | alu.const1_writes() == 0 {
            self.line("// nop");
        }
    }

    /// The export address is a float whose mantissa holds the element index, so that `mad` with the
    /// stream constant can compute it.
    fn memory_store(&mut self, name: &str, element: u8) {
        if self.t == Target::Glsl {
            self.warn("memexport needs a storage buffer, which WebGL2 lacks; the value is dropped");
            return;
        }
        self.warn(
            "memexport writes whole float4 elements; the stream constant's format and endian fields \
             are not applied",
        );
        self.exports.insert(EXPORT_ADDRESS);
        let bits = match self.t {
            Target::Wgsl => "bitcast<u32>(eA.y)",
            Target::Hlsl => "asuint(eA.y)",
            _ => "floatBitsToUint(eA.y)",
        };
        self.line(format!("xe_memory[({bits} & 0x7FFFFFu) + {element}u] = {name};"));
    }

    // -- fetches -------------------------------------------------------------------------------

    /// Writes `value` (four components) through a fetch destination swizzle.
    fn fetch_store(&mut self, dst: u8, rel: bool, swz: u16, value: &str) {
        let name = self.reg(dst, rel);
        let code = |i: u8| (swz >> (3 * i) & 7) as u8;
        let from: Vec<u8> = (0..4).filter(|&i| code(i) < 4).collect();
        if !from.is_empty() {
            let picked: Vec<u8> = from.iter().map(|&i| code(i)).collect();
            let value = if picked == [0, 1, 2, 3] {
                value.to_string()
            } else {
                format!("{value}.{}", letters(&picked))
            };
            self.assign(&name, &from, &value);
        }
        for (constant, text) in [(4, "0.0"), (5, "1.0")] {
            let mask = (0..4).fold(0, |m, i| m | u8::from(code(i) == constant) << i);
            self.store(&name, mask, Val::Same(text.into()), false);
        }
    }

    fn vertex_fetch(&mut self, f: &VertexFetch, node: usize) {
        let mut full = *f;
        let mut at = node;
        if f.mini {
            match self.last_full {
                Some((last, n)) => {
                    (full.slot, full.stride, full.src, full.src_swz) =
                        (last.slot, last.stride, last.src, last.src_swz);
                    at = n;
                }
                None => self.warn("vfetch_mini without a vfetch_full before it"),
            }
        } else {
            self.last_full = Some((*f, node));
        }
        if self.program.stage == Stage::Pixel {
            self.warn("vertex fetch in a pixel shader is not supported; it reads zero");
            let zero = self.splat("0.0", 4);
            self.fetch_store(f.dst, f.dst_rel, f.dst_swz, &zero);
            return;
        }
        let plain = full.src == 0
            && full.src_swz == 0
            && !full.src_rel
            && !self.info.deps.iter().any(|d| d.to == at && d.reg == 0);
        if !plain {
            self.warn(
                "the vertex index is computed; the output reads the current vertex instead of \
                 indexing the buffer",
            );
        }
        let Some((format, ..)) = f.format_info() else {
            self.warn(format!("undefined vertex format {}; it reads zero", f.format));
            let zero = self.splat("0.0", 4);
            self.fetch_store(f.dst, f.dst_rel, f.dst_swz, &zero);
            return;
        };
        let packed = matches!(f.format, 16 | 17);
        let same = |a: &Attribute| {
            a.slot == full.slot
                && a.offset == f.offset
                && a.stride == full.stride
                && a.format == format
                && a.signed == f.signed
                && a.integer == f.integer
        };
        let found = self.attributes.iter().position(same);
        let index = found.unwrap_or_else(|| {
            let location = self.attributes.len();
            let base = format!("vf{}_{}", full.slot, f.offset).replace('-', "m");
            let taken = self.attributes.iter().any(|a| a.name == base);
            self.attributes.push(Attribute {
                name: if taken { format!("{base}_{location}") } else { base },
                location,
                slot: full.slot,
                offset: f.offset,
                stride: full.stride,
                format: format.into(),
                signed: f.signed,
                integer: f.integer,
                packed,
            });
            location
        });
        if index == 16 {
            self.warn("more than 16 vertex inputs; most APIs reject this");
        }
        let a = self.attributes[index].clone();
        let mut value = a.name.clone();
        if packed {
            let name = match (f.format, f.signed) {
                (16, false) => "unpack_10_11_11",
                (16, true) => "unpack_10_11_11s",
                (_, false) => "unpack_11_11_10",
                (_, true) => "unpack_11_11_10s",
            };
            value = format!("{}({value})", self.helper(name));
            if f.integer {
                self.warn("integer packed formats are read as normalized");
            }
        } else if input_type(&a, self.t) != self.ty(4) {
            value = format!("{}({value})", self.ty(4));
        }
        if f.exp_adjust != 0 {
            value = format!("({value} * {})", literal(2f32.powi(f.exp_adjust.into())));
        }
        self.fetch_store(f.dst, f.dst_rel, f.dst_swz, &value);
    }

    fn texture(&mut self, slot: u8, dim: u8) -> String {
        // One-dimensional textures are bound as two-dimensional ones of height 1.
        let dim = dim.max(1);
        let others = self.textures.iter().any(|t| t.slot == slot && t.dim != DIM_NAMES[usize::from(dim)]);
        let suffix = ["", "", "_3d", "_cube"][usize::from(dim)];
        if others {
            self.warn(format!("tf{slot} is sampled with two different dimensions"));
        }
        let name = format!("tf{slot}{suffix}");
        self.textures.insert(Texture { slot, dim: DIM_NAMES[usize::from(dim)].into(), name: name.clone() });
        name
    }

    fn size(&mut self, name: &str, dim: u8) -> String {
        let (n, kind) = if dim == 2 { (3, "3D") } else { (2, "2D") };
        match self.t {
            Target::Wgsl => format!("vec{n}f(textureDimensions({name}))"),
            Target::Glsl => format!("vec{n}(textureSize({name}, 0))"),
            Target::Glsl450 => format!("vec{n}(textureSize(sampler{kind}({name}, {name}_s), 0))"),
            Target::Hlsl => format!("{}({name})", self.helper(&format!("size{n}"))),
        }
    }

    fn texture_fetch(&mut self, f: &TextureFetch) {
        let src = self.reg(f.src, f.src_rel);
        let comp = |i: usize| f.src_swz >> (2 * i) & 3;
        let coord = |n: usize| format!("{src}.{}", letters(&(0..n).map(comp).collect::<Vec<_>>()));
        match f.op {
            TEX_SET_LOD => {
                self.uses_lod = true;
                let x = coord(1);
                return self.line(format!("xe_lod = {x};"));
            }
            TEX_SET_GRAD_H | TEX_SET_GRAD_V => {
                self.uses_grad = true;
                let name = if f.op == TEX_SET_GRAD_H { "xe_grad_h" } else { "xe_grad_v" };
                return self.line(format!("{name} = {};", coord(3)));
            }
            _ => {}
        }
        let pixel = self.program.stage == Stage::Pixel;
        let (ddx, ddy) = match self.t {
            Target::Wgsl => ("dpdx", "dpdy"),
            Target::Hlsl => ("ddx", "ddy"),
            _ => ("dFdx", "dFdy"),
        };
        if f.op == TEX_GET_GRADIENTS {
            let uv = coord(2);
            let value = if pixel {
                format!("{}({ddx}({uv}), {ddy}({uv})).xzyw", self.ty(4))
            } else {
                self.warn("gradients do not exist in a vertex shader; they read zero");
                self.splat("0.0", 4)
            };
            return self.fetch_store(f.dst, f.dst_rel, f.dst_swz, &value);
        }
        let name = self.texture(f.slot, f.dim);
        let n = if f.dim >= 2 { 3 } else { 2 };
        let vec = self.ty(n);
        let mut uv = if f.dim == 0 { format!("{vec}({}, 0.5)", coord(1)) } else { coord(n) };
        if f.dim == 3 {
            uv = format!("{}({uv})", self.helper("cube_dir"));
        } else {
            if f.offset[..n].iter().any(|&o| o != 0) {
                let parts: Vec<String> = f.offset[..n].iter().map(|&o| literal(f32::from(o) / 2.0)).collect();
                let size = self.size(&name, f.dim);
                let scale = if f.unnormalized { String::new() } else { format!(" / {size}") };
                uv = format!("{uv} + {vec}({}){scale}", parts.join(", "));
            }
            if f.unnormalized {
                let size = self.size(&name, f.dim);
                uv = format!("({uv}) / {size}");
            }
        }
        let value = match f.op {
            TEX_GET_BCF => {
                self.warn("getBCF reads zero: border colour blending is not modelled");
                self.splat("0.0", 4)
            }
            TEX_GET_WEIGHTS if f.dim == 3 => {
                self.warn("getWeights on a cube map reads zero");
                self.splat("0.0", 4)
            }
            TEX_GET_WEIGHTS => {
                self.warn("getWeights assumes the top mip level; the mip weight reads zero");
                let size = self.size(&name, f.dim);
                let hlsl = self.t == Target::Hlsl;
                let fract = if hlsl { "frac" } else { "fract" };
                let pad = if n == 3 { "0.0" } else { "0.0, 0.0" };
                format!("{}({fract}(({uv}) * {size} - 0.5), {pad})", self.ty(4))
            }
            TEX_GET_LOD => {
                if pixel && f.dim != 3 {
                    let size = self.size(&name, f.dim);
                    let lod = self.helper(&format!("lod{n}"));
                    format!("{}({lod}(({uv}) * {size}), 0.0, 0.0, 0.0)", self.ty(4))
                } else {
                    self.warn("getCompTexLOD is only translated for 2D and 3D textures in pixel shaders");
                    self.splat("0.0", 4)
                }
            }
            _ => self.sample(f, &name, &uv, n, pixel),
        };
        self.fetch_store(f.dst, f.dst_rel, f.dst_swz, &value);
    }

    fn sample(&mut self, f: &TextureFetch, name: &str, uv: &str, n: usize, pixel: bool) -> String {
        let bias = f32::from(f.lod_bias) / 16.0;
        let kind = ["2D", "2D", "3D", "Cube"][usize::from(f.dim)];
        let object = match self.t {
            Target::Glsl450 => format!("sampler{kind}({name}, {name}_s)"),
            _ => name.to_string(),
        };
        if f.register_gradients {
            self.uses_grad = true;
            let part = if n == 2 { ".xy" } else { "" };
            let args = format!("{uv}, xe_grad_h{part}, xe_grad_v{part}");
            return match self.t {
                Target::Wgsl => format!("textureSampleGrad({name}, {name}_s, {args})"),
                Target::Hlsl => format!("{name}.SampleGrad({name}_s, {args})"),
                _ => format!("textureGrad({object}, {args})"),
            };
        }
        let amount = match (f.register_lod, bias != 0.0) {
            (true, true) => Some(format!("xe_lod + {}", literal(bias))),
            (true, false) => Some("xe_lod".into()),
            (false, true) => Some(literal(bias)),
            (false, false) => None,
        };
        self.uses_lod |= f.register_lod;
        let mut implicit = f.computed_lod && pixel;
        if implicit && self.t == Target::Hlsl && (self.loop_depth > 0 || self.dispatch) {
            self.warn("HLSL has no implicit derivatives inside loops; the fetch uses mip 0");
            implicit = false;
        }
        match (self.t, implicit, amount) {
            (Target::Wgsl, true, None) => format!("textureSample({name}, {name}_s, {uv})"),
            (Target::Wgsl, true, Some(b)) => format!("textureSampleBias({name}, {name}_s, {uv}, {b})"),
            (Target::Hlsl, true, None) => format!("{name}.Sample({name}_s, {uv})"),
            (Target::Hlsl, true, Some(b)) => format!("{name}.SampleBias({name}_s, {uv}, {b})"),
            (_, true, None) => format!("texture({object}, {uv})"),
            (_, true, Some(b)) => format!("texture({object}, {uv}, {b})"),
            (t, false, level) => {
                let level = level.unwrap_or_else(|| "0.0".into());
                match t {
                    Target::Wgsl => format!("textureSampleLevel({name}, {name}_s, {uv}, {level})"),
                    Target::Hlsl => format!("{name}.SampleLevel({name}_s, {uv}, {level})"),
                    _ => format!("textureLod({object}, {uv}, {level})"),
                }
            }
        }
    }

    // -- control flow --------------------------------------------------------------------------

    fn bool_constant(&mut self, index: u8) -> String {
        if let Some(v) = self.program.defs.bools.get(&index) {
            return v.to_string();
        }
        self.uses_bools = true;
        let comp = COMPS[usize::from(index / 32 % 4)];
        format!("((b[{}].{comp} >> {}u) & 1u) != 0u", index / 128, index % 32)
    }

    fn cond(&mut self, cond: Cond) -> String {
        match cond {
            Cond::Always => "true".into(),
            Cond::Pred(true) => "p0".into(),
            Cond::Pred(false) => "!p0".into(),
            Cond::Bool(index, true) => self.bool_constant(index),
            Cond::Bool(index, false) => format!("!({})", self.bool_constant(index)),
        }
    }

    /// Count, start and step of a loop constant.
    fn loop_constant(&mut self, id: u8) -> [String; 3] {
        if let Some(v) = self.program.defs.loops.get(&id) {
            return v.map(|n| n.to_string());
        }
        self.uses_loops = true;
        ["x", "y", "z"].map(|c| format!("i[{id}].{c}"))
    }

    /// The instructions of a clause. `known` is the value the predicate is known to have.
    fn clause(&mut self, nodes: std::ops::Range<usize>, mut known: Option<bool>) {
        let mut open: Option<bool> = None;
        for node in nodes {
            let NodeKind::Instr { instr, .. } = self.program.nodes[node].kind else { continue };
            let wanted = instr.pred().filter(|&p| known != Some(p));
            if open != wanted {
                self.ir = None;
                if open.is_some() {
                    self.close();
                }
                if let Some(p) = wanted {
                    self.ir = Some(node);
                    self.open(if p { "if (p0) {" } else { "if (!p0) {" });
                }
                open = wanted;
            }
            self.ir = Some(node);
            match &instr {
                Instr::Alu(alu) => self.alu(alu),
                Instr::Vertex(f) => self.vertex_fetch(f, node),
                Instr::Texture(f) => self.texture_fetch(f),
                Instr::Unknown { .. } => {
                    self.warn("undefined opcode; the instruction was skipped");
                    self.line("// undefined opcode");
                }
            }
            if sets_predicate(&instr) {
                known = None;
                if open.take().is_some() {
                    self.ir = None;
                    self.close();
                }
            }
        }
        self.ir = None;
        if open.is_some() {
            self.close();
        }
    }

    fn instrument(&mut self, nodes: std::ops::Range<usize>) {
        if !self.opt.instrument || nodes.is_empty() {
            return;
        }
        let peak = nodes.clone().map(|n| self.info.pressure[n]).max().unwrap_or(0);
        self.line(format!("xe_cost += vec2({}.0, 0.0);", nodes.len()));
        self.line(format!("xe_cost.y = max(xe_cost.y, {peak}.0);"));
    }

    /// Emits an exec clause. Returns true when the shader always ends here.
    fn exec(&mut self, e: Exec, node: usize) -> bool {
        let nodes = node + 1..node + 1 + usize::from(e.count);
        if e.cond == Cond::Always {
            self.instrument(nodes.clone());
            self.clause(nodes, None);
            return e.end;
        }
        let cond = self.cond(e.cond);
        self.ir = Some(node);
        self.open(format!("if ({cond}) {{"));
        self.instrument(nodes.clone());
        self.clause(nodes, if let Cond::Pred(p) = e.cond { Some(p) } else { None });
        if e.end {
            self.ir = Some(node);
            self.line("return;");
        }
        self.ir = Some(node);
        self.close();
        false
    }

    fn comment(&mut self, cf: usize, node: usize) {
        self.ir = Some(node);
        let text = disasm::cf_summary(&self.program.cfs[cf].cf, self.program.stage);
        self.line(format!("// {cf}: {text}"));
    }

    fn cf_nodes(&self) -> Vec<usize> {
        let is_cf = |i: &usize| self.program.nodes[*i].kind == NodeKind::Cf;
        (0..self.program.nodes.len()).filter(is_cf).collect()
    }

    fn structured(&mut self) {
        let program = self.program;
        let nodes = self.cf_nodes();
        // Forward jumps are blocks that close at their target.
        let mut closes: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < program.cfs.len() {
            self.ir = None;
            while closes.last() == Some(&i) {
                closes.pop();
                self.close();
            }
            self.comment(i, nodes[i]);
            match program.cfs[i].cf {
                Cf::Exec(e) => {
                    if self.exec(e, nodes[i]) {
                        // Nothing after this runs, up to the end of the enclosing block.
                        let block = closes.last().copied().unwrap_or(program.cfs.len());
                        let end = (i + 1..block)
                            .scan(0, |depth, k| {
                                match program.cfs[k].cf {
                                    Cf::LoopStart { .. } => *depth += 1,
                                    Cf::LoopEnd { .. } => *depth -= 1,
                                    _ => {}
                                }
                                Some((k, *depth))
                            })
                            .find(|&(_, depth)| depth < 0)
                            .map_or(block, |(k, _)| k);
                        if end < program.cfs.len() || !closes.is_empty() || self.loop_depth > 0 {
                            self.ir = Some(nodes[i]);
                            self.line("return;");
                        }
                        i = end;
                        if i < program.cfs.len() && matches!(program.cfs[i].cf, Cf::LoopEnd { .. }) {
                            self.ir = Some(nodes[i]);
                            self.loop_depth -= 1;
                            self.close();
                            i += 1;
                        }
                        continue;
                    }
                }
                Cf::LoopStart { id, repeat, .. } => {
                    let [count, start, _] = self.loop_constant(id);
                    let d = self.loop_depth;
                    if self.uses_al {
                        match self.t {
                            Target::Wgsl => self.line(format!("let al{d} = aL;")),
                            _ => self.line(format!("int al{d} = aL;")),
                        }
                        if !repeat {
                            self.line(format!("aL = {start};"));
                        }
                    }
                    let var = if self.t == Target::Wgsl { "var" } else { "int" };
                    self.open(format!("for ({var} n{d} = 0; n{d} < {count}; n{d}++) {{"));
                    self.loop_depth += 1;
                }
                Cf::LoopEnd { id, pred_break, .. } => {
                    if self.uses_al {
                        let step = self.loop_constant(id)[2].clone();
                        self.line(format!("aL += {step};"));
                    }
                    if let Some(p) = pred_break {
                        self.open(if p { "if (p0) {" } else { "if (!p0) {" });
                        self.line("break;");
                        self.close();
                    }
                    self.loop_depth -= 1;
                    self.close();
                    if self.uses_al {
                        self.line(format!("aL = al{};", self.loop_depth));
                    }
                }
                Cf::Jump { target, cond } => {
                    let cond = self.cond(cond);
                    self.open(format!("if (!({cond})) {{"));
                    closes.push(target.into());
                }
                _ => {}
            }
            i += 1;
        }
        self.ir = None;
        while closes.pop().is_some() {
            self.close();
        }
    }

    /// Any control flow at all, as a loop around a switch on the control flow index.
    fn dispatched(&mut self) {
        let program = self.program;
        let nodes = self.cf_nodes();
        let count = program.cfs.len();
        let mut leader = vec![false; count + 1];
        leader[0] = true;
        for (i, slot) in program.cfs.iter().enumerate() {
            match slot.cf {
                Cf::Jump { target, .. }
                | Cf::Call { target, .. }
                | Cf::LoopStart { target, .. }
                | Cf::LoopEnd { target, .. } => {
                    leader[usize::from(target)] = true;
                    leader[i + 1] = true;
                }
                Cf::Return => leader[i + 1] = true,
                _ => {}
            }
        }
        let wgsl = self.t == Target::Wgsl;
        self.ir = None;
        self.warn("jumps or calls do not nest; control flow is emulated with a switch in a loop");
        self.line(if wgsl { "var pc = 0;" } else { "int pc = 0;" });
        let var = if wgsl { "var" } else { "int" };
        if self.t == Target::Hlsl {
            self.line("[loop]");
        }
        self.open(format!("for ({var} guard = 0; guard < 65536 && pc < {count}; guard++) {{"));
        self.open("switch (pc) {");
        let mut i = 0;
        while i < count {
            self.ir = None;
            self.open(format!("case {i}: {{"));
            let mut ended = false;
            loop {
                let next = i + 1;
                if !ended {
                    self.comment(i, nodes[i]);
                    ended = self.branch_or_exec(i, next, nodes[i], leader[next]);
                }
                i = next;
                if leader[i] || i == count {
                    break;
                }
            }
            self.ir = None;
            if !wgsl && !ended {
                self.line("break;");
            }
            self.close();
        }
        if wgsl {
            self.line("default: {}");
        } else {
            self.line("default: break;");
        }
        self.close();
        self.close();
    }

    /// One control flow instruction of the dispatch loop. Returns true after a `return`.
    fn branch_or_exec(&mut self, i: usize, next: usize, node: usize, last: bool) -> bool {
        let goto = |g: &Self, cond: &str, target: u16| match cond {
            "true" => format!("pc = {target};"),
            _ => format!("pc = {};", g.pick(cond, &target.to_string(), &next.to_string())),
        };
        match self.program.cfs[i].cf {
            Cf::Exec(e) => {
                if self.exec(e, node) {
                    self.ir = Some(node);
                    self.line("return;");
                    return true;
                }
                self.ir = None;
                if last {
                    self.line(format!("pc = {next};"));
                }
            }
            Cf::Jump { target, cond } => {
                let cond = self.cond(cond);
                let text = goto(self, &cond, target);
                self.line(text);
            }
            Cf::Call { target, cond } => {
                let cond = self.cond(cond);
                self.line(format!("pc = {next};"));
                self.open(format!("if ({cond}) {{"));
                self.line(format!("calls[call_depth & 3] = {next};"));
                self.line("call_depth++;");
                self.line(format!("pc = {target};"));
                self.close();
            }
            Cf::Return => {
                self.line(format!("pc = {next};"));
                self.open("if (call_depth > 0) {");
                self.line("call_depth--;");
                self.line("pc = calls[call_depth & 3];");
                self.close();
            }
            Cf::LoopStart { target, repeat, id } => {
                let [count, start, _] = self.loop_constant(id);
                self.line(format!("pc = {target};"));
                self.open(format!("if ({count} > 0) {{"));
                self.line("loop_al[loop_depth & 3] = aL;");
                self.line("loop_n[loop_depth & 3] = 0;");
                self.line("loop_depth++;");
                if !repeat {
                    self.line(format!("aL = {start};"));
                }
                self.line(format!("pc = {next};"));
                self.close();
            }
            Cf::LoopEnd { target, id, pred_break } => {
                let [count, _, step] = self.loop_constant(id);
                self.line("loop_n[(loop_depth - 1) & 3]++;");
                self.line(format!("aL += {step};"));
                let stay = match pred_break {
                    None => "",
                    Some(true) => " && !p0",
                    Some(false) => " && p0",
                };
                self.line(format!("pc = {target};"));
                self.open(format!("if (!(loop_n[(loop_depth - 1) & 3] < {count}{stay})) {{"));
                self.line("loop_depth--;");
                self.line("aL = loop_al[loop_depth & 3];");
                self.line(format!("pc = {next};"));
                self.close();
            }
            _ => {
                if last {
                    self.ir = None;
                    self.line(format!("pc = {next};"));
                }
            }
        }
        false
    }

    // -- module --------------------------------------------------------------------------------

    fn define_helper(&self, name: &str) -> String {
        let (f1, f2, f3, f4) = (self.ty(1), self.ty(2), self.ty(3), self.ty(4));
        let wgsl = self.t == Target::Wgsl;
        let hlsl = self.t == Target::Hlsl;
        let uint = if wgsl { "u32" } else { "uint" };
        let func = |ret: &str, params: &[(&str, &str)], body: &[String]| {
            let list: Vec<String> = params
                .iter()
                .map(|(ty, p)| if wgsl { format!("{p}: {ty}") } else { format!("{ty} {p}") })
                .collect();
            let list = list.join(", ");
            let head = if wgsl {
                format!("fn xe_{name}({list}) -> {ret} {{\n")
            } else {
                format!("{ret} xe_{name}({list}) {{\n")
            };
            body.iter().fold(head, |h, l| h + "    " + l + "\n") + "}\n"
        };
        let ret = |e: String| format!("return {e};");
        let local = |ty: &str, n: &str, e: String| {
            if wgsl {
                format!("let {n} = {e};")
            } else {
                format!("{ty} {n} = {e};")
            }
        };
        let width = |n: usize| name.ends_with(char::from(b'0' + n as u8));
        match name {
            "mul1" => func(&f1, &[(&f1, "a"), (&f1, "b")], &[ret(self.pick("a == 0.0 || b == 0.0", "0.0", "a * b"))]),
            "mul2" | "mul3" | "mul4" => {
                let n = (2..5).find(|&n| width(n)).unwrap_or(4);
                let ty = self.ty(n);
                let zero = if hlsl { "0.0".into() } else { self.splat("0.0", n) };
                let cond = self.compare("==", "min(abs(a), abs(b))", &zero, n);
                func(&ty, &[(&ty, "a"), (&ty, "b")], &[ret(self.select_n(&cond, &zero, "a * b", n))])
            }
            "dp2" | "dp3" | "dp4" => {
                let n = (2..5).find(|&n| width(n)).unwrap_or(4);
                let ty = self.ty(n);
                let sum: Vec<String> = (0..n).map(|i| format!("p.{}", COMPS[i])).collect();
                func(
                    &f1,
                    &[(&ty, "a"), (&ty, "b")],
                    &[local(&ty, "p", format!("xe_mul{n}(a, b)")), ret(sum.join(" + "))],
                )
            }
            "mulprev2" => {
                let bad = format!("ps == -{FLT_MAX} || abs(ps) > {FLT_MAX} || abs(b) > {FLT_MAX} || !(b > 0.0)");
                let arg = "prev";
                let value = self.pick(&bad.replace("ps", arg), &format!("-{FLT_MAX}"), &format!("xe_mul1(a, {arg})"));
                func(&f1, &[(&f1, "a"), (&f1, "b"), (&f1, arg)], &[ret(value)])
            }
            "logc" => func(&f1, &[(&f1, "x")], &[ret(self.pick("x == 0.0", &format!("-{FLT_MAX}"), "log2(x)"))]),
            "rcpc" => func(&f1, &[(&f1, "x")], &[ret(self.pick("x == 0.0", FLT_MAX, "1.0 / x"))]),
            "rcpf" => func(&f1, &[(&f1, "x")], &[ret(self.pick("x == 0.0", "0.0", "1.0 / x"))]),
            "rsqc" | "rsqf" => {
                let inv = if hlsl { "rsqrt(x)" } else if wgsl { "inverseSqrt(x)" } else { "inversesqrt(x)" };
                let at_zero = if name == "rsqc" { FLT_MAX } else { "0.0" };
                func(&f1, &[(&f1, "x")], &[ret(self.pick("x == 0.0", at_zero, inv))])
            }
            "cube" => {
                let body = [
                    local(&f3, "a", "abs(d)".into()),
                    "if (a.z >= a.x && a.z >= a.y) {".into(),
                    format!("    return {f4}(-d.y, {}, 2.0 * d.z, {});",
                        self.pick("d.z < 0.0", "-d.x", "d.x"), self.pick("d.z < 0.0", "5.0", "4.0")),
                    "}".into(),
                    "if (a.y >= a.x) {".into(),
                    format!("    return {f4}({}, d.x, 2.0 * d.y, {});",
                        self.pick("d.y < 0.0", "-d.z", "d.z"), self.pick("d.y < 0.0", "3.0", "2.0")),
                    "}".into(),
                    format!("return {f4}(-d.y, {}, 2.0 * d.x, {});",
                        self.pick("d.x < 0.0", "d.z", "-d.z"), self.pick("d.x < 0.0", "1.0", "0.0")),
                ];
                func(&f4, &[(&f3, "d")], &body)
            }
            "cube_dir" => {
                let mut body = vec![local(&f1, "s", "2.0 * p.x - 3.0".into()), local(&f1, "t", "2.0 * p.y - 3.0".into())];
                for (limit, dir) in [
                    (0.5, "1.0, -t, -s"), (1.5, "-1.0, -t, s"), (2.5, "s, 1.0, t"),
                    (3.5, "s, -1.0, -t"), (4.5, "s, -t, 1.0"),
                ] {
                    body.push(format!("if (p.z < {limit:?}) {{ return {f3}({dir}); }}"));
                }
                body.push(format!("return {f3}(-s, -t, -1.0);"));
                func(&f3, &[(&f3, "p")], &body)
            }
            "lod2" | "lod3" => {
                let ty = if name == "lod2" { &f2 } else { &f3 };
                let (dx, dy) = if wgsl { ("dpdx", "dpdy") } else if hlsl { ("ddx", "ddy") } else { ("dFdx", "dFdy") };
                func(&f1, &[(ty, "p")], &[
                    local(ty, "x", format!("{dx}(p)")),
                    local(ty, "y", format!("{dy}(p)")),
                    ret("0.5 * log2(max(dot(x, x), dot(y, y)))".into()),
                ])
            }
            "size2" => "float2 xe_size2(Texture2D t) {\n    uint w, h;\n    t.GetDimensions(w, h);\n    return float2(w, h);\n}\n".into(),
            "size3" => "float3 xe_size3(Texture3D t) {\n    uint w, h, d;\n    t.GetDimensions(w, h, d);\n    return float3(w, h, d);\n}\n".into(),
            _ => {
                // Packed vertex formats: bit widths from the least significant field up.
                let widths: [u32; 3] = if name.starts_with("unpack_10") { [11, 11, 10] } else { [10, 11, 11] };
                let signed = name.ends_with('s');
                let mut at = 0;
                let parts: Vec<String> = widths
                    .iter()
                    .map(|&w| {
                        let shift = at;
                        at += w;
                        let max = if signed { (1u32 << (w - 1)) - 1 } else { (1u32 << w) - 1 };
                        if signed {
                            let up = 32 - shift - w;
                            let int = if wgsl { "i32" } else { "int" };
                            let cast = if wgsl { "bitcast<i32>" } else { "int" };
                            let _ = int;
                            format!("max({f1}({cast}(v << {up}u) >> {}{}) / {max}.0, -1.0)", 32 - w, if wgsl { "u" } else { "" })
                        } else {
                            format!("{f1}((v >> {shift}u) & {max}u) / {max}.0")
                        }
                    })
                    .collect();
                func(&f4, &[(uint, "v")], &[ret(format!("{f4}({}, 1.0)", parts.join(", ")))])
            }
        }
    }

    fn global(&self, ty: &str, name: &str, init: &str) -> String {
        match self.t {
            Target::Wgsl => format!("var<private> {name}: {ty};\n"),
            Target::Hlsl => format!("static {ty} {name} = {init};\n"),
            _ => format!("{ty} {name} = {init};\n"),
        }
    }

    fn globals(&self) -> String {
        let wgsl = self.t == Target::Wgsl;
        let f4 = self.ty(4);
        let zero = if self.t == Target::Hlsl { "0.0".to_string() } else { self.splat("0.0", 4) };
        let mut out = String::new();
        for i in &self.used_defs {
            let v = self.program.defs.floats[i].map(literal).join(", ");
            out += &match self.t {
                Target::Wgsl => format!("const c{i} = vec4f({v});\n"),
                Target::Hlsl => format!("static const float4 c{i} = float4({v});\n"),
                _ => format!("const vec4 c{i} = vec4({v});\n"),
            };
        }
        let array = |ty: &str, name: &str, n: usize| match self.t {
            Target::Wgsl => format!("var<private> {name}: array<{ty}, {n}>;\n"),
            Target::Hlsl => format!("static {ty} {name}[{n}];\n"),
            _ => format!("{ty} {name}[{n}];\n"),
        };
        if self.array {
            out += &array(&f4, "r", 64);
        } else {
            for i in 0..self.info.gpr_allocated {
                out += &self.global(&f4, &format!("r{i}"), &zero);
            }
        }
        for &e in &self.exports {
            out += &self.global(&f4, &disasm::export_name(e, self.program.stage), &zero);
        }
        let int = if wgsl { "i32" } else { "int" };
        for (used, ty, name, init) in [
            (self.uses_ps, self.ty(1).as_str(), "ps", "0.0"),
            (self.uses_p0, "bool", "p0", "false"),
            (self.uses_a0, int, "a0", "0"),
            (self.uses_al || self.dispatch, int, "aL", "0"),
            (self.uses_lod, self.ty(1).as_str(), "xe_lod", "0.0"),
        ] {
            if used {
                out += &self.global(ty, name, init);
            }
        }
        if self.uses_grad {
            let zero3 = if self.t == Target::Hlsl { "0.0".to_string() } else { self.splat("0.0", 3) };
            out += &self.global(&self.ty(3), "xe_grad_h", &zero3);
            out += &self.global(&self.ty(3), "xe_grad_v", &zero3);
        }
        if self.dispatch {
            for name in ["calls", "loop_n", "loop_al"] {
                out += &array(int, name, 4);
            }
            out += &self.global(int, "call_depth", "0");
            out += &self.global(int, "loop_depth", "0");
        }
        if self.opt.instrument {
            out += "vec2 xe_cost = vec2(0.0);\n";
        }
        out
    }

    fn resources(&self) -> String {
        let mut out = String::new();
        let stage = if self.program.stage == Stage::Vertex { "Vertex" } else { "Pixel" };
        // Both stages can share one pipeline layout: nothing overlaps between them.
        let (base, tex_group) = if self.program.stage == Stage::Vertex { (0, 3) } else { (3, 1) };
        let blocks = [
            (!self.constants.is_empty(), "Constants", 0, &[("vec4", "vec4f", "float4", "c", 256)][..]),
            (
                self.uses_bools || self.uses_loops,
                "Flow",
                1,
                &[("uvec4", "vec4u", "uint4", "b", 2), ("ivec4", "vec4i", "int4", "i", 32)][..],
            ),
        ];
        for (used, name, n, members) in blocks {
            if !used {
                continue;
            }
            let binding = base + n;
            match self.t {
                Target::Wgsl => {
                    for (k, (_, ty, _, name, len)) in members.iter().enumerate() {
                        let _ = writeln!(
                            out,
                            "@group(0) @binding({}) var<uniform> {name}: array<{ty}, {len}>;",
                            base + n + k
                        );
                    }
                }
                Target::Hlsl => {
                    let _ = writeln!(out, "cbuffer Xe{stage}{name} : register(b{n}) {{");
                    for (_, _, ty, name, len) in members {
                        let _ = writeln!(out, "    {ty} {name}[{len}];");
                    }
                    out += "};\n";
                }
                t => {
                    let layout = if t == Target::Glsl450 {
                        format!("layout(std140, set = 0, binding = {binding})")
                    } else {
                        "layout(std140)".into()
                    };
                    let _ = writeln!(out, "{layout} uniform Xe{stage}{name} {{");
                    for (ty, _, _, name, len) in members {
                        let _ = writeln!(out, "    {ty} {name}[{len}];");
                    }
                    out += "};\n";
                }
            }
        }
        for (k, tex) in self.textures.iter().enumerate() {
            let (name, dim) = (&tex.name, &tex.dim);
            let lower = dim.to_ascii_lowercase();
            out += &match self.t {
                Target::Wgsl => format!(
                    "@group({tex_group}) @binding({}) var {name}: texture_{lower}<f32>;\n\
                     @group({tex_group}) @binding({}) var {name}_s: sampler;\n",
                    2 * k,
                    2 * k + 1
                ),
                Target::Hlsl => format!(
                    "Texture{dim} {name} : register(t{k});\nSamplerState {name}_s : register(s{k});\n"
                ),
                Target::Glsl450 => format!(
                    "layout(set = {tex_group}, binding = {}) uniform texture{dim} {name};\n\
                     layout(set = {tex_group}, binding = {}) uniform sampler {name}_s;\n",
                    2 * k,
                    2 * k + 1
                ),
                Target::Glsl => format!("uniform sampler{dim} {name};\n"),
            };
        }
        if self.uses_memory() {
            out += match self.t {
                Target::Wgsl => "@group(2) @binding(0) var<storage, read_write> xe_memory: array<vec4f>;\n",
                Target::Hlsl => "RWStructuredBuffer<float4> xe_memory : register(u7);\n",
                _ => "layout(std430, set = 2, binding = 0) buffer XeMemory { vec4 xe_memory[]; };\n",
            };
        }
        if self.opt.instrument && self.program.stage == Stage::Pixel {
            out += "uniform vec4 xe_view;\n";
        }
        out
    }

    fn uses_memory(&self) -> bool {
        self.t != Target::Glsl && self.exports.iter().any(|&e| (EXPORT_DATA0..EXPORT_DATA0 + 5).contains(&e))
    }

    fn interpolators(&self) -> Vec<u8> {
        if self.program.stage == Stage::Vertex {
            return self.exports.iter().copied().filter(|&e| e < 16).collect();
        }
        self.info.inputs.iter().map(|&(r, _)| r).filter(|&r| r < 16).collect()
    }

    fn colors(&self) -> Vec<u8> {
        let pixel = self.program.stage == Stage::Pixel;
        self.exports.iter().copied().filter(|&e| pixel && e < 4).collect()
    }

    fn has(&self, export: u8) -> bool {
        self.exports.contains(&export)
    }

    fn entry(&self) -> String {
        let vertex = self.program.stage == Stage::Vertex;
        let inter = self.interpolators();
        let colors = self.colors();
        let depth = !vertex && self.has(EXPORT_DEPTH);
        // The vertex index arrives in r0.x.
        let index_used =
            vertex && self.info.inputs.iter().any(|&(r, m)| r == 0 && m & 1 != 0) && self.reads_index();
        let mut out = String::new();
        match self.t {
            Target::Glsl | Target::Glsl450 => {
                out += "void main() {\n";
                if index_used {
                    let id = if self.t == Target::Glsl { "gl_VertexID" } else { "gl_VertexIndex" };
                    let _ = writeln!(out, "    {}.x = float({id});", self.reg(0, false));
                }
                if !vertex {
                    for i in &inter {
                        let _ = writeln!(out, "    {} = v{i};", self.reg(*i, false));
                    }
                }
                out += "    xe_shader();\n";
                if vertex {
                    for i in &inter {
                        let _ = writeln!(out, "    v{i} = o{i};");
                    }
                    out += if self.has(EXPORT_POSITION) {
                        "    gl_Position = oPos;\n"
                    } else {
                        "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
                    };
                    if self.has(EXPORT_POINT) {
                        out += "    gl_PointSize = oPts.x;\n";
                    }
                    if self.opt.instrument {
                        out += "    xe_stats = xe_cost;\n";
                    }
                } else {
                    for i in &colors {
                        let _ = writeln!(out, "    color{i} = oC{i};");
                    }
                    if depth {
                        out += "    gl_FragDepth = oDepth.x;\n";
                    }
                    if self.opt.instrument && colors.contains(&0) {
                        out += "    if (xe_view.x > 0.5) {\n        \
                                float t = xe_view.x < 1.5 ? xe_cost.x / xe_view.y : xe_cost.y / xe_view.z;\n        \
                                color0 = vec4(xe_heat(clamp(t, 0.0, 1.0)), 1.0);\n    }\n";
                    }
                }
                out += "}\n";
            }
            Target::Hlsl => {
                let sem = |i: &u8| format!("    float4 v{i} : TEXCOORD{i};\n");
                if vertex {
                    out += "struct Input {\n";
                    for a in &self.attributes {
                        let _ = writeln!(
                            out,
                            "    {} {} : ATTRIBUTE{};",
                            input_type(a, self.t),
                            a.name,
                            a.location
                        );
                    }
                    if index_used {
                        out += "    uint index : SV_VertexID;\n";
                    }
                    if self.attributes.is_empty() && !index_used {
                        out += "    uint index : SV_VertexID;\n";
                    }
                    out += "};\nstruct Output {\n    float4 position : SV_Position;\n";
                    inter.iter().for_each(|i| out += &sem(i));
                    out += "};\nOutput main(Input input) {\n";
                    for a in &self.attributes {
                        let _ = writeln!(out, "    {0} = input.{0};", a.name);
                    }
                    if index_used {
                        let _ = writeln!(out, "    {}.x = float(input.index);", self.reg(0, false));
                    }
                    out += "    xe_shader();\n    Output output;\n";
                    out += if self.has(EXPORT_POSITION) {
                        "    output.position = oPos;\n"
                    } else {
                        "    output.position = float4(0.0, 0.0, 0.0, 1.0);\n"
                    };
                    for i in &inter {
                        let _ = writeln!(out, "    output.v{i} = o{i};");
                    }
                    out += "    return output;\n}\n";
                } else {
                    out += "struct Input {\n    float4 position : SV_Position;\n";
                    inter.iter().for_each(|i| out += &sem(i));
                    out += "};\n";
                    let returns = !colors.is_empty() || depth;
                    if returns {
                        out += "struct Output {\n";
                        for i in &colors {
                            let _ = writeln!(out, "    float4 color{i} : SV_Target{i};");
                        }
                        if depth {
                            out += "    float depth : SV_Depth;\n";
                        }
                        out += "};\n";
                    }
                    let _ = writeln!(out, "{} main(Input input) {{", if returns { "Output" } else { "void" });
                    for i in &inter {
                        let _ = writeln!(out, "    {} = input.v{i};", self.reg(*i, false));
                    }
                    out += "    xe_shader();\n";
                    if returns {
                        out += "    Output output;\n";
                        for i in &colors {
                            let _ = writeln!(out, "    output.color{i} = oC{i};");
                        }
                        if depth {
                            out += "    output.depth = oDepth.x;\n";
                        }
                        out += "    return output;\n";
                    }
                    out += "}\n";
                }
            }
            Target::Wgsl => {
                let mut params = Vec::new();
                let mut fields = Vec::new();
                if vertex {
                    fields.push("@builtin(position) position: vec4f".to_string());
                    fields.extend(inter.iter().map(|i| format!("@location({i}) v{i}: vec4f")));
                    for a in &self.attributes {
                        params.push(format!(
                            "@location({}) in_{}: {}",
                            a.location,
                            a.name,
                            input_type(a, self.t)
                        ));
                    }
                    if index_used {
                        params.push("@builtin(vertex_index) index: u32".into());
                    }
                } else {
                    params.extend(inter.iter().map(|i| format!("@location({i}) v{i}: vec4f")));
                    fields.extend(colors.iter().map(|i| format!("@location({i}) color{i}: vec4f")));
                    if depth {
                        fields.push("@builtin(frag_depth) depth: f32".into());
                    }
                }
                if !fields.is_empty() {
                    out += "struct Output {\n";
                    for f in &fields {
                        let _ = writeln!(out, "    {f},");
                    }
                    out += "}\n";
                }
                out += if vertex { "@vertex\n" } else { "@fragment\n" };
                let arrow = if fields.is_empty() { "" } else { " -> Output" };
                let _ = writeln!(out, "fn main({}){arrow} {{", params.join(", "));
                if vertex {
                    for a in &self.attributes {
                        let _ = writeln!(out, "    {0} = in_{0};", a.name);
                    }
                    if index_used {
                        let _ = writeln!(out, "    {}.x = f32(index);", self.reg(0, false));
                    }
                } else {
                    for i in &inter {
                        let _ = writeln!(out, "    {} = v{i};", self.reg(*i, false));
                    }
                }
                out += "    xe_shader();\n";
                if !fields.is_empty() {
                    out += "    var output: Output;\n";
                    if vertex {
                        out += if self.has(EXPORT_POSITION) {
                            "    output.position = oPos;\n"
                        } else {
                            "    output.position = vec4f(0.0, 0.0, 0.0, 1.0);\n"
                        };
                        for i in &inter {
                            let _ = writeln!(out, "    output.v{i} = o{i};");
                        }
                    }
                    for i in &colors {
                        let _ = writeln!(out, "    output.color{i} = oC{i};");
                    }
                    if depth {
                        out += "    output.depth = oDepth.x;\n";
                    }
                    out += "    return output;\n";
                }
                out += "}\n";
            }
        }
        out
    }

    /// Whether anything but a vertex fetch reads the vertex index in r0.x.
    fn reads_index(&self) -> bool {
        self.program.instrs().any(|(i, instr)| {
            !matches!(instr, Instr::Vertex(_))
                && crate::analysis::access(instr).reads.mask(0) & 1 != 0
                && !self.info.deps.iter().any(|d| d.to == i && d.reg == 0 && d.mask & 1 != 0)
        })
    }

    /// Declarations of stage inputs and outputs that are global in the target language.
    fn io(&self) -> String {
        let mut out = String::new();
        let vertex = self.program.stage == Stage::Vertex;
        let inter = self.interpolators();
        if self.t == Target::Wgsl || self.t == Target::Hlsl {
            for a in &self.attributes {
                let ty = input_type(a, self.t);
                out += &if self.t == Target::Wgsl {
                    format!("var<private> {}: {ty};\n", a.name)
                } else {
                    format!("static {ty} {};\n", a.name)
                };
            }
            return out;
        }
        let es = self.t == Target::Glsl;
        for a in &self.attributes {
            let _ =
                writeln!(out, "layout(location = {}) in {} {};", a.location, input_type(a, self.t), a.name);
        }
        let way = if vertex { "out" } else { "in" };
        for i in &inter {
            let layout = if es { String::new() } else { format!("layout(location = {i}) ") };
            let _ = writeln!(out, "{layout}{way} vec4 v{i};");
        }
        if vertex && self.opt.instrument {
            out += "out vec2 xe_stats;\n";
        }
        for i in self.colors() {
            let _ = writeln!(out, "layout(location = {i}) out vec4 color{i};");
        }
        out
    }

    fn finish(mut self) -> Output {
        let stage = if self.program.stage == Stage::Vertex { "vertex" } else { "pixel" };
        let mut code = match self.t {
            Target::Wgsl => {
                // Predicated fetches are legal on the Xbox 360; WGSL rejects them by default.
                String::from("diagnostic(off, derivative_uniformity);\n\n")
            }
            Target::Glsl => String::from(
                "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler3D;\n",
            ),
            Target::Glsl450 => String::from("#version 450\n"),
            Target::Hlsl => String::new(),
        };
        let _ = writeln!(
            code,
            "// Xenos {stage} shader, {} instructions",
            self.info.counts.alu + self.info.counts.vfetch + self.info.counts.tfetch
        );
        for part in [self.resources(), self.io(), self.globals()] {
            if !part.is_empty() {
                code.push('\n');
                code += &part;
            }
        }
        // BTreeSet order puts `dp#` before the `mul#` it calls, so the callees go first.
        let (mul, rest): (Vec<&String>, Vec<&String>) =
            self.helpers.iter().partition(|h| h.starts_with("mul") && *h != "mulprev2");
        for name in mul.into_iter().chain(rest) {
            code.push('\n');
            code += &self.define_helper(name);
        }
        if self.opt.instrument && self.program.stage == Stage::Pixel {
            code.push('\n');
            code += HEAT;
        }
        code += if self.t == Target::Wgsl { "\nfn xe_shader() {\n" } else { "\nvoid xe_shader() {\n" };
        let mut number = code.lines().count();
        let mut spans: Vec<Span> = Vec::new();
        for line in &self.body {
            number += 1;
            for _ in 0..line.indent {
                code += "    ";
            }
            code += &line.text;
            code.push('\n');
            let Some(ir) = line.ir else { continue };
            match spans.last_mut() {
                Some(s) if s.ir == ir && s.end + 1 == number => s.end = number,
                _ => spans.push(Span { ir, start: number, end: number }),
            }
        }
        code += "}\n\n";
        code += &self.entry();
        let unset: Vec<u8> = self.info.inputs.iter().map(|i| i.0).collect();
        let limit = if self.program.stage == Stage::Pixel { 16 } else { 1 };
        for r in unset.into_iter().filter(|&r| r >= limit) {
            self.ir = None;
            self.warn(format!("r{r} is read before it is written; it starts as zero"));
        }
        Output {
            target: self.t,
            stage: self.program.stage,
            code,
            spans,
            interpolators: self.interpolators(),
            colors: self.colors(),
            writes_depth: self.program.stage == Stage::Pixel && self.has(EXPORT_DEPTH),
            uses_memory: self.uses_memory(),
            constants: self.constants.iter().copied().collect(),
            textures: self.textures.iter().cloned().collect(),
            attributes: self.attributes,
            warnings: self.warnings,
        }
    }
}

const HEAT: &str = "\
vec3 xe_heat(float t) {
    vec3 c = mix(vec3(0.05, 0.08, 0.20), vec3(0.00, 0.55, 0.60), smoothstep(0.0, 0.35, t));
    c = mix(c, vec3(0.95, 0.75, 0.15), smoothstep(0.35, 0.7, t));
    return mix(c, vec3(0.90, 0.15, 0.10), smoothstep(0.7, 1.0, t));
}
";

/// Declared type of a vertex input. WebGPU, Vulkan and Direct3D bind integer formats to integer
/// types; WebGL converts them to float on the way in.
fn input_type(a: &Attribute, t: Target) -> &'static str {
    let float = a.format.ends_with("FLOAT");
    if a.packed {
        return if t == Target::Wgsl { "u32" } else { "uint" };
    }
    if !a.integer || float || t == Target::Glsl {
        return match t {
            Target::Wgsl => "vec4f",
            Target::Hlsl => "float4",
            _ => "vec4",
        };
    }
    match (t, a.signed) {
        (Target::Wgsl, true) => "vec4i",
        (Target::Wgsl, false) => "vec4u",
        (Target::Hlsl, true) => "int4",
        (Target::Hlsl, false) => "uint4",
        (_, true) => "ivec4",
        (_, false) => "uvec4",
    }
}

pub fn transpile(program: &Program, target: Target, options: Options) -> Output {
    let mut gen = Gen {
        program,
        info: analyze(program),
        t: target,
        opt: Options { instrument: options.instrument && target == Target::Glsl, ..options },
        body: Vec::new(),
        indent: 1,
        ir: None,
        helpers: BTreeSet::new(),
        warnings: Vec::new(),
        attributes: Vec::new(),
        textures: BTreeSet::new(),
        constants: BTreeSet::new(),
        used_defs: BTreeSet::new(),
        exports: BTreeSet::new(),
        array: false,
        uses_al: false,
        uses_a0: false,
        uses_ps: false,
        uses_p0: false,
        uses_lod: false,
        uses_grad: false,
        uses_bools: false,
        uses_loops: false,
        dispatch: !is_structured(program),
        loop_depth: 0,
        last_full: None,
    };
    for (_, instr) in program.instrs() {
        gen.uses_p0 |= instr.pred().is_some() || sets_predicate(instr);
        match instr {
            Instr::Alu(alu) => {
                let srcs = (0..3).map(|i| alu.src(i));
                for s in srcs.filter(|s| s.rel != Rel::None) {
                    gen.array |= s.temp;
                    gen.uses_al |= s.rel == Rel::Loop;
                    gen.uses_a0 |= s.rel == Rel::Address;
                }
                let dst_rel = !alu.export && (alu.vdst_rel || alu.sdst_rel);
                gen.array |= dst_rel;
                gen.uses_al |= dst_rel;
                let effect = |e: Option<Effect>| e == Some(Effect::Address);
                gen.uses_a0 |=
                    effect(alu.vector_op().map(|o| o.effect)) || effect(alu.scalar_op().map(|o| o.effect));
                gen.uses_ps |= alu.scalar_op().is_some_and(|o| o.reads_prev) && alu.scalar_active();
            }
            Instr::Vertex(VertexFetch { src_rel, dst_rel, .. })
            | Instr::Texture(TextureFetch { src_rel, dst_rel, .. }) => {
                gen.array |= src_rel | dst_rel;
                gen.uses_al |= src_rel | dst_rel;
            }
            Instr::Unknown { .. } => {}
        }
    }
    gen.uses_p0 |= program.cfs.iter().any(|s| {
        matches!(
            s.cf,
            Cf::Exec(Exec { cond: Cond::Pred(_), .. })
                | Cf::Jump { cond: Cond::Pred(_), .. }
                | Cf::Call { cond: Cond::Pred(_), .. }
                | Cf::LoopEnd { pred_break: Some(_), .. }
        )
    });
    if gen.dispatch {
        gen.dispatched();
    } else {
        gen.structured();
    }
    gen.finish()
}
