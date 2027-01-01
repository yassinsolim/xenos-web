//! Text form of a [`Program`].
//!
//! Anything the text cannot say, such as reserved bits or the fields of an unused operand, follows
//! the instruction as `^` and the bits that differ from the canonical encoding. Assembling the text
//! therefore always gives back the same words.

use crate::asm;
use crate::isa::*;
use crate::program::{Node, NodeKind, Program, Stage};
use serde::Serialize;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LineKind {
    Cf,
    Alu,
    Vfetch,
    Tfetch,
    Raw,
}

/// One node of the listing, ready to show.
#[derive(Clone, Debug, Serialize)]
pub struct Line {
    pub ir: usize,
    pub kind: LineKind,
    /// Control flow index for control flow, 96-bit word index otherwise.
    pub addr: usize,
    pub label: Option<String>,
    pub serialize: bool,
    pub pred: Option<bool>,
    /// The whole instruction, or the vector half of an ALU instruction.
    pub text: String,
    /// The scalar half of an ALU instruction.
    pub scalar: Option<String>,
    pub residue: Option<String>,
    pub hex: String,
}

const LETTERS: [char; 4] = ['x', 'y', 'z', 'w'];

fn swizzle(swz: [u8; 4]) -> String {
    if swz == [0, 1, 2, 3] {
        return String::new();
    }
    let letters = swz.map(|c| LETTERS[usize::from(c)]);
    let used = if swz.iter().all(|&c| c == swz[0]) { 1 } else { 4 };
    format!(".{}", letters[..used].iter().collect::<String>())
}

fn register(src: &Src) -> String {
    let bank = if src.temp { 'r' } else { 'c' };
    match src.rel {
        Rel::None => format!("{bank}{}", src.reg),
        Rel::Loop => format!("{bank}[aL+{}]", src.reg),
        Rel::Address => format!("{bank}[a0+{}]", src.reg),
    }
}

fn decorate(src: &Src, swz: &str) -> String {
    let bar = if src.abs { "|" } else { "" };
    let sign = if src.neg { "-" } else { "" };
    format!("{sign}{bar}{}{swz}{bar}", register(src))
}

pub fn export_name(index: u8, stage: Stage) -> String {
    match (index, stage) {
        (0..=15, Stage::Vertex) => format!("o{index}"),
        (0..=3, Stage::Pixel) => format!("oC{index}"),
        (EXPORT_ADDRESS, _) => "eA".into(),
        (33..=37, _) => format!("eM{}", index - EXPORT_DATA0),
        (EXPORT_DEPTH, Stage::Pixel) => "oDepth".into(),
        (EXPORT_POSITION, Stage::Vertex) => "oPos".into(),
        (EXPORT_POINT, Stage::Vertex) => "oPts".into(),
        _ => format!("export{index}"),
    }
}

/// `mask` letters, then the constant writes of an export.
fn dest(alu: &Alu, scalar: bool, stage: Stage) -> String {
    let (mask, zero, one) = if scalar {
        (alu.scalar_writes(), 0, 0)
    } else {
        (alu.vector_writes(), alu.const0_writes(), alu.const1_writes())
    };
    let (index, rel) = if scalar { (alu.sdst, alu.sdst_rel) } else { (alu.vdst, alu.vdst_rel) };
    let name = if alu.export {
        export_name(alu.vdst, stage)
    } else if rel {
        format!("r[aL+{index}]")
    } else {
        format!("r{index}")
    };
    if mask | zero | one == 0 && (scalar && alu.export || name == "r0") {
        return "_".into();
    }
    if mask == 15 {
        return name;
    }
    let letters: String = (0..4)
        .map(|i| {
            let has = |m: u8| m >> i & 1 == 1;
            if has(mask) {
                LETTERS[i]
            } else if has(one) {
                '1'
            } else if has(zero) {
                '0'
            } else {
                '_'
            }
        })
        .collect();
    format!("{name}.{letters}")
}

fn vector_text(alu: &Alu, op: &VectorOp, stage: Stage) -> String {
    let sat = if alu.vclamp { "_sat" } else { "" };
    let srcs: Vec<Src> = (0..3).filter(|&i| op.reads[i] != 0).map(|i| alu.src(i)).collect();
    let (name, srcs) = match op.name {
        "max" if srcs[0] == srcs[1] => ("mov", &srcs[..1]),
        "maxa" if srcs[0] == srcs[1] => ("mova", &srcs[..1]),
        name => (name, &srcs[..]),
    };
    let mut text = format!("{name}{sat} {}", dest(alu, false, stage));
    for src in srcs {
        let _ = write!(text, ", {}", decorate(src, &swizzle(src.swz)));
    }
    text
}

fn scalar_text(alu: &Alu, op: &ScalarOp, stage: Stage) -> String {
    let sat = if alu.sclamp { "_sat" } else { "" };
    let args = alu.scalar_args();
    let letter = |c: u8| LETTERS[usize::from(c)];
    let (mut name, mut operands) = (op.name, Vec::new());
    match op.args {
        ScalarArgs::None => {}
        ScalarArgs::Ab => {
            let (src, a) = args[0];
            let b = args[1].1;
            let alias = match alu.sop {
                SOP_MAXS => Some("movs"),
                SOP_MAXAS => Some("movas"),
                SOP_MAXASF => Some("movasf"),
                _ => None,
            };
            if let (true, Some(alias)) = (a == b, alias) {
                name = alias;
                operands.push(decorate(&src, &format!(".{}", letter(a))));
            } else {
                operands.push(decorate(&src, &format!(".{}{}", letter(a), letter(b))));
            }
        }
        ScalarArgs::A | ScalarArgs::ConstReg => {
            operands.extend(args.iter().map(|(s, c)| decorate(s, &format!(".{}", letter(*c)))));
        }
    }
    let mut text = format!("{name}{sat} {}", dest(alu, true, stage));
    for operand in operands {
        let _ = write!(text, ", {operand}");
    }
    text
}

fn alu_text(alu: &Alu, stage: Stage) -> (String, Option<String>) {
    let (Some(vop), Some(sop)) = (alu.vector_op(), alu.scalar_op()) else {
        return ("nop".into(), None);
    };
    let scalar = alu.scalar_active().then(|| scalar_text(alu, sop, stage));
    let vector = alu.vector_active()
        || alu.const0_writes() | alu.const1_writes() != 0
        || alu.export && scalar.is_none();
    match (vector, scalar) {
        (true, scalar) => (vector_text(alu, vop, stage), scalar),
        // A lone scalar operation goes in `scalar` too, so callers can tell the pipes apart.
        (false, Some(scalar)) => (String::new(), Some(scalar)),
        (false, None) => ("nop".into(), None),
    }
}

fn fetch_dest(reg: u8, rel: bool, swz: u16) -> String {
    let name = if rel { format!("r[aL+{reg}]") } else { format!("r{reg}") };
    if swz == 0o3210 {
        return name;
    }
    let letters: String = (0..4).map(|i| b"xyzw01?_"[usize::from(swz >> (3 * i) & 7)] as char).collect();
    format!("{name}.{letters}")
}

fn fetch_src(reg: u8, rel: bool) -> String {
    if rel {
        format!("r[aL+{reg}]")
    } else {
        format!("r{reg}")
    }
}

fn vertex_text(f: &VertexFetch) -> String {
    let dst = fetch_dest(f.dst, f.dst_rel, f.dst_swz);
    let mut text = if f.mini {
        format!("vfetch_mini {dst}")
    } else {
        let src = fetch_src(f.src, f.src_rel);
        format!("vfetch_full {dst}, {src}.{}, vf{}", LETTERS[usize::from(f.src_swz)], f.slot)
    };
    match f.format_info() {
        Some((name, ..)) => {
            let _ = write!(text, ", DataFormat={name}");
        }
        None => {
            let _ = write!(text, ", DataFormat={}", f.format);
        }
    }
    if !f.mini {
        let _ = write!(text, ", Stride={}", f.stride);
    }
    if f.offset != 0 {
        let _ = write!(text, ", Offset={}", f.offset);
    }
    for (set, name) in [
        (f.signed, "Signed"),
        (f.integer, "Integer"),
        (f.signed_rf, "SignedRF"),
        (f.index_rounded, "RoundIndex"),
    ] {
        if set {
            let _ = write!(text, ", {name}=true");
        }
    }
    if f.exp_adjust != 0 {
        let _ = write!(text, ", ExpAdjust={}", f.exp_adjust);
    }
    if f.prefetch != 0 {
        let _ = write!(text, ", PrefetchCount={}", f.prefetch + 1);
    }
    text
}

pub const FILTERS: [&str; 4] = ["point", "linear", "basemap", "keep"];
pub const ANISO: [&str; 8] =
    ["disabled", "max1to1", "max2to1", "max4to1", "max8to1", "max16to1", "6", "keep"];

fn texture_text(f: &TextureFetch) -> String {
    let d = TextureFetch::DEFAULT;
    let mut text = f.op_name().unwrap_or("").to_string();
    if f.op < TEX_SET_LOD {
        text += DIM_NAMES[usize::from(f.dim)];
    }
    text.push(' ');
    if f.has_dest() {
        text += &fetch_dest(f.dst, f.dst_rel, f.dst_swz);
        text += ", ";
    }
    let comps: [u8; 3] = std::array::from_fn(|i| f.src_swz >> (2 * i) & 3);
    let shown = (f.src_components()..=3).find(|&n| (n..3).all(|i| comps[i] == i as u8)).unwrap_or(3);
    let letters: String = comps[..shown].iter().map(|&c| LETTERS[usize::from(c)]).collect();
    let _ = write!(text, "{}.{letters}", fetch_src(f.src, f.src_rel));
    if f.has_dest() {
        let _ = write!(text, ", tf{}", f.slot);
    }
    for (value, default, name) in [
        (f.mag, d.mag, "MagFilter"),
        (f.min, d.min, "MinFilter"),
        (f.mip, d.mip, "MipFilter"),
        (f.vol_mag, d.vol_mag, "VolMagFilter"),
        (f.vol_min, d.vol_min, "VolMinFilter"),
    ] {
        if value != default {
            let _ = write!(text, ", {name}={}", FILTERS[usize::from(value)]);
        }
    }
    if f.aniso != d.aniso {
        let _ = write!(text, ", AnisoFilter={}", ANISO[usize::from(f.aniso)]);
    }
    if f.arbitrary != d.arbitrary {
        let _ = write!(text, ", ArbitraryFilter={}", f.arbitrary);
    }
    for (value, default, name) in [
        (f.unnormalized, d.unnormalized, "UnnormalizedTextureCoords"),
        (f.valid_only, d.valid_only, "FetchValidOnly"),
        (f.computed_lod, d.computed_lod, "UseComputedLOD"),
        (f.register_lod, d.register_lod, "UseRegisterLOD"),
        (f.register_gradients, d.register_gradients, "UseRegisterGradients"),
    ] {
        if value != default {
            let _ = write!(text, ", {name}={value}");
        }
    }
    if !f.sample_center {
        text += ", SampleLocation=centroid";
    }
    if f.lod_bias != 0 {
        let _ = write!(text, ", LODBias={}", f32::from(f.lod_bias) / 16.0);
    }
    for (value, name) in f.offset.iter().zip(["OffsetX", "OffsetY", "OffsetZ"]) {
        if *value != 0 {
            let _ = write!(text, ", {name}={}", f32::from(*value) / 2.0);
        }
    }
    text
}

fn cond_branch(name: &str, target: u16, cond: Cond) -> String {
    match cond {
        Cond::Always => format!("{name} L{target}"),
        Cond::Pred(value) => format!("({}p0) {name} L{target}", if value { "" } else { "!" }),
        Cond::Bool(index, value) => {
            format!("c{name} {}b{index}, L{target}", if value { "" } else { "!" })
        }
    }
}

fn cf_text(cf: &Cf, stage: Stage, fixed: bool) -> String {
    match *cf {
        Cf::Nop => "cnop".into(),
        Cf::Exec(e) => {
            let end = if e.end { "e" } else { "" };
            let mut text = match e.cond {
                Cond::Always => format!("exec{end}"),
                Cond::Pred(value) => format!("({}p0) exec{end}", if value { "" } else { "!" }),
                Cond::Bool(index, value) => {
                    format!("cexec{end} {}b{index}", if value { "" } else { "!" })
                }
            };
            let mut attrs = Vec::new();
            if fixed {
                attrs.push(format!("Addr={}", e.addr));
            }
            if !e.clean {
                attrs.push("PredicateClean=false".into());
            }
            if e.yields {
                attrs.push("Yield=true".into());
            }
            if e.vc != 0 {
                attrs.push(format!("VertexCache={}", e.vc));
            }
            if !attrs.is_empty() {
                text += if matches!(e.cond, Cond::Bool(..)) { ", " } else { " " };
                text += &attrs.join(", ");
            }
            text
        }
        Cf::LoopStart { target, repeat, id } => {
            format!("loop i{id}, L{target}{}", if repeat { ", Repeat=true" } else { "" })
        }
        Cf::LoopEnd { target, id, pred_break } => {
            let pred = match pred_break {
                None => "",
                Some(true) => "(p0) ",
                Some(false) => "(!p0) ",
            };
            format!("{pred}endloop i{id}, L{target}")
        }
        Cf::Call { target, cond } => cond_branch("call", target, cond),
        Cf::Return => "ret".into(),
        Cf::Jump { target, cond } => cond_branch("jmp", target, cond),
        Cf::Alloc { kind, size, unserialized } => {
            let mut text = String::from("alloc ");
            text += match (kind, stage) {
                (AllocKind::None, _) => "none",
                (AllocKind::Position, _) => "position",
                (AllocKind::Params, Stage::Vertex) => "interpolators",
                (AllocKind::Params, Stage::Pixel) => "colors",
                (AllocKind::Memory, _) => "export",
            };
            if size != 0 {
                let _ = write!(text, ", Size={size}");
            }
            if unserialized {
                text += ", Unserialized=true";
            }
            text
        }
        Cf::VsFetchDone => "vfetch_done".into(),
    }
}

/// The encoding `cf_text` stands for.
fn cf_canonical(cf: &Cf) -> u64 {
    match *cf {
        Cf::Exec(mut e) => {
            e.seq &= (1u16 << (2 * e.count)) - 1;
            Cf::Exec(e).encode()
        }
        cf => cf.encode(),
    }
}

fn pred_prefix(pred: Option<bool>) -> &'static str {
    match pred {
        None => "",
        Some(true) => "(p0) ",
        Some(false) => "(!p0) ",
    }
}

fn raw_text([a, b, c]: Words, fetch: bool) -> String {
    let name = if fetch { "raw_fetch" } else { "raw_alu" };
    format!("{name} 0x{a:08X}, 0x{b:08X}, 0x{c:08X}")
}

fn instr_line(ir: usize, slot: usize, serialize: bool, instr: &Instr, program: &Program) -> Line {
    let words = program.words[slot];
    let (kind, text, scalar) = match instr {
        Instr::Alu(alu) => {
            let (vector, scalar) = alu_text(alu, program.stage);
            (LineKind::Alu, vector, scalar)
        }
        Instr::Vertex(f) => (LineKind::Vfetch, vertex_text(f), None),
        Instr::Texture(f) => (LineKind::Tfetch, texture_text(f), None),
        Instr::Unknown { fetch } => (LineKind::Raw, raw_text(words, *fetch), None),
    };
    let mut line = Line {
        ir,
        kind,
        addr: slot,
        label: None,
        serialize,
        pred: instr.pred(),
        text,
        scalar,
        residue: None,
        hex: format!("{:08X} {:08X} {:08X}", words[0], words[1], words[2]),
    };
    match asm::assemble_instr(&line.to_source(" ")) {
        Ok(canonical) if canonical == words => {}
        Ok(canonical) => {
            let [a, b, c]: Words = std::array::from_fn(|i| canonical[i] ^ words[i]);
            line.residue = Some(format!("^{a:08X}:{b:08X}:{c:08X}"));
        }
        // Pairs that no assembler accepts, such as `mad` with `mulsc`, which fight over source 3.
        Err(_) => {
            line.kind = LineKind::Raw;
            line.text = raw_text(words, matches!(instr, Instr::Vertex(_) | Instr::Texture(_)));
            (line.pred, line.scalar) = (None, None);
        }
    }
    line
}

impl Line {
    /// Source text of the instruction. `joint` goes before the `+` of a co-issued scalar half.
    pub fn to_source(&self, joint: &str) -> String {
        let mut text = match self.kind {
            LineKind::Cf => String::new(),
            _ => pred_prefix(self.pred).to_string(),
        };
        text += &self.text;
        if let Some(scalar) = &self.scalar {
            if !self.text.is_empty() {
                text += joint;
                text += "+ ";
            }
            text += scalar;
        }
        if let Some(residue) = &self.residue {
            text.push(' ');
            text += residue;
        }
        text
    }
}

fn lines_with(program: &Program, fixed: bool) -> Vec<Line> {
    let mut targets = vec![false; program.cfs.len() + 1];
    for slot in &program.cfs {
        if let Cf::LoopStart { target, .. }
        | Cf::LoopEnd { target, .. }
        | Cf::Call { target, .. }
        | Cf::Jump { target, .. } = slot.cf
        {
            targets[usize::from(target)] = true;
        }
    }
    let node_line = |(ir, node): (usize, &Node)| match &node.kind {
        NodeKind::Cf => {
            let slot = program.cfs[node.cf];
            let extra = slot.raw ^ cf_canonical(&slot.cf);
            Line {
                ir,
                kind: LineKind::Cf,
                addr: node.cf,
                label: targets[node.cf].then(|| format!("L{}", node.cf)),
                serialize: false,
                pred: None,
                text: cf_text(&slot.cf, program.stage, fixed),
                scalar: None,
                residue: (extra != 0).then(|| format!("^{extra:012X}")),
                hex: format!("{:04X} {:08X}", slot.raw >> 32, slot.raw as u32),
            }
        }
        NodeKind::Instr { slot, serialize, instr } => instr_line(ir, *slot, *serialize, instr, program),
    };
    program.nodes.iter().enumerate().map(node_line).collect()
}

/// The listing as structured lines.
pub fn lines(program: &Program) -> Vec<Line> {
    lines_with(program, false)
}

fn defs_text(program: &Program) -> String {
    let mut out = String::new();
    for (i, v) in &program.defs.floats {
        let _ = writeln!(out, "def c{i}, {:?}, {:?}, {:?}, {:?}", v[0], v[1], v[2], v[3]);
    }
    for (i, v) in &program.defs.loops {
        let _ = writeln!(out, "defi i{i}, {}, {}, {}", v[0], v[1], v[2]);
    }
    for (i, v) in &program.defs.bools {
        let _ = writeln!(out, "defb b{i}, {v}");
    }
    out
}

fn render(program: &Program, fixed: bool) -> String {
    let mut out = String::from(match program.stage {
        Stage::Vertex => "xvs_3_0\n",
        Stage::Pixel => "xps_3_0\n",
    });
    out += &defs_text(program);
    let mut all = lines_with(program, fixed);
    if !fixed {
        // The second half of the last control flow word is padding the assembler adds by itself.
        let last = program.cfs.len() - 1;
        let is_last = |l: &Line| l.kind == LineKind::Cf && l.addr == last;
        if program.cfs[last].raw == 0 && all.last().is_some_and(|l| is_last(l) && l.label.is_none()) {
            all.pop();
        }
    }
    let mut covered = vec![false; program.words.len()];
    covered[..program.cfs.len() / 2].fill(true);
    for line in &all {
        if let Some(label) = &line.label {
            let _ = writeln!(out, "{label}:");
        }
        if line.kind == LineKind::Cf {
            let _ = writeln!(out, "    {}", line.to_source(""));
        } else {
            covered[line.addr] = true;
            if line.serialize {
                out += "        serialize\n";
            }
            let _ = writeln!(out, "        {}", line.to_source("\n      "));
        }
    }
    let end = program.cfs.len();
    let labelled_end = program.cfs.iter().any(|s| {
        matches!(s.cf, Cf::LoopStart { target, .. } | Cf::LoopEnd { target, .. }
            | Cf::Call { target, .. } | Cf::Jump { target, .. } if usize::from(target) == end)
    });
    if labelled_end {
        let _ = writeln!(out, "L{end}:");
    }
    if fixed {
        for (i, w) in program.words.iter().enumerate().filter(|(i, _)| !covered[*i]) {
            let _ = writeln!(out, ".word {i}, 0x{:08X}, 0x{:08X}, 0x{:08X}", w[0], w[1], w[2]);
        }
    }
    out
}

/// Assembly source that assembles to exactly the words of `program`.
///
/// Clause addresses are only written out when the shader is not laid out the way the assembler
/// would lay it out: shared or unreachable words, gaps, or clauses out of order.
pub fn disassemble(program: &Program) -> String {
    let plain = render(program, false);
    match asm::assemble(&plain) {
        Ok(p) if p.words == program.words => plain,
        _ => render(program, true),
    }
}

/// A control flow instruction without clause addresses, for comments in generated code.
pub fn cf_summary(cf: &Cf, stage: Stage) -> String {
    cf_text(cf, stage, false)
}
