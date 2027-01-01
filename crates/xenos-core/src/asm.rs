//! Assembler for the text form produced by [`crate::disasm`].

use crate::disasm::{ANISO, FILTERS};
use crate::isa::*;
use crate::program::{Defs, Program, Stage, MAX_CLAUSE, MAX_WORDS};
use serde::Serialize;
use std::collections::HashMap;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AsmError {
    /// 1-based source line; 0 when the error belongs to the whole file.
    pub line: usize,
    pub message: String,
}

impl fmt::Display for AsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

type Res<T> = Result<T, String>;

fn err<T>(message: impl Into<String>) -> Res<T> {
    Err(message.into())
}

// ---------------------------------------------------------------------------------------------
// Operands

fn component(c: char) -> Res<u8> {
    match c.to_ascii_lowercase() {
        'x' | 'r' => Ok(0),
        'y' | 'g' => Ok(1),
        'z' | 'b' => Ok(2),
        'w' | 'a' => Ok(3),
        _ => err(format!("'{c}' is not a component; expected x, y, z or w")),
    }
}

fn number<T: std::str::FromStr>(text: &str, what: &str) -> Res<T> {
    text.trim().parse().map_err(|_| format!("'{}' is not a valid {what}", text.trim()))
}

fn hex32(text: &str) -> Res<u32> {
    let digits = text.trim().trim_start_matches("0x").trim_start_matches("0X");
    u32::from_str_radix(digits, 16).map_err(|_| format!("'{}' is not a 32-bit hex number", text.trim()))
}

fn index(text: &str, limit: u32, what: &str) -> Res<u8> {
    let n: u32 = number(text, what)?;
    if n > limit {
        return err(format!("{what} {n} is out of range (0 to {limit})"));
    }
    Ok(n as u8)
}

/// Splits `name.suffix`.
fn split_suffix(text: &str) -> (&str, Option<&str>) {
    match text.rsplit_once('.') {
        Some((name, suffix)) => (name.trim(), Some(suffix.trim())),
        None => (text.trim(), None),
    }
}

/// `r5`, `c12`, `r[aL+5]`, `c[a0+12]` or `c[12+a0]`. Returns the bank, index and addressing.
fn parse_register(text: &str) -> Res<(char, u8, Rel)> {
    let mut chars = text.chars();
    let bank = match chars.next() {
        Some('r' | 'R') => 'r',
        Some('c' | 'C') => 'c',
        _ => return err(format!("'{text}' is not a register; expected r# or c#")),
    };
    let limit = if bank == 'r' { 63 } else { 255 };
    let rest = chars.as_str();
    let Some(inner) = rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) else {
        return Ok((bank, index(rest, limit, "register index")?, Rel::None));
    };
    let (mut rel, mut base) = (Rel::None, 0);
    for part in inner.split('+').map(str::trim) {
        match part {
            "aL" | "al" => rel = Rel::Loop,
            "a0" => rel = Rel::Address,
            n => base = index(n, limit, "register index")?,
        }
    }
    if bank == 'r' && rel == Rel::Address {
        return err("registers can only be indexed by aL, not a0");
    }
    Ok((bank, base, rel))
}

/// A source with the swizzle exactly as written (0 to 4 components).
struct RawSrc {
    src: Src,
    comps: Vec<u8>,
}

fn parse_src(text: &str) -> Res<RawSrc> {
    let mut text = text.trim();
    let mut neg = false;
    if let Some(rest) = text.strip_prefix('-') {
        (neg, text) = (true, rest.trim());
    }
    let mut abs = false;
    let mut outer = None;
    if let Some(rest) = text.strip_prefix('|') {
        abs = true;
        let (inner, after) = rest.split_once('|').ok_or("missing closing '|'")?;
        text = inner.trim();
        let after = after.trim();
        if !after.is_empty() {
            outer = Some(after.strip_prefix('.').ok_or("expected a swizzle after '|'")?);
        }
    }
    let (mut name, inner) = split_suffix(text);
    if let Some(n) = name.strip_suffix("_abs") {
        (abs, name) = (true, n);
    }
    let (bank, reg, rel) = parse_register(name)?;
    let comps = inner.or(outer).unwrap_or("").chars().map(component).collect::<Res<Vec<u8>>>()?;
    if comps.len() > 4 {
        return err(format!("swizzle on '{text}' has more than four components"));
    }
    let swz = match comps[..] {
        [] => [0, 1, 2, 3],
        // Shorter swizzles repeat their last component.
        _ => std::array::from_fn(|i| comps[i.min(comps.len() - 1)]),
    };
    Ok(RawSrc { src: Src { temp: bank == 'r', reg, rel, neg, abs, swz }, comps })
}

#[derive(Clone, Copy, PartialEq)]
enum Target {
    /// `_`: no destination.
    None,
    Temp {
        reg: u8,
        rel: bool,
    },
    Export(u8),
}

struct Dest {
    target: Target,
    mask: u8,
    zero: u8,
    one: u8,
}

fn parse_export(name: &str) -> Option<u8> {
    let lower = name.to_ascii_lowercase();
    let numbered =
        |prefix: &str, limit: u8| lower.strip_prefix(prefix)?.parse::<u8>().ok().filter(|&n| n <= limit);
    match lower.as_str() {
        "opos" => Some(EXPORT_POSITION),
        "opts" => Some(EXPORT_POINT),
        "odepth" => Some(EXPORT_DEPTH),
        "ea" => Some(EXPORT_ADDRESS),
        _ => numbered("export", 63)
            .or_else(|| numbered("em", 4).map(|n| n + EXPORT_DATA0))
            .or_else(|| numbered("ocolor", 3))
            .or_else(|| numbered("oc", 3))
            .or_else(|| numbered("o", 15)),
    }
}

fn parse_dest(text: &str) -> Res<Dest> {
    let text = text.trim();
    if text == "_" {
        return Ok(Dest { target: Target::None, mask: 0, zero: 0, one: 0 });
    }
    let (name, suffix) = split_suffix(text);
    let target = if let Some(export) = parse_export(name) {
        Target::Export(export)
    } else {
        let (bank, reg, rel) =
            parse_register(name).map_err(|_| format!("'{name}' is not a destination register or export"))?;
        if bank != 'r' {
            return err("constants cannot be written");
        }
        Target::Temp { reg, rel: rel == Rel::Loop }
    };
    let (mut mask, mut zero, mut one) = (0u8, 0u8, 0u8);
    match suffix {
        None => mask = 15,
        Some(letters) => {
            let mut next = 0;
            for c in letters.chars() {
                match c {
                    '_' => next += 1,
                    '0' | '1' => {
                        if next > 3 {
                            return err(format!("'{letters}' has more than four components"));
                        }
                        let bits = if c == '0' { &mut zero } else { &mut one };
                        *bits |= 1 << next;
                        next += 1;
                    }
                    c => {
                        let i = component(c)?;
                        if (mask | zero | one) >> i != 0 {
                            return err(format!("write mask '{letters}' must be in xyzw order"));
                        }
                        mask |= 1 << i;
                        next = i + 1;
                    }
                }
            }
        }
    }
    if zero | one != 0 && !matches!(target, Target::Export(_)) {
        return err("only exports can write the constants 0 and 1");
    }
    Ok(Dest { target, mask, zero, one })
}

// ---------------------------------------------------------------------------------------------
// Instructions

fn parse_pred(text: &str) -> Res<(Option<bool>, &str)> {
    let Some(rest) = text.strip_prefix('(') else { return Ok((None, text)) };
    let (inner, rest) = rest.split_once(')').ok_or("missing ')' after the predicate")?;
    let value = match inner.trim() {
        "p0" => true,
        "!p0" => false,
        other => return err(format!("'{other}' is not a predicate; expected p0 or !p0")),
    };
    Ok((Some(value), rest.trim()))
}

fn split_mnemonic(text: &str) -> (&str, Vec<&str>) {
    let (name, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    let rest = rest.trim();
    let args = if rest.is_empty() { Vec::new() } else { rest.split(',').map(str::trim).collect() };
    (name, args)
}

fn split_sat(name: &str) -> (String, bool) {
    let name = name.to_ascii_lowercase();
    match name.strip_suffix("_sat") {
        Some(base) => (base.to_string(), true),
        None => (name, false),
    }
}

fn vector_opcode(name: &str) -> Option<(u8, bool)> {
    match name {
        "mov" => Some((VOP_MAX, true)),
        "mova" => Some((VOP_MAXA, true)),
        _ => VECTOR_OPS.iter().position(|op| op.name == name).map(|i| (i as u8, false)),
    }
}

fn scalar_opcode(name: &str) -> Option<(u8, bool)> {
    match name {
        "" => None,
        "movs" => Some((SOP_MAXS, true)),
        "movas" => Some((SOP_MAXAS, true)),
        "movasf" => Some((SOP_MAXASF, true)),
        _ => SCALAR_OPS.iter().position(|op| op.name == name).map(|i| (i as u8, false)),
    }
}

fn arg_count(name: &str, args: &[&str], expected: usize) -> Res<()> {
    if args.len() == expected {
        return Ok(());
    }
    let s = if expected == 1 { "" } else { "s" };
    err(format!("{name} takes {expected} operand{s}, got {}", args.len()))
}

/// Collects both halves and resolves what they share: source 3, the constant addressing bits, the
/// constant absolute-value bit and the export target.
struct AluBuilder {
    alu: Alu,
    srcs: [Option<Src>; 3],
    vector: bool,
    scalar: bool,
    /// Components the export fills with the constant 0.
    zero: u8,
}

impl AluBuilder {
    fn new() -> Self {
        AluBuilder { alu: Alu::IDLE, srcs: [None; 3], vector: false, scalar: false, zero: 0 }
    }

    fn add(&mut self, text: &str) -> Res<()> {
        let (name, args) = split_mnemonic(text);
        let (base, sat) = split_sat(name);
        if let Some((op, twice)) = vector_opcode(&base) {
            if self.vector {
                return err("an instruction has only one vector operation");
            }
            if self.scalar {
                return err("the vector operation comes before the scalar one");
            }
            self.vector = true;
            return self.vector_half(&base, op, twice, sat, &args);
        }
        if let Some((op, once)) = scalar_opcode(&base) {
            if self.scalar {
                return err("an instruction has only one scalar operation");
            }
            self.scalar = true;
            return self.scalar_half(&base, op, once, sat, &args);
        }
        err(format!("unknown instruction '{name}'"))
    }

    fn vector_half(&mut self, name: &str, op: u8, twice: bool, sat: bool, args: &[&str]) -> Res<()> {
        let info = &VECTOR_OPS[usize::from(op)];
        let count = if twice { 1 } else { info.reads.iter().filter(|&&r| r != 0).count() };
        arg_count(name, args, count + 1)?;
        let dest = parse_dest(args[0])?;
        self.alu.vop = op;
        self.alu.vclamp = sat;
        self.alu.vmask = dest.mask | dest.one;
        self.alu.smask = dest.one;
        match dest.target {
            Target::None => {}
            Target::Temp { reg, rel } => (self.alu.vdst, self.alu.vdst_rel) = (reg, rel),
            Target::Export(reg) => {
                (self.alu.vdst, self.alu.export) = (reg, true);
                self.alu.sdst_rel = dest.zero != 0;
                self.zero = dest.zero;
            }
        }
        for i in 0..count {
            self.srcs[i] = Some(parse_src(args[i + 1])?.src);
        }
        if twice {
            self.srcs[1] = self.srcs[0];
        }
        Ok(())
    }

    fn scalar_half(&mut self, name: &str, op: u8, once: bool, sat: bool, args: &[&str]) -> Res<()> {
        let info = &SCALAR_OPS[usize::from(op)];
        arg_count(
            name,
            args,
            1 + match info.args {
                ScalarArgs::None => 0,
                ScalarArgs::A | ScalarArgs::Ab => 1,
                ScalarArgs::ConstReg => 2,
            },
        )?;
        let dest = parse_dest(args[0])?;
        if dest.zero | dest.one != 0 {
            return err("constant 0 and 1 belong in the write mask of the vector operation");
        }
        self.alu.sop = op;
        self.alu.sclamp = sat;
        match dest.target {
            Target::None => {}
            Target::Temp { reg, rel } => {
                if self.alu.export {
                    return err("both operations must export when one of them does");
                }
                (self.alu.sdst, self.alu.sdst_rel) = (reg, rel);
                self.alu.smask = dest.mask;
            }
            Target::Export(reg) => {
                if self.vector && !self.alu.export && self.alu.vmask != 0 {
                    return err("both operations must export when one of them does");
                }
                if self.alu.export && self.alu.vdst != reg {
                    return err("both operations must export to the same register");
                }
                if self.alu.vmask & dest.mask != 0 {
                    return err("both operations export the same component");
                }
                (self.alu.vdst, self.alu.export) = (reg, true);
                self.alu.smask |= dest.mask;
            }
        }
        match info.args {
            ScalarArgs::None => Ok(()),
            ScalarArgs::ConstReg => self.const_reg(name, op, args),
            shape => {
                let RawSrc { mut src, comps } = parse_src(args[1])?;
                let (a, b) = match (comps[..].len(), shape, once) {
                    (1, ScalarArgs::Ab, _) => (comps[0], Some(comps[0])),
                    (1, _, _) => (comps[0], None),
                    (2, ScalarArgs::Ab, false) => (comps[0], Some(comps[1])),
                    (_, ScalarArgs::Ab, false) => {
                        return err(format!("{name} needs one or two components, as in r1.xy"));
                    }
                    _ => return err(format!("{name} needs exactly one component, as in r1.x")),
                };
                src.swz = [b.unwrap_or(0), 1, 2, a];
                self.share_source_3(src, b.is_some())
            }
        }
    }

    /// Source 3 belongs to both halves when the vector operation has three operands.
    fn share_source_3(&mut self, scalar: Src, uses_x: bool) -> Res<()> {
        let Some(vector) = self.srcs[2] else {
            self.srcs[2] = Some(scalar);
            return Ok(());
        };
        if (Src { swz: vector.swz, ..scalar }) != vector {
            return err("the scalar operand must be the same register as the vector's third operand");
        }
        let needed = self.alu.vector_reads(2);
        let mut merged = vector;
        for (i, used) in [(3, true), (0, uses_x)] {
            if !used || merged.swz[i] == scalar.swz[i] {
                continue;
            }
            if needed >> i & 1 == 1 {
                return err(format!(
                    "the scalar operand needs the {} swizzle of the third operand, which the vector \
                     operation uses differently",
                    ["x", "y", "z", "w"][i]
                ));
            }
            merged.swz[i] = scalar.swz[i];
        }
        self.srcs[2] = Some(merged);
        Ok(())
    }

    fn const_reg(&mut self, name: &str, op: u8, args: &[&str]) -> Res<()> {
        if self.srcs[2].is_some() {
            return err(format!("{name} cannot be paired with a three-operand vector operation"));
        }
        let (constant, temp) = (parse_src(args[1])?, parse_src(args[2])?);
        let ([a], [b]) = (&constant.comps[..], &temp.comps[..]) else {
            return err(format!("{name} needs one component of each operand"));
        };
        let (c, t) = (constant.src, temp.src);
        if c.temp || !t.temp || t.rel != Rel::None {
            return err(format!("{name} takes a constant and then a plain register"));
        }
        if c.neg != t.neg || c.abs != t.abs {
            return err(format!("{name} applies sign and absolute value to both operands"));
        }
        self.srcs[2] = Some(Src { swz: [*b, 1, 2, *a], ..c });
        self.alu.sop = op & !1 | t.reg & 1;
        self.alu.temp[2] = t.reg & 2 != 0;
        self.alu.swz[2] = t.reg & 0x3C;
        Ok(())
    }

    fn finish(mut self, pred: Option<bool>) -> Res<Alu> {
        let alu = &mut self.alu;
        alu.pred = pred;
        if self.zero != 0 && self.zero != alu.const0_writes() {
            return err("an export that writes a constant 0 must write all four components");
        }
        let const_reg = alu.scalar_op().is_some_and(|op| op.args == ScalarArgs::ConstReg);
        let mut abs = None;
        let mut slots = [None; 2];
        let mut base = None;
        for i in 0..3 {
            let Some(src) = self.srcs[i] else { continue };
            alu.neg[i] = src.neg;
            let packed = swizzle_from_abs(src.swz);
            if i == 2 && const_reg {
                alu.swz[2] |= packed & 0xC3;
            } else {
                alu.swz[i] = packed;
                alu.temp[i] = src.temp;
            }
            if src.temp {
                alu.reg[i] = src.reg | u8::from(src.rel == Rel::Loop) << 6 | u8::from(src.abs) << 7;
                continue;
            }
            alu.reg[i] = src.reg;
            if *abs.get_or_insert(src.abs) != src.abs {
                return err("absolute value applies to all constant operands or none");
            }
            let relative = src.rel != Rel::None;
            let slot = alu.const_rel_slot(i);
            if *slots[slot].get_or_insert(relative) != relative {
                return err("the second and third constant must both be indexed or neither");
            }
            alu.const_rel[slot] = relative;
            if relative && *base.get_or_insert(src.rel) != src.rel {
                return err("one instruction cannot index constants by both a0 and aL");
            }
        }
        alu.abs_const = abs.unwrap_or(false);
        alu.const_a0 = base == Some(Rel::Address);
        Ok(*alu)
    }
}

fn split_attr(arg: &str) -> Res<(String, &str)> {
    let (key, value) = arg.split_once('=').ok_or_else(|| format!("expected Name=value, got '{arg}'"))?;
    Ok((key.trim().to_ascii_lowercase(), value.trim()))
}

fn boolean(value: &str) -> Res<bool> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => err(format!("'{value}' is not true or false")),
    }
}

fn ranged(value: &str, low: i32, high: i32) -> Res<i32> {
    let n: i32 = number(value, "integer")?;
    if !(low..=high).contains(&n) {
        return err(format!("{n} is out of range ({low} to {high})"));
    }
    Ok(n)
}

/// A value stored as a multiple of `1 / scale`.
fn scaled(value: &str, scale: f32, low: i8, high: i8) -> Res<i8> {
    let n = number::<f32>(value, "number")? * scale;
    if n.fract() != 0.0 || n < f32::from(low) || n > f32::from(high) {
        return err(format!(
            "{value} must be a multiple of {} from {} to {}",
            1.0 / scale,
            f32::from(low) / scale,
            f32::from(high) / scale
        ));
    }
    Ok(n as i8)
}

fn named(value: &str, names: &[&str]) -> Res<u8> {
    names
        .iter()
        .position(|n| n.eq_ignore_ascii_case(value))
        .map(|i| i as u8)
        .ok_or_else(|| format!("'{value}' is not one of {}", names.join(", ")))
}

fn fetch_dest(text: &str) -> Res<(u8, bool, u16)> {
    let (name, suffix) = split_suffix(text);
    let (bank, reg, rel) = parse_register(name)?;
    if bank != 'r' {
        return err("fetches write registers only");
    }
    let Some(letters) = suffix else { return Ok((reg, rel == Rel::Loop, 0o3210)) };
    if letters.len() > 4 {
        return err(format!("'{letters}' has more than four components"));
    }
    let mut swz = 0u16;
    for i in 0..4 {
        let code = match letters.chars().nth(i) {
            None | Some('_') => 7,
            Some('0') => 4,
            Some('1') => 5,
            Some('?') => 6,
            Some(c) => component(c)?.into(),
        };
        swz |= code << (3 * i);
    }
    Ok((reg, rel == Rel::Loop, swz))
}

fn fetch_src(text: &str, what: &str) -> Res<(u8, bool, Vec<u8>)> {
    let raw = parse_src(text)?;
    if !raw.src.temp || raw.src.neg || raw.src.abs {
        return err(format!("{what} must be a plain register"));
    }
    Ok((raw.src.reg, raw.src.rel == Rel::Loop, raw.comps))
}

fn slot(text: &str, prefix: &str, limit: u32) -> Res<u8> {
    let digits = text
        .strip_prefix(prefix)
        .ok_or_else(|| format!("expected a fetch constant {prefix}#, got '{text}'"))?;
    index(digits, limit, "fetch constant")
}

fn vertex_fetch(mini: bool, args: &[&str]) -> Res<VertexFetch> {
    let fixed = if mini { 1 } else { 3 };
    if args.len() < fixed {
        return err(if mini {
            "vfetch_mini needs a destination"
        } else {
            "vfetch_full needs a destination, an index and a vf# constant"
        });
    }
    let (dst, dst_rel, dst_swz) = fetch_dest(args[0])?;
    let mut f = VertexFetch {
        src: 0,
        src_rel: false,
        dst,
        dst_rel,
        must_be_one: true,
        slot: 0,
        prefetch: 0,
        src_swz: 0,
        dst_swz,
        signed: false,
        integer: false,
        signed_rf: false,
        index_rounded: false,
        format: 0,
        reserved: 0,
        exp_adjust: 0,
        mini,
        pred: None,
        stray_pred_value: false,
        stride: 0,
        offset: 0,
    };
    if !mini {
        let (src, src_rel, comps) = fetch_src(args[1], "the vertex index")?;
        let [comp] = comps[..] else { return err("the vertex index needs one component") };
        (f.src, f.src_rel, f.src_swz) = (src, src_rel, comp);
        f.slot = slot(args[2], "vf", 96)?;
    }
    let mut has_format = false;
    for arg in &args[fixed..] {
        let (key, value) = split_attr(arg)?;
        match key.as_str() {
            "dataformat" => {
                has_format = true;
                f.format = match VERTEX_FORMATS.iter().find(|v| v.1.eq_ignore_ascii_case(value)) {
                    Some(v) => v.0,
                    None => index(value, 63, "data format")?,
                };
            }
            "stride" => f.stride = ranged(value, 0, 255)? as u8,
            "offset" => f.offset = ranged(value, -(1 << 22), (1 << 22) - 1)?,
            "signed" => f.signed = boolean(value)?,
            "integer" => f.integer = boolean(value)?,
            "signedrf" => f.signed_rf = boolean(value)?,
            "roundindex" => f.index_rounded = boolean(value)?,
            "expadjust" => f.exp_adjust = ranged(value, -32, 31)? as i8,
            "prefetchcount" => f.prefetch = ranged(value, 1, 8)? as u8 - 1,
            _ => return err(format!("unknown vertex fetch attribute '{key}'")),
        }
    }
    if !has_format {
        return err("vertex fetches need a DataFormat");
    }
    Ok(f)
}

fn texture_op(name: &str) -> Option<(u8, u8)> {
    let lower = name.to_ascii_lowercase();
    TEXTURE_OPS.iter().find_map(|&(op, base)| {
        let rest = lower.strip_prefix(&base.to_ascii_lowercase())?;
        if op >= TEX_SET_LOD {
            return rest.is_empty().then_some((op, TextureFetch::DEFAULT.dim));
        }
        DIM_NAMES.iter().position(|d| d.eq_ignore_ascii_case(rest)).map(|d| (op, d as u8))
    })
}

fn texture_fetch(op: u8, dim: u8, args: &[&str]) -> Res<TextureFetch> {
    let mut f = TextureFetch { op, dim, ..TextureFetch::DEFAULT };
    let fixed = if f.has_dest() { 3 } else { 1 };
    if args.len() < fixed {
        return err(if f.has_dest() {
            "expected a destination, coordinates and a tf# constant"
        } else {
            "expected a source register"
        });
    }
    if f.has_dest() {
        (f.dst, f.dst_rel, f.dst_swz) = fetch_dest(args[0])?;
        f.slot = slot(args[2], "tf", 31)?;
    }
    let (src, src_rel, comps) = fetch_src(args[fixed.min(2) - 1], "the coordinate")?;
    (f.src, f.src_rel) = (src, src_rel);
    let comp = |i: usize| comps.get(i).copied().unwrap_or(i as u8);
    f.src_swz = comp(0) | comp(1) << 2 | comp(2) << 4;
    for arg in &args[fixed..] {
        let (key, value) = split_attr(arg)?;
        match key.as_str() {
            "magfilter" => f.mag = named(value, &FILTERS)?,
            "minfilter" => f.min = named(value, &FILTERS)?,
            "mipfilter" => f.mip = named(value, &FILTERS)?,
            "volmagfilter" => f.vol_mag = named(value, &FILTERS)?,
            "volminfilter" => f.vol_min = named(value, &FILTERS)?,
            "anisofilter" => f.aniso = named(value, &ANISO)?,
            "arbitraryfilter" => f.arbitrary = index(value, 7, "filter")?,
            "unnormalizedtexturecoords" => f.unnormalized = boolean(value)?,
            "fetchvalidonly" => f.valid_only = boolean(value)?,
            "usecomputedlod" => f.computed_lod = boolean(value)?,
            "useregisterlod" => f.register_lod = boolean(value)?,
            "useregistergradients" => f.register_gradients = boolean(value)?,
            "samplelocation" => f.sample_center = named(value, &["centroid", "center"])? == 1,
            "lodbias" => f.lod_bias = scaled(value, 16.0, -64, 63)?,
            "offsetx" => f.offset[0] = scaled(value, 2.0, -16, 15)?,
            "offsety" => f.offset[1] = scaled(value, 2.0, -16, 15)?,
            "offsetz" => f.offset[2] = scaled(value, 2.0, -16, 15)?,
            _ => return err(format!("unknown texture fetch attribute '{key}'")),
        }
    }
    Ok(f)
}

fn split_residue(text: &str) -> (&str, Option<&str>) {
    match text.split_once('^') {
        Some((body, residue)) => (body.trim(), Some(residue.trim())),
        None => (text.trim(), None),
    }
}

/// Splits at the first `+` that is not part of an index such as `c[aL + 5]`.
fn split_halves(text: &str) -> (&str, Option<&str>) {
    let mut depth = 0;
    for (i, c) in text.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            '+' if depth == 0 => return (text[..i].trim(), Some(text[i + 1..].trim())),
            _ => {}
        }
    }
    (text.trim(), None)
}

/// Assembles one body line, both halves included.
fn instruction(text: &str) -> Res<(Words, bool)> {
    let (text, residue) = split_residue(text);
    let (pred, body) = parse_pred(text)?;
    let (first, second) = split_halves(body);
    let (name, args) = split_mnemonic(first);
    let (mut words, fetch) = match name.to_ascii_lowercase().as_str() {
        raw @ ("raw_alu" | "raw_fetch") => {
            arg_count(name, &args, 3)?;
            ([hex32(args[0])?, hex32(args[1])?, hex32(args[2])?], raw == "raw_fetch")
        }
        mini @ ("vfetch_full" | "vfetch" | "vfetch_mini") => {
            let mut f = vertex_fetch(mini == "vfetch_mini", &args)?;
            f.pred = pred;
            (f.encode(), true)
        }
        "nop" => {
            arg_count(name, &args, 0)?;
            (AluBuilder::new().finish(pred)?.encode(), false)
        }
        _ => match texture_op(name) {
            Some((op, dim)) => {
                let mut f = texture_fetch(op, dim, &args)?;
                f.pred = pred;
                (f.encode(), true)
            }
            None => {
                let mut builder = AluBuilder::new();
                builder.add(first)?;
                if let Some(second) = second {
                    builder.add(second)?;
                }
                (builder.finish(pred)?.encode(), false)
            }
        },
    };
    if fetch && second.is_some() {
        return err("fetch instructions cannot be co-issued");
    }
    if let Some(residue) = residue {
        let parts: Vec<&str> = residue.split(':').collect();
        arg_count("^", &parts, 3)?;
        for (word, part) in words.iter_mut().zip(parts) {
            *word ^= hex32(part)?;
        }
    }
    Ok((words, fetch))
}

/// Assembles a single instruction given on one line.
pub fn assemble_instr(text: &str) -> Result<Words, String> {
    instruction(text).map(|(words, _)| words)
}

// ---------------------------------------------------------------------------------------------
// Control flow and layout

struct BodyInstr {
    words: Words,
    fetch: bool,
    serialize: bool,
}

struct Clause {
    cf: Cf,
    label: Option<String>,
    body: Vec<BodyInstr>,
    addr: Option<u16>,
    residue: u64,
    line: usize,
}

fn branch_cond(text: &str) -> Res<Cond> {
    let (value, name) = match text.strip_prefix('!') {
        Some(rest) => (false, rest.trim()),
        None => (true, text),
    };
    let digits =
        name.strip_prefix('b').ok_or_else(|| format!("expected a boolean constant b#, got '{text}'"))?;
    Ok(Cond::Bool(index(digits, 255, "boolean constant")?, value))
}

fn loop_id(text: &str) -> Res<u8> {
    let digits =
        text.strip_prefix('i').ok_or_else(|| format!("expected a loop constant i#, got '{text}'"))?;
    index(digits, 31, "loop constant")
}

/// Parses a control flow line. `Ok(None)` means the line is not control flow.
fn control_flow(text: &str, stage: Option<Stage>) -> Res<Option<Clause>> {
    let (text, residue) = split_residue(text);
    let (pred, body) = parse_pred(text)?;
    let (name, mut args) = split_mnemonic(body);
    let name = name.to_ascii_lowercase();
    let mut clause = Clause { cf: Cf::Nop, label: None, body: Vec::new(), addr: None, residue: 0, line: 0 };
    let mut predicable = false;
    let mut label = |args: &[&str], at: usize| -> Res<()> {
        let target = args.get(at).ok_or_else(|| format!("{name} needs a label"))?;
        clause.label = Some(target.to_string());
        Ok(())
    };
    clause.cf = match name.as_str() {
        "cnop" => Cf::Nop,
        "exec" | "exece" | "cexec" | "cexece" => {
            let mut exec = Exec {
                addr: 0,
                count: 0,
                yields: false,
                seq: 0,
                vc: 0,
                cond: pred.map_or(Cond::Always, Cond::Pred),
                clean: true,
                end: name.ends_with("ece"),
            };
            predicable = true;
            if name.starts_with('c') {
                predicable = false;
                let first = args.first().ok_or("cexec needs a boolean constant")?;
                exec.cond = branch_cond(first)?;
                args.remove(0);
            }
            for arg in &args {
                let (key, value) = split_attr(arg)?;
                match key.as_str() {
                    "addr" => clause.addr = Some(ranged(value, 0, 4095)? as u16),
                    "predicateclean" => exec.clean = boolean(value)?,
                    "yield" => exec.yields = boolean(value)?,
                    "vertexcache" => exec.vc = index(value, 63, "vertex cache mask")?,
                    _ => return err(format!("unknown exec attribute '{key}'")),
                }
            }
            Cf::Exec(exec)
        }
        "loop" => {
            label(&args, 1)?;
            let mut repeat = false;
            for arg in &args[2..] {
                match split_attr(arg)? {
                    (key, value) if key == "repeat" => repeat = boolean(value)?,
                    (key, _) => return err(format!("unknown loop attribute '{key}'")),
                }
            }
            Cf::LoopStart { target: 0, repeat, id: loop_id(args[0])? }
        }
        "endloop" => {
            predicable = true;
            arg_count(&name, &args, 2)?;
            label(&args, 1)?;
            Cf::LoopEnd { target: 0, id: loop_id(args[0])?, pred_break: pred }
        }
        "jmp" | "call" => {
            predicable = true;
            arg_count(&name, &args, 1)?;
            label(&args, 0)?;
            let cond = pred.map_or(Cond::Always, Cond::Pred);
            if name == "jmp" {
                Cf::Jump { target: 0, cond }
            } else {
                Cf::Call { target: 0, cond }
            }
        }
        "cjmp" | "ccall" => {
            arg_count(&name, &args, 2)?;
            label(&args, 1)?;
            let cond = branch_cond(args[0])?;
            if name == "cjmp" {
                Cf::Jump { target: 0, cond }
            } else {
                Cf::Call { target: 0, cond }
            }
        }
        "ret" => Cf::Return,
        "vfetch_done" => Cf::VsFetchDone,
        "alloc" => {
            let kind = match args.first().copied().unwrap_or("") {
                "none" => AllocKind::None,
                "position" => AllocKind::Position,
                "interpolators" if stage != Some(Stage::Pixel) => AllocKind::Params,
                "colors" if stage != Some(Stage::Vertex) => AllocKind::Params,
                "export" | "memory" => AllocKind::Memory,
                other => return err(format!("cannot allocate '{other}' in this kind of shader")),
            };
            let (mut size, mut unserialized) = (0, false);
            for arg in &args[1..] {
                let (key, value) = split_attr(arg)?;
                match key.as_str() {
                    "size" => size = index(value, 7, "size")?,
                    "unserialized" => unserialized = boolean(value)?,
                    _ => return err(format!("unknown alloc attribute '{key}'")),
                }
            }
            Cf::Alloc { kind, size, unserialized }
        }
        _ => return Ok(None),
    };
    if pred.is_some() && !predicable {
        return err(format!("{name} cannot be predicated"));
    }
    if let Some(residue) = residue {
        clause.residue = u64::from_str_radix(residue, 16)
            .ok()
            .filter(|r| r >> 48 == 0)
            .ok_or_else(|| format!("'{residue}' is not a 48-bit hex number"))?;
    }
    Ok(Some(clause))
}

#[derive(Default)]
struct Source {
    stage: Option<Stage>,
    defs: Defs,
    clauses: Vec<Clause>,
    labels: HashMap<String, usize>,
    words: Vec<(usize, Words)>,
}

fn finite(text: &str) -> Res<f32> {
    let value: f32 = number(text, "number")?;
    Ok(value)
}

impl Source {
    /// Handles directives and labels. Returns false when the line is something else.
    fn directive(&mut self, text: &str) -> Res<bool> {
        if let Some(name) = text.strip_suffix(':') {
            let name = name.trim();
            if self.labels.insert(name.to_string(), self.clauses.len()).is_some() {
                return err(format!("label '{name}' is defined twice"));
            }
            return Ok(true);
        }
        let (name, args) = split_mnemonic(text);
        match name.to_ascii_lowercase().as_str() {
            "xvs_3_0" | "vs_3_0" => self.stage = Some(Stage::Vertex),
            "xps_3_0" | "ps_3_0" => self.stage = Some(Stage::Pixel),
            "def" => {
                arg_count(name, &args, 5)?;
                let digits = args[0].strip_prefix('c').ok_or("def needs a constant c#")?;
                let mut value = [0f32; 4];
                for (v, arg) in value.iter_mut().zip(&args[1..]) {
                    *v = finite(arg)?;
                }
                self.defs.floats.insert(index(digits, 255, "constant")?, value);
            }
            "defi" => {
                arg_count(name, &args, 4)?;
                let value = [ranged(args[1], 0, 255)?, ranged(args[2], 0, 255)?, ranged(args[3], -128, 127)?];
                self.defs.loops.insert(loop_id(args[0])?, value);
            }
            "defb" => {
                arg_count(name, &args, 2)?;
                let digits = args[0].strip_prefix('b').ok_or("defb needs a constant b#")?;
                self.defs.bools.insert(index(digits, 255, "constant")?, boolean(args[1])?);
            }
            ".word" => {
                arg_count(name, &args, 4)?;
                let at: usize = number(args[0], "word index")?;
                if at >= MAX_WORDS {
                    return err(format!("word {at} is past the addressable range"));
                }
                self.words.push((at, [hex32(args[1])?, hex32(args[2])?, hex32(args[3])?]));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// `exec` clauses longer than the hardware limit become several. Conditional clauses are left
    /// to the author because splitting them can change what the condition sees.
    fn split_long_clauses(&mut self) -> Result<(), AsmError> {
        let mut out: Vec<Clause> = Vec::with_capacity(self.clauses.len());
        let mut moved = Vec::with_capacity(self.clauses.len() + 1);
        for clause in self.clauses.drain(..) {
            moved.push(out.len());
            let Cf::Exec(exec) = clause.cf else {
                out.push(clause);
                continue;
            };
            if clause.body.len() <= MAX_CLAUSE {
                out.push(clause);
                continue;
            }
            if exec.cond != Cond::Always || clause.addr.is_some() {
                return Err(AsmError {
                    line: clause.line,
                    message: format!(
                        "clause has {} instructions; a conditional clause holds at most {MAX_CLAUSE}",
                        clause.body.len()
                    ),
                });
            }
            let (line, residue) = (clause.line, clause.residue);
            let mut rest = clause.body.into_iter().peekable();
            while rest.peek().is_some() {
                let body: Vec<BodyInstr> = rest.by_ref().take(MAX_CLAUSE).collect();
                let end = exec.end && rest.peek().is_none();
                let cf = Cf::Exec(Exec { end, ..exec });
                out.push(Clause { cf, label: None, body, addr: None, residue, line });
            }
        }
        moved.push(out.len());
        for target in self.labels.values_mut() {
            *target = moved[*target];
        }
        self.clauses = out;
        Ok(())
    }

    fn layout(mut self) -> Result<(Vec<Words>, Defs, Option<Stage>), AsmError> {
        self.split_long_clauses()?;
        if self.clauses.is_empty() {
            return Err(AsmError { line: 0, message: "no control flow instructions".into() });
        }
        let cf_words = self.clauses.len().div_ceil(2);
        let mut words: Vec<Words> = vec![[0; 3]; cf_words];
        let mut place = |at: usize, value: Words| {
            if words.len() <= at {
                words.resize(at + 1, [0; 3]);
            }
            words[at] = value;
        };
        let mut cursor = cf_words;
        let mut packed = Vec::with_capacity(self.clauses.len() + 1);
        for clause in &self.clauses {
            let fail = |message: String| AsmError { line: clause.line, message };
            let target = |label: &Option<String>| -> Result<u16, AsmError> {
                let name = label.as_deref().unwrap_or("");
                self.labels
                    .get(name)
                    .map(|&t| t as u16)
                    .ok_or_else(|| fail(format!("label '{name}' is not defined")))
            };
            let mut cf = clause.cf;
            match &mut cf {
                Cf::Exec(exec) => {
                    let at = clause.addr.map_or(cursor, usize::from);
                    if at + clause.body.len() > MAX_WORDS || at > 4095 {
                        return Err(fail("shader is too large".into()));
                    }
                    if at < cf_words && !clause.body.is_empty() {
                        return Err(fail(format!("word {at} belongs to the control flow section")));
                    }
                    exec.addr = at as u16;
                    exec.count = clause.body.len() as u8;
                    for (i, instr) in clause.body.iter().enumerate() {
                        place(at + i, instr.words);
                        exec.seq |= (u16::from(instr.fetch) | u16::from(instr.serialize) << 1) << (2 * i);
                    }
                    if clause.addr.is_none() {
                        cursor += clause.body.len();
                    }
                }
                Cf::LoopStart { target: t, .. }
                | Cf::LoopEnd { target: t, .. }
                | Cf::Call { target: t, .. }
                | Cf::Jump { target: t, .. } => *t = target(&clause.label)?,
                _ => {}
            }
            packed.push(cf.encode() ^ clause.residue);
        }
        for &(at, value) in &self.words {
            place(at, value);
        }
        if packed.len() % 2 != 0 {
            packed.push(0);
        }
        for (i, pair) in packed.as_chunks::<2>().0.iter().enumerate() {
            words[i] = Cf::pack(pair[0], pair[1]);
        }
        Ok((words, self.defs, self.stage))
    }
}

fn strip_comment(line: &str) -> &str {
    let line = line.split(';').next().unwrap_or("");
    line.split("//").next().unwrap_or("").trim()
}

/// Assembles a whole shader, reporting every line that fails.
pub fn assemble(source: &str) -> Result<Program, Vec<AsmError>> {
    let mut src = Source::default();
    let mut errors = Vec::new();
    // Body instructions are kept as text until their `+` line has been seen.
    let mut pending: Option<(usize, String)> = None;
    let mut serialize = false;
    let lines = source.lines().map(strip_comment).chain(std::iter::once(""));
    let count = source.lines().count();
    for (n, text) in lines.enumerate() {
        let line = n + 1;
        if text.is_empty() && n < count {
            continue;
        }
        if let (Some(rest), Some((_, first))) = (text.strip_prefix('+'), &mut pending) {
            // Residue covers the whole word, so it is written after the last half.
            first.push_str(" + ");
            first.push_str(rest.trim());
            continue;
        }
        if let Some((at, body)) = pending.take() {
            let result = instruction(&body).and_then(|(words, fetch)| match src.clauses.last_mut() {
                Some(c) if matches!(c.cf, Cf::Exec(_)) => {
                    c.body.push(BodyInstr { words, fetch, serialize });
                    Ok(())
                }
                _ => err("instructions must follow an exec"),
            });
            serialize = false;
            if let Err(message) = result {
                errors.push(AsmError { line: at, message });
            }
        }
        if n >= count {
            break;
        }
        if text == "serialize" {
            serialize = true;
            continue;
        }
        let handled = src.directive(text).and_then(|done| {
            if done {
                return Ok(true);
            }
            match control_flow(text, src.stage)? {
                Some(mut clause) => {
                    clause.line = line;
                    src.clauses.push(clause);
                    Ok(true)
                }
                None => Ok(false),
            }
        });
        match handled {
            Ok(true) => {}
            Ok(false) => pending = Some((line, text.to_string())),
            Err(message) => errors.push(AsmError { line, message }),
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let (words, defs, stage) = src.layout().map_err(|e| vec![e])?;
    let mut program =
        Program::from_words(words, stage).map_err(|e| vec![AsmError { line: 0, message: e.to_string() }])?;
    program.defs = defs;
    Ok(program)
}
