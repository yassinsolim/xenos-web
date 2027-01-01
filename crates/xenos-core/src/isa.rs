//! Bit-level encoding of Xenos microcode.
//!
//! Every 96-bit word maps to exactly one value of [`Alu`], [`VertexFetch`] or [`TextureFetch`] and
//! back, reserved bits included. Field layouts follow the public descriptions in Xenia's `ucode.h`
//! and freedreno's `instr-a2xx.h`.

/// One 96-bit microcode word, as three dwords in program order.
pub type Words = [u32; 3];

fn get(word: u32, at: u32, len: u32) -> u32 {
    (word >> at) & ((1u32 << len) - 1)
}

fn bit(word: u32, at: u32) -> bool {
    (word >> at) & 1 == 1
}

fn put(value: u32, at: u32, len: u32) -> u32 {
    (value & ((1u32 << len) - 1)) << at
}

fn flag(value: bool, at: u32) -> u32 {
    u32::from(value) << at
}

fn sign_extend(value: u32, len: u32) -> i32 {
    ((value << (32 - len)) as i32) >> (32 - len)
}

// ---------------------------------------------------------------------------------------------
// Control flow

/// What decides whether an exec clause runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cond {
    Always,
    /// Boolean constant `b#` must equal the value.
    Bool(u8, bool),
    /// Predicate `p0` must equal the value.
    Pred(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exec {
    /// Index of the first 96-bit word of the clause.
    pub addr: u16,
    pub count: u8,
    pub yields: bool,
    /// Two bits per instruction: bit 0 is fetch, bit 1 is serialize.
    pub seq: u16,
    /// Vertex cache hints, one bit per instruction.
    pub vc: u8,
    pub cond: Cond,
    pub clean: bool,
    pub end: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocKind {
    None,
    Position,
    /// Interpolators in a vertex shader, colours in a pixel shader.
    Params,
    Memory,
}

/// A control flow instruction (48 bits, two to a 96-bit word).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cf {
    Nop,
    Exec(Exec),
    LoopStart { target: u16, repeat: bool, id: u8 },
    LoopEnd { target: u16, id: u8, pred_break: Option<bool> },
    Call { target: u16, cond: Cond },
    Return,
    Jump { target: u16, cond: Cond },
    Alloc { kind: AllocKind, size: u8, unserialized: bool },
    VsFetchDone,
}

fn decode_branch(lo: u32, hi: u32) -> (u16, Cond) {
    let value = bit(hi, 10);
    let cond = if bit(lo, 13) {
        Cond::Always
    } else if bit(lo, 14) {
        Cond::Pred(value)
    } else {
        Cond::Bool(get(hi, 2, 8) as u8, value)
    };
    (get(lo, 0, 13) as u16, cond)
}

fn encode_branch(target: u16, cond: Cond) -> (u32, u32) {
    let lo = put(target.into(), 0, 13);
    match cond {
        Cond::Always => (lo | flag(true, 13), 0),
        Cond::Pred(value) => (lo | flag(true, 14), flag(value, 10)),
        Cond::Bool(index, value) => (lo, put(index.into(), 2, 8) | flag(value, 10)),
    }
}

impl Cf {
    /// Decodes the low 48 bits of `raw`. All 16 opcodes are defined, so this cannot fail.
    pub fn decode(raw: u64) -> Cf {
        let lo = raw as u32;
        let hi = (raw >> 32) as u32 & 0xFFFF;
        let op = get(hi, 12, 4);
        match op {
            0 => Cf::Nop,
            1..=6 | 13 | 14 => {
                let value = bit(hi, 10);
                let (cond, clean) = match op {
                    1 | 2 => (Cond::Always, bit(hi, 9)),
                    5 | 6 => (Cond::Pred(value), bit(hi, 9)),
                    _ => (Cond::Bool(get(hi, 2, 8) as u8, value), op >= 13),
                };
                Cf::Exec(Exec {
                    addr: get(lo, 0, 12) as u16,
                    count: get(lo, 12, 3) as u8,
                    yields: bit(lo, 15),
                    seq: get(lo, 16, 12) as u16,
                    vc: (get(lo, 28, 4) | get(hi, 0, 2) << 4) as u8,
                    cond,
                    clean,
                    end: matches!(op, 2 | 4 | 6 | 14),
                })
            }
            7 => {
                Cf::LoopStart { target: get(lo, 0, 13) as u16, repeat: bit(lo, 13), id: get(lo, 16, 5) as u8 }
            }
            8 => Cf::LoopEnd {
                target: get(lo, 0, 13) as u16,
                id: get(lo, 16, 5) as u8,
                pred_break: bit(lo, 21).then(|| bit(hi, 10)),
            },
            9 => {
                let (target, cond) = decode_branch(lo, hi);
                Cf::Call { target, cond }
            }
            10 => Cf::Return,
            11 => {
                let (target, cond) = decode_branch(lo, hi);
                Cf::Jump { target, cond }
            }
            12 => Cf::Alloc {
                kind: match get(hi, 9, 2) {
                    0 => AllocKind::None,
                    1 => AllocKind::Position,
                    2 => AllocKind::Params,
                    _ => AllocKind::Memory,
                },
                size: get(lo, 0, 3) as u8,
                unserialized: bit(hi, 8),
            },
            _ => Cf::VsFetchDone,
        }
    }

    /// Encodes with every reserved bit clear.
    pub fn encode(&self) -> u64 {
        let (lo, hi) = match *self {
            Cf::Nop => (0, 0),
            Cf::Exec(e) => {
                let end = u32::from(e.end);
                let (op, bits) = match e.cond {
                    Cond::Always => (1 + end, flag(e.clean, 9)),
                    Cond::Pred(value) => (5 + end, flag(e.clean, 9) | flag(value, 10)),
                    Cond::Bool(index, value) => {
                        (if e.clean { 13 } else { 3 } + end, put(index.into(), 2, 8) | flag(value, 10))
                    }
                };
                (
                    put(e.addr.into(), 0, 12)
                        | put(e.count.into(), 12, 3)
                        | flag(e.yields, 15)
                        | put(e.seq.into(), 16, 12)
                        | put(e.vc.into(), 28, 4),
                    put(u32::from(e.vc) >> 4, 0, 2) | bits | op << 12,
                )
            }
            Cf::LoopStart { target, repeat, id } => {
                (put(target.into(), 0, 13) | flag(repeat, 13) | put(id.into(), 16, 5), 7 << 12)
            }
            Cf::LoopEnd { target, id, pred_break } => (
                put(target.into(), 0, 13) | put(id.into(), 16, 5) | flag(pred_break.is_some(), 21),
                flag(pred_break == Some(true), 10) | 8 << 12,
            ),
            Cf::Call { target, cond } => {
                let (lo, hi) = encode_branch(target, cond);
                (lo, hi | 9 << 12)
            }
            Cf::Return => (0, 10 << 12),
            Cf::Jump { target, cond } => {
                let (lo, hi) = encode_branch(target, cond);
                (lo, hi | 11 << 12)
            }
            Cf::Alloc { kind, size, unserialized } => {
                (put(size.into(), 0, 3), flag(unserialized, 8) | put(kind as u32, 9, 2) | 12 << 12)
            }
            Cf::VsFetchDone => (0, 15 << 12),
        };
        u64::from(lo) | u64::from(hi) << 32
    }

    /// Splits a 96-bit word into its two control flow instructions.
    pub fn unpack(w: Words) -> [u64; 2] {
        [u64::from(w[0]) | u64::from(w[1] & 0xFFFF) << 32, u64::from(w[1] >> 16) | u64::from(w[2]) << 16]
    }

    pub fn pack(a: u64, b: u64) -> Words {
        [a as u32, (a >> 32) as u32 & 0xFFFF | (b as u32) << 16, (b >> 16) as u32]
    }
}

// ---------------------------------------------------------------------------------------------
// ALU

/// Side effect of an ALU operation besides its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    None,
    Address,
    Predicate,
    Kill,
}

pub struct VectorOp {
    pub name: &'static str,
    /// Components read from each source, as masks. Zero means the source is unused.
    pub reads: [u8; 3],
    pub effect: Effect,
}

const fn vop(name: &'static str, reads: [u8; 3], effect: Effect) -> VectorOp {
    VectorOp { name, reads, effect }
}

const V1: [u8; 3] = [15, 0, 0];
const V2: [u8; 3] = [15, 15, 0];
const V3: [u8; 3] = [15, 15, 15];

/// Vector opcodes, indexed by the 5-bit field. 30 and 31 are undefined.
pub const VECTOR_OPS: [VectorOp; 30] = [
    vop("add", V2, Effect::None),
    vop("mul", V2, Effect::None),
    vop("max", V2, Effect::None),
    vop("min", V2, Effect::None),
    vop("seq", V2, Effect::None),
    vop("sgt", V2, Effect::None),
    vop("sge", V2, Effect::None),
    vop("sne", V2, Effect::None),
    vop("frc", V1, Effect::None),
    vop("trunc", V1, Effect::None),
    vop("floor", V1, Effect::None),
    vop("mad", V3, Effect::None),
    vop("cndeq", V3, Effect::None),
    vop("cndge", V3, Effect::None),
    vop("cndgt", V3, Effect::None),
    vop("dp4", V2, Effect::None),
    vop("dp3", [7, 7, 0], Effect::None),
    vop("dp2add", [3, 3, 1], Effect::None),
    vop("cube", V2, Effect::None),
    vop("max4", V1, Effect::None),
    vop("setp_eq_push", [9, 9, 0], Effect::Predicate),
    vop("setp_ne_push", [9, 9, 0], Effect::Predicate),
    vop("setp_gt_push", [9, 9, 0], Effect::Predicate),
    vop("setp_ge_push", [9, 9, 0], Effect::Predicate),
    vop("kill_eq", V2, Effect::Kill),
    vop("kill_gt", V2, Effect::Kill),
    vop("kill_ge", V2, Effect::Kill),
    vop("kill_ne", V2, Effect::Kill),
    vop("dst", [6, 10, 0], Effect::None),
    vop("maxa", V2, Effect::Address),
];

pub const VOP_MAX: u8 = 2;
pub const SOP_MAXS: u8 = 5;
pub const SOP_MAXAS: u8 = 23;
pub const SOP_MAXASF: u8 = 24;
pub const VOP_MAXA: u8 = 29;
pub const SOP_RETAIN_PREV: u8 = 50;

/// Operand shape of a scalar operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarArgs {
    None,
    /// One component of source 3 (its W swizzle).
    A,
    /// Two components of source 3 (its W and X swizzles).
    Ab,
    /// A constant and a temporary register packed into source 3.
    ConstReg,
}

pub struct ScalarOp {
    pub name: &'static str,
    pub args: ScalarArgs,
    pub effect: Effect,
    pub reads_prev: bool,
}

const fn sop(name: &'static str, args: ScalarArgs, effect: Effect, reads_prev: bool) -> ScalarOp {
    ScalarOp { name, args, effect, reads_prev }
}

use ScalarArgs::{Ab, ConstReg, A};

/// Scalar opcodes, indexed by the 6-bit field. 41 and 51 to 63 are undefined.
pub const SCALAR_OPS: [ScalarOp; 51] = [
    sop("adds", Ab, Effect::None, false),
    sop("adds_prev", A, Effect::None, true),
    sop("muls", Ab, Effect::None, false),
    sop("muls_prev", A, Effect::None, true),
    sop("muls_prev2", Ab, Effect::None, true),
    sop("maxs", Ab, Effect::None, false),
    sop("mins", Ab, Effect::None, false),
    sop("seqs", A, Effect::None, false),
    sop("sgts", A, Effect::None, false),
    sop("sges", A, Effect::None, false),
    sop("snes", A, Effect::None, false),
    sop("frcs", A, Effect::None, false),
    sop("truncs", A, Effect::None, false),
    sop("floors", A, Effect::None, false),
    sop("exp", A, Effect::None, false),
    sop("logc", A, Effect::None, false),
    sop("log", A, Effect::None, false),
    sop("rcpc", A, Effect::None, false),
    sop("rcpf", A, Effect::None, false),
    sop("rcp", A, Effect::None, false),
    sop("rsqc", A, Effect::None, false),
    sop("rsqf", A, Effect::None, false),
    sop("rsq", A, Effect::None, false),
    sop("maxas", Ab, Effect::Address, false),
    sop("maxasf", Ab, Effect::Address, false),
    sop("subs", Ab, Effect::None, false),
    sop("subs_prev", A, Effect::None, true),
    sop("setp_eq", A, Effect::Predicate, false),
    sop("setp_ne", A, Effect::Predicate, false),
    sop("setp_gt", A, Effect::Predicate, false),
    sop("setp_ge", A, Effect::Predicate, false),
    sop("setp_inv", A, Effect::Predicate, false),
    sop("setp_pop", A, Effect::Predicate, false),
    sop("setp_clr", ScalarArgs::None, Effect::Predicate, false),
    sop("setp_rstr", A, Effect::Predicate, false),
    sop("kills_eq", A, Effect::Kill, false),
    sop("kills_gt", A, Effect::Kill, false),
    sop("kills_ge", A, Effect::Kill, false),
    sop("kills_ne", A, Effect::Kill, false),
    sop("kills_one", A, Effect::Kill, false),
    sop("sqrt", A, Effect::None, false),
    sop("", ScalarArgs::None, Effect::None, false),
    sop("mulsc", ConstReg, Effect::None, false),
    sop("mulsc", ConstReg, Effect::None, false),
    sop("addsc", ConstReg, Effect::None, false),
    sop("addsc", ConstReg, Effect::None, false),
    sop("subsc", ConstReg, Effect::None, false),
    sop("subsc", ConstReg, Effect::None, false),
    sop("sin", A, Effect::None, false),
    sop("cos", A, Effect::None, false),
    sop("retain_prev", ScalarArgs::None, Effect::None, true),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rel {
    None,
    Loop,
    Address,
}

/// An ALU source operand with its swizzle resolved to absolute components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Src {
    /// A temporary register, or else a float constant.
    pub temp: bool,
    pub reg: u8,
    pub rel: Rel,
    pub neg: bool,
    pub abs: bool,
    pub swz: [u8; 4],
}

/// Swizzles in ALU words are stored relative to the component they feed.
pub fn swizzle_to_abs(raw: u8) -> [u8; 4] {
    std::array::from_fn(|i| ((raw >> (2 * i)) + i as u8) & 3)
}

pub fn swizzle_from_abs(swz: [u8; 4]) -> u8 {
    (0..4).fold(0, |raw, i| raw | (swz[i].wrapping_sub(i as u8) & 3) << (2 * i))
}

/// A co-issued vector and scalar ALU instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alu {
    pub vdst: u8,
    pub vdst_rel: bool,
    pub abs_const: bool,
    pub sdst: u8,
    pub sdst_rel: bool,
    pub export: bool,
    pub vmask: u8,
    pub smask: u8,
    pub vclamp: bool,
    pub sclamp: bool,
    pub sop: u8,
    pub swz: [u8; 3],
    pub neg: [bool; 3],
    pub pred: Option<bool>,
    /// The predicate value bit of an instruction that is not predicated.
    pub stray_pred_value: bool,
    pub const_a0: bool,
    pub const_rel: [bool; 2],
    pub reg: [u8; 3],
    pub temp: [bool; 3],
    pub vop: u8,
}

impl Alu {
    /// The encoding both halves start from: `max r0.____, r0, r0` with `retain_prev`.
    pub const IDLE: Alu = Alu {
        vdst: 0,
        vdst_rel: false,
        abs_const: false,
        sdst: 0,
        sdst_rel: false,
        export: false,
        vmask: 0,
        smask: 0,
        vclamp: false,
        sclamp: false,
        sop: SOP_RETAIN_PREV,
        swz: [0; 3],
        neg: [false; 3],
        pred: None,
        stray_pred_value: false,
        const_a0: false,
        const_rel: [false; 2],
        reg: [0; 3],
        temp: [true; 3],
        vop: VOP_MAX,
    };

    pub fn decode(w: Words) -> Alu {
        let [a, b, c] = w;
        Alu {
            vdst: get(a, 0, 6) as u8,
            vdst_rel: bit(a, 6),
            abs_const: bit(a, 7),
            sdst: get(a, 8, 6) as u8,
            sdst_rel: bit(a, 14),
            export: bit(a, 15),
            vmask: get(a, 16, 4) as u8,
            smask: get(a, 20, 4) as u8,
            vclamp: bit(a, 24),
            sclamp: bit(a, 25),
            sop: get(a, 26, 6) as u8,
            swz: [get(b, 16, 8) as u8, get(b, 8, 8) as u8, get(b, 0, 8) as u8],
            neg: [bit(b, 26), bit(b, 25), bit(b, 24)],
            pred: bit(b, 28).then(|| bit(b, 27)),
            stray_pred_value: !bit(b, 28) && bit(b, 27),
            const_a0: bit(b, 29),
            const_rel: [bit(b, 31), bit(b, 30)],
            reg: [get(c, 16, 8) as u8, get(c, 8, 8) as u8, get(c, 0, 8) as u8],
            vop: get(c, 24, 5) as u8,
            temp: [bit(c, 31), bit(c, 30), bit(c, 29)],
        }
    }

    pub fn encode(&self) -> Words {
        let pred_value = self.pred.unwrap_or(self.stray_pred_value);
        [
            put(self.vdst.into(), 0, 6)
                | flag(self.vdst_rel, 6)
                | flag(self.abs_const, 7)
                | put(self.sdst.into(), 8, 6)
                | flag(self.sdst_rel, 14)
                | flag(self.export, 15)
                | put(self.vmask.into(), 16, 4)
                | put(self.smask.into(), 20, 4)
                | flag(self.vclamp, 24)
                | flag(self.sclamp, 25)
                | put(self.sop.into(), 26, 6),
            u32::from(self.swz[2])
                | u32::from(self.swz[1]) << 8
                | u32::from(self.swz[0]) << 16
                | flag(self.neg[2], 24)
                | flag(self.neg[1], 25)
                | flag(self.neg[0], 26)
                | flag(pred_value, 27)
                | flag(self.pred.is_some(), 28)
                | flag(self.const_a0, 29)
                | flag(self.const_rel[1], 30)
                | flag(self.const_rel[0], 31),
            u32::from(self.reg[2])
                | u32::from(self.reg[1]) << 8
                | u32::from(self.reg[0]) << 16
                | put(self.vop.into(), 24, 5)
                | flag(self.temp[2], 29)
                | flag(self.temp[1], 30)
                | flag(self.temp[0], 31),
        ]
    }

    /// `None` for the undefined opcodes.
    pub fn vector_op(&self) -> Option<&'static VectorOp> {
        VECTOR_OPS.get(usize::from(self.vop))
    }

    pub fn scalar_op(&self) -> Option<&'static ScalarOp> {
        SCALAR_OPS.get(usize::from(self.sop)).filter(|op| !op.name.is_empty())
    }

    /// Which of the two constant addressing bits source `i` uses: the first constant operand takes
    /// bit 0, any later one bit 1.
    pub fn const_rel_slot(&self, i: usize) -> usize {
        usize::from(!self.temp[..i].iter().all(|&t| t))
    }

    fn const_rel(&self, i: usize) -> Rel {
        match (self.const_rel[self.const_rel_slot(i)], self.const_a0) {
            (false, _) => Rel::None,
            (true, true) => Rel::Address,
            (true, false) => Rel::Loop,
        }
    }

    /// Source operand `i` (0 to 2).
    pub fn src(&self, i: usize) -> Src {
        let swz = swizzle_to_abs(self.swz[i]);
        if self.temp[i] {
            Src {
                temp: true,
                reg: self.reg[i] & 0x3F,
                rel: if self.reg[i] & 0x40 != 0 { Rel::Loop } else { Rel::None },
                neg: self.neg[i],
                abs: self.reg[i] & 0x80 != 0,
                swz,
            }
        } else {
            Src {
                temp: false,
                reg: self.reg[i],
                rel: self.const_rel(i),
                neg: self.neg[i],
                abs: self.abs_const,
                swz,
            }
        }
    }

    /// Scalar operands as (source, component). `a` comes first, then `b`.
    pub fn scalar_args(&self) -> Vec<(Src, u8)> {
        let Some(op) = self.scalar_op() else { return Vec::new() };
        let src = self.src(2);
        match op.args {
            ScalarArgs::None => Vec::new(),
            A => vec![(src, src.swz[3])],
            Ab => vec![(src, src.swz[3]), (src, src.swz[0])],
            ConstReg => {
                let constant =
                    Src { temp: false, reg: self.reg[2], rel: self.const_rel(2), abs: self.abs_const, ..src };
                let temp = Src {
                    temp: true,
                    reg: self.sop & 1 | u8::from(self.temp[2]) << 1 | self.swz[2] & 0x3C,
                    rel: Rel::None,
                    ..constant
                };
                vec![(constant, src.swz[3]), (temp, src.swz[0])]
            }
        }
    }

    /// Components written by the vector half.
    pub fn vector_writes(&self) -> u8 {
        if self.export {
            self.vmask & !self.smask
        } else {
            self.vmask
        }
    }

    /// Components written by the scalar half.
    pub fn scalar_writes(&self) -> u8 {
        if self.export {
            self.smask & !self.vmask
        } else {
            self.smask
        }
    }

    /// Exports can write the constant 1 (both masks set).
    pub fn const1_writes(&self) -> u8 {
        if self.export {
            self.vmask & self.smask
        } else {
            0
        }
    }

    /// Exports can write the constant 0 (neither mask set, `scalar_dest_rel` set).
    pub fn const0_writes(&self) -> u8 {
        if self.export && self.sdst_rel {
            !(self.vmask | self.smask) & 15
        } else {
            0
        }
    }

    /// Whether the vector half does anything.
    pub fn vector_active(&self) -> bool {
        self.vector_writes() != 0 || self.vector_op().is_none_or(|op| op.effect != Effect::None)
    }

    /// Whether the scalar half does anything. Everything but `retain_prev` updates `ps`.
    pub fn scalar_active(&self) -> bool {
        self.scalar_writes() != 0 || self.sop != SOP_RETAIN_PREV
    }

    /// Components of source `i` that the vector half really needs.
    pub fn vector_reads(&self, i: usize) -> u8 {
        let Some(op) = self.vector_op() else { return 0 };
        let used = self.vector_writes();
        let any = |mask: u8| if used != 0 { mask } else { 0 };
        let needed = match op.name {
            "dp4" | "max4" | "cube" | "dp3" | "dp2add" => any(15),
            "setp_eq_push" | "setp_ne_push" | "setp_gt_push" | "setp_ge_push" => 8 | any(1),
            "kill_eq" | "kill_gt" | "kill_ge" | "kill_ne" => 15,
            "maxa" if i == 0 => used | 8,
            _ => used,
        };
        needed & op.reads[i]
    }
}

// ---------------------------------------------------------------------------------------------
// Fetch

/// Vertex formats with their component count and size in dwords.
pub const VERTEX_FORMATS: [(u8, &str, u8, u8); 15] = [
    (6, "FMT_8_8_8_8", 4, 1),
    (7, "FMT_2_10_10_10", 4, 1),
    (16, "FMT_10_11_11", 3, 1),
    (17, "FMT_11_11_10", 3, 1),
    (25, "FMT_16_16", 2, 1),
    (26, "FMT_16_16_16_16", 4, 2),
    (31, "FMT_16_16_FLOAT", 2, 1),
    (32, "FMT_16_16_16_16_FLOAT", 4, 2),
    (33, "FMT_32", 1, 1),
    (34, "FMT_32_32", 2, 2),
    (35, "FMT_32_32_32_32", 4, 4),
    (36, "FMT_32_FLOAT", 1, 1),
    (37, "FMT_32_32_FLOAT", 2, 2),
    (38, "FMT_32_32_32_32_FLOAT", 4, 4),
    (57, "FMT_32_32_32_FLOAT", 3, 3),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexFetch {
    pub src: u8,
    pub src_rel: bool,
    pub dst: u8,
    pub dst_rel: bool,
    /// Always set in valid code.
    pub must_be_one: bool,
    /// Vertex fetch constant, 0 to 95 (or up to 127 in malformed code).
    pub slot: u8,
    pub prefetch: u8,
    pub src_swz: u8,
    /// Three bits per component: 0-3 xyzw, 4 zero, 5 one, 7 keep.
    pub dst_swz: u16,
    pub signed: bool,
    /// Integer rather than normalized.
    pub integer: bool,
    pub signed_rf: bool,
    pub index_rounded: bool,
    pub format: u8,
    pub reserved: u8,
    pub exp_adjust: i8,
    pub mini: bool,
    pub pred: Option<bool>,
    pub stray_pred_value: bool,
    /// In dwords.
    pub stride: u8,
    /// In dwords.
    pub offset: i32,
}

impl VertexFetch {
    pub fn decode(w: Words) -> VertexFetch {
        let [a, b, c] = w;
        VertexFetch {
            src: get(a, 5, 6) as u8,
            src_rel: bit(a, 11),
            dst: get(a, 12, 6) as u8,
            dst_rel: bit(a, 18),
            must_be_one: bit(a, 19),
            slot: (get(a, 20, 5) * 3 + get(a, 25, 2)) as u8,
            prefetch: get(a, 27, 3) as u8,
            src_swz: get(a, 30, 2) as u8,
            dst_swz: get(b, 0, 12) as u16,
            signed: bit(b, 12),
            integer: bit(b, 13),
            signed_rf: bit(b, 14),
            index_rounded: bit(b, 15),
            format: get(b, 16, 6) as u8,
            reserved: get(b, 22, 2) as u8,
            exp_adjust: sign_extend(get(b, 24, 6), 6) as i8,
            mini: bit(b, 30),
            pred: bit(b, 31).then(|| bit(c, 31)),
            stray_pred_value: !bit(b, 31) && bit(c, 31),
            stride: get(c, 0, 8) as u8,
            offset: sign_extend(get(c, 8, 23), 23),
        }
    }

    /// The slot is stored as `index * 3 + select`. Select 3 aliases select 0 of the next index, so
    /// it is the one field that does not survive decoding; the disassembler keeps it as residue.
    pub fn encode(&self) -> Words {
        let (index, select) =
            if self.slot < 96 { (self.slot / 3, self.slot % 3) } else { (31, self.slot - 93) };
        [
            put(self.src.into(), 5, 6)
                | flag(self.src_rel, 11)
                | put(self.dst.into(), 12, 6)
                | flag(self.dst_rel, 18)
                | flag(self.must_be_one, 19)
                | put(index.into(), 20, 5)
                | put(select.into(), 25, 2)
                | put(self.prefetch.into(), 27, 3)
                | put(self.src_swz.into(), 30, 2),
            put(self.dst_swz.into(), 0, 12)
                | flag(self.signed, 12)
                | flag(self.integer, 13)
                | flag(self.signed_rf, 14)
                | flag(self.index_rounded, 15)
                | put(self.format.into(), 16, 6)
                | put(self.reserved.into(), 22, 2)
                | put(self.exp_adjust as u32, 24, 6)
                | flag(self.mini, 30)
                | flag(self.pred.is_some(), 31),
            put(self.stride.into(), 0, 8)
                | put(self.offset as u32, 8, 23)
                | flag(self.pred.unwrap_or(self.stray_pred_value), 31),
        ]
    }

    /// Name, component count and size in dwords of the data format.
    pub fn format_info(&self) -> Option<(&'static str, u8, u8)> {
        VERTEX_FORMATS.iter().find(|f| f.0 == self.format).map(|f| (f.1, f.2, f.3))
    }
}

/// Texture instructions by opcode.
pub const TEXTURE_OPS: [(u8, &str); 8] = [
    (1, "tfetch"),
    (16, "getBCF"),
    (17, "getCompTexLOD"),
    (18, "getGradients"),
    (19, "getWeights"),
    (24, "setTexLOD"),
    (25, "setGradientH"),
    (26, "setGradientV"),
];

pub const TEX_FETCH: u8 = 1;
pub const TEX_GET_BCF: u8 = 16;
pub const TEX_GET_LOD: u8 = 17;
pub const TEX_GET_GRADIENTS: u8 = 18;
pub const TEX_GET_WEIGHTS: u8 = 19;
pub const TEX_SET_LOD: u8 = 24;
pub const TEX_SET_GRAD_H: u8 = 25;
pub const TEX_SET_GRAD_V: u8 = 26;

pub const DIM_NAMES: [&str; 4] = ["1D", "2D", "3D", "Cube"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureFetch {
    pub op: u8,
    pub src: u8,
    pub src_rel: bool,
    pub dst: u8,
    pub dst_rel: bool,
    pub valid_only: bool,
    pub slot: u8,
    pub unnormalized: bool,
    /// Two bits per component, absolute.
    pub src_swz: u8,
    pub dst_swz: u16,
    pub mag: u8,
    pub min: u8,
    pub mip: u8,
    pub aniso: u8,
    pub arbitrary: u8,
    pub vol_mag: u8,
    pub vol_min: u8,
    pub computed_lod: bool,
    pub register_lod: bool,
    pub reserved_b: bool,
    pub pred: Option<bool>,
    pub stray_pred_value: bool,
    pub register_gradients: bool,
    pub sample_center: bool,
    /// In sixteenths.
    pub lod_bias: i8,
    pub reserved_c: u8,
    /// Index into [`DIM_NAMES`].
    pub dim: u8,
    /// In half texels.
    pub offset: [i8; 3],
}

impl TextureFetch {
    /// Everything left to the fetch constant, as the assembler does when no attribute is given.
    pub const DEFAULT: TextureFetch = TextureFetch {
        op: TEX_FETCH,
        src: 0,
        src_rel: false,
        dst: 0,
        dst_rel: false,
        valid_only: true,
        slot: 0,
        unnormalized: false,
        src_swz: 0b10_01_00,
        dst_swz: 0o3210,
        mag: 3,
        min: 3,
        mip: 3,
        aniso: 7,
        arbitrary: 7,
        vol_mag: 3,
        vol_min: 3,
        computed_lod: true,
        register_lod: false,
        reserved_b: false,
        pred: None,
        stray_pred_value: false,
        register_gradients: false,
        sample_center: true,
        lod_bias: 0,
        reserved_c: 0,
        dim: 1,
        offset: [0; 3],
    };

    pub fn decode(w: Words) -> TextureFetch {
        let [a, b, c] = w;
        let offset = |at| sign_extend(get(c, at, 5), 5) as i8;
        TextureFetch {
            op: get(a, 0, 5) as u8,
            src: get(a, 5, 6) as u8,
            src_rel: bit(a, 11),
            dst: get(a, 12, 6) as u8,
            dst_rel: bit(a, 18),
            valid_only: bit(a, 19),
            slot: get(a, 20, 5) as u8,
            unnormalized: bit(a, 25),
            src_swz: get(a, 26, 6) as u8,
            dst_swz: get(b, 0, 12) as u16,
            mag: get(b, 12, 2) as u8,
            min: get(b, 14, 2) as u8,
            mip: get(b, 16, 2) as u8,
            aniso: get(b, 18, 3) as u8,
            arbitrary: get(b, 21, 3) as u8,
            vol_mag: get(b, 24, 2) as u8,
            vol_min: get(b, 26, 2) as u8,
            computed_lod: bit(b, 28),
            register_lod: bit(b, 29),
            reserved_b: bit(b, 30),
            pred: bit(b, 31).then(|| bit(c, 31)),
            stray_pred_value: !bit(b, 31) && bit(c, 31),
            register_gradients: bit(c, 0),
            sample_center: bit(c, 1),
            lod_bias: sign_extend(get(c, 2, 7), 7) as i8,
            reserved_c: get(c, 9, 5) as u8,
            dim: get(c, 14, 2) as u8,
            offset: [offset(16), offset(21), offset(26)],
        }
    }

    pub fn encode(&self) -> Words {
        [
            put(self.op.into(), 0, 5)
                | put(self.src.into(), 5, 6)
                | flag(self.src_rel, 11)
                | put(self.dst.into(), 12, 6)
                | flag(self.dst_rel, 18)
                | flag(self.valid_only, 19)
                | put(self.slot.into(), 20, 5)
                | flag(self.unnormalized, 25)
                | put(self.src_swz.into(), 26, 6),
            put(self.dst_swz.into(), 0, 12)
                | put(self.mag.into(), 12, 2)
                | put(self.min.into(), 14, 2)
                | put(self.mip.into(), 16, 2)
                | put(self.aniso.into(), 18, 3)
                | put(self.arbitrary.into(), 21, 3)
                | put(self.vol_mag.into(), 24, 2)
                | put(self.vol_min.into(), 26, 2)
                | flag(self.computed_lod, 28)
                | flag(self.register_lod, 29)
                | flag(self.reserved_b, 30)
                | flag(self.pred.is_some(), 31),
            flag(self.register_gradients, 0)
                | flag(self.sample_center, 1)
                | put(self.lod_bias as u32, 2, 7)
                | put(self.reserved_c.into(), 9, 5)
                | put(self.dim.into(), 14, 2)
                | put(self.offset[0] as u32, 16, 5)
                | put(self.offset[1] as u32, 21, 5)
                | put(self.offset[2] as u32, 26, 5)
                | flag(self.pred.unwrap_or(self.stray_pred_value), 31),
        ]
    }

    pub fn op_name(&self) -> Option<&'static str> {
        TEXTURE_OPS.iter().find(|op| op.0 == self.op).map(|op| op.1)
    }

    /// `setTexLOD` and the gradient setters write fetch state, not a register.
    pub fn has_dest(&self) -> bool {
        self.op < TEX_SET_LOD
    }

    /// Components of the source register the instruction reads, in order.
    pub fn src_components(&self) -> usize {
        match self.op {
            TEX_GET_GRADIENTS => 2,
            TEX_SET_LOD => 1,
            TEX_SET_GRAD_H | TEX_SET_GRAD_V => 3,
            _ => [1, 2, 3, 3][usize::from(self.dim)],
        }
    }

    /// Components of the source register read, as a mask.
    pub fn src_mask(&self) -> u8 {
        (0..self.src_components()).fold(0, |m, i| m | 1 << (self.src_swz >> (2 * i) & 3))
    }
}

/// Registers written by a fetch destination swizzle (everything but "keep").
pub fn fetch_write_mask(dst_swz: u16) -> u8 {
    (0..4).fold(0, |m, i| m | u8::from(dst_swz >> (3 * i) & 7 < 6) << i)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instr {
    Alu(Alu),
    Vertex(VertexFetch),
    Texture(TextureFetch),
    /// A word whose opcode is undefined.
    Unknown {
        fetch: bool,
    },
}

impl Instr {
    pub fn decode(words: Words, fetch: bool) -> Instr {
        if !fetch {
            let alu = Alu::decode(words);
            if alu.vector_op().is_none() || alu.scalar_op().is_none() {
                return Instr::Unknown { fetch };
            }
            return Instr::Alu(alu);
        }
        if words[0] & 31 == 0 {
            return Instr::Vertex(VertexFetch::decode(words));
        }
        let tex = TextureFetch::decode(words);
        if tex.op_name().is_none() {
            return Instr::Unknown { fetch };
        }
        Instr::Texture(tex)
    }

    pub fn pred(&self) -> Option<bool> {
        match self {
            Instr::Alu(i) => i.pred,
            Instr::Vertex(i) => i.pred,
            Instr::Texture(i) => i.pred,
            Instr::Unknown { .. } => None,
        }
    }
}

// Export registers.
pub const EXPORT_ADDRESS: u8 = 32;
pub const EXPORT_DATA0: u8 = 33;
pub const EXPORT_DEPTH: u8 = 61;
pub const EXPORT_POSITION: u8 = 62;
pub const EXPORT_POINT: u8 = 63;
