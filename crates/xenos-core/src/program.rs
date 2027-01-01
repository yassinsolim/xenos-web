//! Turning bytes into a [`Program`]: raw microcode, hex text and shader containers.

use crate::isa::{Cf, Exec, Instr, Words};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Vertex,
    Pixel,
}

/// Constants the shader was compiled with. They are not part of the microcode itself: containers
/// carry them in a definition table and assembly source in `def` lines.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Defs {
    pub floats: BTreeMap<u8, [f32; 4]>,
    /// Loop constants as count, start, step.
    pub loops: BTreeMap<u8, [i32; 3]>,
    pub bools: BTreeMap<u8, bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CfSlot {
    pub cf: Cf,
    pub raw: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Cf,
    Instr {
        /// Index of the 96-bit word.
        slot: usize,
        serialize: bool,
        instr: Instr,
    },
}

/// An entry of the listing: a control flow instruction or an instruction of its clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Node {
    /// Index of the control flow instruction this belongs to.
    pub cf: usize,
    pub kind: NodeKind,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub stage: Stage,
    pub words: Vec<Words>,
    pub cfs: Vec<CfSlot>,
    /// Every control flow instruction followed by its clause. Node indices are the "IR index" used
    /// by the disassembly, the analysis, the linter and the source maps.
    pub nodes: Vec<Node>,
    pub defs: Defs,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    Empty,
    /// Length in bytes is not a multiple of 12.
    Misaligned(usize),
    /// More words than a 12-bit address can reach.
    TooLarge(usize),
    ClauseInControlFlow {
        cf: usize,
        addr: usize,
    },
    ClauseOutOfBounds {
        cf: usize,
        addr: usize,
        count: usize,
        len: usize,
    },
    /// The sequence field only describes six instructions.
    ClauseTooLong {
        cf: usize,
        count: usize,
    },
    BranchOutOfBounds {
        cf: usize,
        target: usize,
        len: usize,
    },
    Container(&'static str),
    Hex(String),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Empty => write!(f, "no microcode"),
            DecodeError::Misaligned(n) => {
                write!(f, "{n} bytes is not a whole number of 12-byte instruction words")
            }
            DecodeError::TooLarge(n) => {
                write!(f, "{n} instruction words; a shader can address at most {MAX_WORDS}")
            }
            DecodeError::ClauseInControlFlow { cf, addr } => {
                write!(f, "control flow {cf}: clause at word {addr} overlaps the control flow section")
            }
            DecodeError::ClauseOutOfBounds { cf, addr, count, len } => write!(
                f,
                "control flow {cf}: clause at words {addr}..{} ends past the last word ({len})",
                addr + count
            ),
            DecodeError::ClauseTooLong { cf, count } => {
                write!(f, "control flow {cf}: clause of {count} instructions; the limit is 6")
            }
            DecodeError::BranchOutOfBounds { cf, target, len } => write!(
                f,
                "control flow {cf}: target {target} is past the last control flow instruction ({len})"
            ),
            DecodeError::Container(what) => write!(f, "shader container: {what}"),
            DecodeError::Hex(what) => write!(f, "hex: {what}"),
        }
    }
}

impl std::error::Error for DecodeError {}

pub const MAX_WORDS: usize = 4096 + 6;

/// Instructions per clause that the sequence field can describe.
pub const MAX_CLAUSE: usize = 6;

/// Number of 96-bit words in the control flow section. It ends where the first clause starts, or
/// after the first ending instruction when no clause has instructions.
fn control_flow_words(words: &[Words]) -> usize {
    let mut bound = words.len();
    let mut ended = None;
    for (i, &w) in words.iter().enumerate() {
        if i >= bound {
            break;
        }
        for raw in Cf::unpack(w) {
            if let Cf::Exec(e) = Cf::decode(raw) {
                if e.count > 0 {
                    bound = bound.min(usize::from(e.addr)).max(i + 1);
                }
                if e.end && ended.is_none() {
                    ended = Some(i + 1);
                }
            }
        }
    }
    if bound == words.len() {
        ended.unwrap_or(bound)
    } else {
        bound
    }
}

impl Program {
    pub fn from_words(words: Vec<Words>, stage: Option<Stage>) -> Result<Program, DecodeError> {
        if words.is_empty() {
            return Err(DecodeError::Empty);
        }
        if words.len() > MAX_WORDS {
            return Err(DecodeError::TooLarge(words.len()));
        }
        let cf_words = control_flow_words(&words);
        let cfs: Vec<CfSlot> = words[..cf_words]
            .iter()
            .flat_map(|&w| Cf::unpack(w))
            .map(|raw| CfSlot { cf: Cf::decode(raw), raw })
            .collect();
        let mut nodes = Vec::with_capacity(words.len() + cfs.len());
        for (cf, slot) in cfs.iter().enumerate() {
            nodes.push(Node { cf, kind: NodeKind::Cf });
            match slot.cf {
                Cf::Exec(Exec { addr, count, seq, .. }) if count > 0 => {
                    let (addr, count) = (usize::from(addr), usize::from(count));
                    if count > MAX_CLAUSE {
                        return Err(DecodeError::ClauseTooLong { cf, count });
                    }
                    if addr < cf_words {
                        return Err(DecodeError::ClauseInControlFlow { cf, addr });
                    }
                    if addr + count > words.len() {
                        let len = words.len();
                        return Err(DecodeError::ClauseOutOfBounds { cf, addr, count, len });
                    }
                    for i in 0..count {
                        let bits = seq >> (2 * i);
                        let instr = Instr::decode(words[addr + i], bits & 1 != 0);
                        nodes.push(Node {
                            cf,
                            kind: NodeKind::Instr { slot: addr + i, serialize: bits & 2 != 0, instr },
                        });
                    }
                }
                Cf::LoopStart { target, .. }
                | Cf::LoopEnd { target, .. }
                | Cf::Call { target, .. }
                | Cf::Jump { target, .. }
                    if usize::from(target) > cfs.len() =>
                {
                    let (target, len) = (target.into(), cfs.len());
                    return Err(DecodeError::BranchOutOfBounds { cf, target, len });
                }
                _ => {}
            }
        }
        let mut program = Program { stage: Stage::Pixel, words, cfs, nodes, defs: Defs::default() };
        program.stage = stage.unwrap_or_else(|| program.guess_stage());
        Ok(program)
    }

    /// Raw big-endian microcode, or a shader container.
    pub fn from_bytes(bytes: &[u8], stage: Option<Stage>) -> Result<Program, DecodeError> {
        if is_container(bytes) {
            return from_container(bytes);
        }
        if !bytes.len().is_multiple_of(12) {
            return Err(DecodeError::Misaligned(bytes.len()));
        }
        Program::from_words(bytes_to_words(bytes), stage)
    }

    /// Raw microcode does not say which stage it is for. Position allocation, vertex fetches and
    /// position exports only make sense in a vertex shader.
    fn guess_stage(&self) -> Stage {
        use crate::isa::{AllocKind, EXPORT_POSITION};
        let vertex = self
            .cfs
            .iter()
            .any(|s| matches!(s.cf, Cf::VsFetchDone | Cf::Alloc { kind: AllocKind::Position, .. }))
            || self.instrs().any(|(_, i)| match i {
                Instr::Vertex(_) => true,
                Instr::Alu(a) => a.export && a.vdst >= EXPORT_POSITION,
                _ => false,
            });
        if vertex {
            Stage::Vertex
        } else {
            Stage::Pixel
        }
    }

    /// Instructions of all clauses with their node index.
    pub fn instrs(&self) -> impl Iterator<Item = (usize, &Instr)> {
        self.nodes.iter().enumerate().filter_map(|(i, n)| match &n.kind {
            NodeKind::Instr { instr, .. } => Some((i, instr)),
            NodeKind::Cf => None,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        words_to_bytes(&self.words)
    }
}

pub fn bytes_to_words(bytes: &[u8]) -> Vec<Words> {
    bytes.as_chunks::<12>().0.iter().map(|c| std::array::from_fn(|i| be32(c, i * 4).unwrap_or(0))).collect()
}

pub fn words_to_bytes(words: &[Words]) -> Vec<u8> {
    words.iter().flatten().flat_map(|d| d.to_be_bytes()).collect()
}

fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    let chunk = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes(chunk.try_into().ok()?))
}

/// Parses hex text: any mix of whitespace, commas, `0x` prefixes and `;`, `#` or `//` comments.
pub fn parse_hex(text: &str) -> Result<Vec<u8>, DecodeError> {
    let mut digits = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split([';', '#']).next().unwrap_or("");
        let line = line.split("//").next().unwrap_or("");
        for token in line.split(|c: char| c.is_whitespace() || c == ',') {
            let token = token.trim_start_matches("0x").trim_start_matches("0X");
            for c in token.chars() {
                let digit = c
                    .to_digit(16)
                    .ok_or_else(|| DecodeError::Hex(format!("line {}: '{c}' is not a hex digit", n + 1)))?;
                digits.push(digit as u8);
            }
        }
    }
    if digits.len() % 2 != 0 {
        return Err(DecodeError::Hex(format!("odd number of digits ({})", digits.len())));
    }
    Ok(digits.as_chunks::<2>().0.iter().map(|p| p[0] << 4 | p[1]).collect())
}

/// One instruction word per line.
pub fn format_hex(words: &[Words]) -> String {
    words.iter().map(|w| format!("{:08X} {:08X} {:08X}\n", w[0], w[1], w[2])).collect()
}

const CONTAINER_MAGIC: u32 = 0x102A_1100;

pub fn is_container(bytes: &[u8]) -> bool {
    be32(bytes, 0).is_some_and(|flags| flags & 0xFFFF_FF00 == CONTAINER_MAGIC)
}

/// The container the Xbox 360 shader compiler writes, as described by XenosRecomp: a header, a
/// virtual part with the tables and a physical part with literal constants and microcode.
fn from_container(bytes: &[u8]) -> Result<Program, DecodeError> {
    let err = DecodeError::Container;
    let word = |at: usize| be32(bytes, at).ok_or(err("truncated header"));
    let stage = if word(0)? & 1 == 0 { Stage::Pixel } else { Stage::Vertex };
    let physical = word(4)? as usize;
    let def_table = word(20)? as usize;
    let shader = word(24)? as usize;
    let header = |at: usize| be32(bytes, shader.saturating_add(at)).ok_or(err("bad shader offset"));
    let start = physical.saturating_add(header(0)? as usize);
    let size = header(4)? as usize;
    let code = bytes.get(start..start.saturating_add(size)).ok_or(err("microcode lies outside the file"))?;
    if !code.len().is_multiple_of(12) {
        return Err(DecodeError::Misaligned(code.len()));
    }
    let mut program = Program::from_words(bytes_to_words(code), Some(stage))?;
    if def_table != 0 {
        program.defs =
            container_defs(bytes, def_table, physical, stage).ok_or(err("bad definition table"))?;
    }
    Ok(program)
}

/// Register number of loop constant 0 in a definition table.
const LOOP_REGISTER_BASE: u32 = 8992;

fn container_defs(bytes: &[u8], table: usize, physical: usize, stage: Stage) -> Option<Defs> {
    let mut defs = Defs::default();
    let base = if stage == Stage::Pixel { 256 } else { 0 };
    let mut at = table.checked_add(20)?;
    loop {
        let entry = be32(bytes, at)?;
        if entry == 0 {
            break;
        }
        let (first, count) = (entry >> 16, entry & 0xFFFF);
        let data = physical.checked_add(be32(bytes, at + 4)? as usize)?;
        for i in 0..count.div_ceil(4) {
            let mut value = [0f32; 4];
            for (c, v) in value.iter_mut().enumerate() {
                *v = f32::from_bits(be32(bytes, data.checked_add(i as usize * 16 + c * 4)?)?);
            }
            let index = (first + i).checked_sub(base)?;
            defs.floats.insert(u8::try_from(index).ok()?, value);
        }
        at += 8;
    }
    at += 4;
    loop {
        let entry = be32(bytes, at)?;
        if entry == 0 {
            break;
        }
        let (first, count) = (entry >> 16, entry & 0xFFFF);
        for i in 0..count {
            let v = be32(bytes, at + 4 + i as usize * 4)?;
            let index = first.checked_sub(LOOP_REGISTER_BASE)? / 4 + i;
            let value = [(v & 255) as i32, (v >> 8 & 255) as i32, i32::from((v >> 16) as u8 as i8)];
            defs.loops.insert(u8::try_from(index).ok()?, value);
        }
        at += 4 + count as usize * 4;
    }
    Some(defs)
}
