//! Xbox 360 Xenos shader microcode tools.
//!
//! The pipeline is [`program::Program`] (bytes to instructions), [`disasm`] and [`asm`] (text both
//! ways, without loss), [`analysis`], [`lint`] and [`transpile`]. None of it depends on a GPU.

pub mod analysis;
pub mod asm;
pub mod disasm;
pub mod isa;
pub mod lint;
pub mod presets;
pub mod program;
pub mod report;
pub mod transpile;

pub use asm::assemble;
pub use disasm::disassemble;
pub use program::{DecodeError, Program, Stage};
