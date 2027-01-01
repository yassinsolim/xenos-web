//! Everything a front end shows about one shader, and input detection shared by the command line
//! and the browser.

use crate::analysis::{analyze, Analysis};
use crate::asm::{assemble, AsmError};
use crate::disasm::{disassemble, lines, Line};
use crate::lint::{lint, x1_cost_ms, Finding, Workload, BACKENDS};
use crate::program::{format_hex, is_container, parse_hex, DecodeError, Defs, Program, Stage};
use crate::transpile::{transpile, Options, Output, Target};
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Settings {
    pub options: Options,
    pub workload: Workload,
}

#[derive(Clone, Debug, Serialize)]
pub struct Targets {
    pub wgsl: Output,
    pub glsl: Output,
    pub glsl450: Output,
    pub hlsl: Output,
}

#[derive(Clone, Debug, Serialize)]
pub struct Findings {
    pub turnip: Vec<Finding>,
    pub nvk: Vec<Finding>,
    pub metal: Vec<Finding>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub stage: Stage,
    /// Assembly that gives back exactly the same words.
    pub source: String,
    pub hex: String,
    pub defs: Defs,
    pub lines: Vec<Line>,
    pub analysis: Analysis,
    pub targets: Targets,
    /// The WebGL2 shader with the counters of the cost overlay.
    pub preview: Output,
    pub lint: Findings,
    /// Best-case milliseconds of a full-screen pass on a handheld Tegra X1: ALU and texture.
    pub x1_ms: (f64, f64),
}

pub fn inspect(program: &Program, settings: &Settings) -> Report {
    let analysis = analyze(program);
    let to = |target| transpile(program, target, settings.options);
    let [turnip, nvk, metal] = BACKENDS.map(|b| lint(program, b, settings.workload));
    Report {
        stage: program.stage,
        source: disassemble(program),
        hex: format_hex(&program.words),
        defs: program.defs.clone(),
        lines: lines(program),
        targets: Targets {
            wgsl: to(Target::Wgsl),
            glsl: to(Target::Glsl),
            glsl450: to(Target::Glsl450),
            hlsl: to(Target::Hlsl),
        },
        preview: transpile(program, Target::Glsl, Options { instrument: true, ..settings.options }),
        lint: Findings { turnip, nvk, metal },
        x1_ms: x1_cost_ms(program, &analysis, &settings.workload),
        analysis,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    Decode(DecodeError),
    Assemble(Vec<AsmError>),
}

impl LoadError {
    /// Messages with the source line they belong to, 0 for none.
    pub fn messages(&self) -> Vec<AsmError> {
        match self {
            LoadError::Decode(e) => vec![AsmError { line: 0, message: e.to_string() }],
            LoadError::Assemble(errors) => errors.clone(),
        }
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, e) in self.messages().iter().enumerate() {
            let gap = if i == 0 { "" } else { "\n" };
            match e.line {
                0 => write!(f, "{gap}{}", e.message)?,
                _ => write!(f, "{gap}{e}")?,
            }
        }
        Ok(())
    }
}

impl std::error::Error for LoadError {}

/// Reads a file of any supported kind: a shader container, raw microcode, a hex dump or assembly.
pub fn load(bytes: &[u8], stage: Option<Stage>) -> Result<Program, LoadError> {
    if !is_container(bytes) {
        // Microcode always has control characters somewhere; text never does.
        let is_text = |t: &&str| !t.chars().any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'));
        if let Some(text) = std::str::from_utf8(bytes).ok().filter(is_text) {
            return load_text(text.trim_start_matches('\u{feff}'), stage);
        }
    }
    Program::from_bytes(bytes, stage).map_err(LoadError::Decode)
}

/// Reads a hex dump or assembly.
pub fn load_text(text: &str, stage: Option<Stage>) -> Result<Program, LoadError> {
    match parse_hex(text) {
        Ok(bytes) if !bytes.is_empty() => Program::from_bytes(&bytes, stage).map_err(LoadError::Decode),
        // Text that starts with a dword in hex is a damaged dump, not assembly.
        Err(e) if starts_with_dword(text) => Err(LoadError::Decode(e)),
        _ => assemble(text).map_err(LoadError::Assemble),
    }
}

fn starts_with_dword(text: &str) -> bool {
    let first = text.split_whitespace().next().unwrap_or("");
    let digits = first.trim_end_matches(',').trim_start_matches("0x");
    digits.len() >= 8 && digits.bytes().all(|b| b.is_ascii_hexdigit())
}
