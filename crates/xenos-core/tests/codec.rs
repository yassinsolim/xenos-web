mod common;

use common::{defined_word, random_program, Rng};
use xenos_core::asm::assemble_instr;
use xenos_core::isa::*;
use xenos_core::program::{parse_hex, MAX_WORDS};
use xenos_core::{assemble, disassemble, DecodeError, Program, Stage};

/// Field positions written out by hand from the public layout, not through `encode`.
#[test]
fn encodings_match_the_documented_bit_layout() {
    // mad_sat r5.xyz, r1.yzxw, c12.x, -r3 + retain_prev
    let w = assemble_instr("mad_sat r5.xyz, r1.yzxw, c12.x, -r3").unwrap();
    assert_eq!(w[0], 5 | 0b0111 << 16 | 1 << 24 | 50 << 26);
    // Relative swizzles: yzxw is +1 +1 +2 +0, x is +0 +3 +2 +1.
    assert_eq!(w[1], 0b00_10_01_01 << 16 | 0b01_10_11_00 << 8 | 1 << 24);
    assert_eq!(w[2], 1 << 16 | 12 << 8 | 3 | 11 << 24 | 1 << 31 | 1 << 29);

    // tfetch2D r4.xyz_, r0.xy, tf3
    let w = assemble_instr("tfetch2D r4.xyz_, r0.xy, tf3").unwrap();
    assert_eq!(w[0], 1 | 4 << 12 | 1 << 19 | 3 << 20 | 0b10_01_00 << 26);
    assert_eq!(w[1] & 0xFFF, 0o7210);
    assert_eq!(w[2] >> 14 & 3, 1);

    // vfetch: constant 95 is index 31, select 2.
    let w =
        assemble_instr("vfetch_full r2.xy01, r0.x, vf95, DataFormat=FMT_32_32_FLOAT, Stride=8, Offset=-1")
            .unwrap();
    assert_eq!(w[0], 2 << 12 | 1 << 19 | 31 << 20 | 2 << 25);
    assert_eq!(w[1], 0o5410 | 37 << 16);
    assert_eq!(w[2], 8 | 0x7F_FFFF << 8);
}

#[test]
fn control_flow_is_packed_two_to_a_word() {
    let p = assemble("xps_3_0\nalloc colors\nexece\nmov oC0, r0\n").unwrap();
    assert_eq!(p.words.len(), 2);
    let [w0, w1, w2] = p.words[0];
    // alloc: opcode 12 in bits 44-47, kind 2 (parameters) in bits 41-42.
    assert_eq!(w0, 0);
    assert_eq!(w1 & 0xFFFF, 12 << 12 | 2 << 9);
    // exece at word 1, one instruction: opcode 2 in the top bits of the third dword.
    assert_eq!(w1 >> 16, 1 | 1 << 12);
    assert_eq!(w2 >> 28, 2);
    assert_eq!(&p.to_bytes()[4..8], &w1.to_be_bytes());
}

#[test]
fn every_instruction_word_survives_decoding_and_text() {
    let mut rng = Rng(1);
    for n in 0..60_000 {
        let fetch = n % 2 == 0;
        let w = defined_word(&mut rng, fetch);
        let back = match Instr::decode(w, fetch) {
            Instr::Alu(i) => i.encode(),
            Instr::Texture(i) => i.encode(),
            // Select 3 of a vertex fetch constant aliases select 0 of the next index.
            Instr::Vertex(i) if w[0] >> 25 & 3 != 3 => i.encode(),
            _ => continue,
        };
        assert_eq!(back, w, "word {n}: {w:08X?}");
    }
}

#[test]
fn random_programs_round_trip_through_text() {
    let mut rng = Rng(2);
    for n in 0..3000 {
        let stage = if n % 2 == 0 { Stage::Pixel } else { Stage::Vertex };
        let program = random_program(&mut rng, stage);
        let text = disassemble(&program);
        let back = assemble(&text).unwrap_or_else(|e| panic!("program {n}: {e:?}\n{text}"));
        assert_eq!(back.words, program.words, "program {n}\n{text}");
        assert_eq!(back.stage, stage);
    }
}

/// Words with no structure at all: decoding may fail but must not panic, and whatever decodes must
/// survive the round trip, unreachable words and reserved bits included.
#[test]
fn garbage_never_panics_and_is_kept() {
    let mut rng = Rng(3);
    let mut decoded = 0;
    for n in 0..60_000 {
        let len = 1 + rng.below(12) as usize;
        let mut words: Vec<Words> = (0..len).map(|_| rng.words()).collect();
        if n % 2 == 0 {
            // Short addresses, so that a fair share gets past the bounds checks.
            for w in words.iter_mut().take(2) {
                w[0] = w[0] & 0xFFFF_0007 | (rng.below(5) as u32) << 12;
                w[1] = w[1] & 0xF007_FFFF & !0xFF80_0000 | (rng.below(5) as u32) << 28;
                w[2] &= 0xFFFF_FFF0;
            }
        }
        let Ok(program) = Program::from_words(words.clone(), None) else { continue };
        decoded += 1;
        let text = disassemble(&program);
        let back = assemble(&text).unwrap_or_else(|e| panic!("case {n}: {e:?}\n{text}"));
        assert_eq!(back.words, words, "case {n}\n{text}");
        common_passes(&program);
    }
    assert!(decoded > 500, "only {decoded} cases decoded");
}

fn common_passes(program: &Program) {
    use xenos_core::{lint, transpile};
    for target in [transpile::Target::Wgsl, transpile::Target::Glsl] {
        transpile::transpile(program, target, transpile::Options::default());
    }
    for backend in lint::BACKENDS {
        lint::lint(program, backend, lint::Workload::default());
    }
}

#[test]
fn malformed_input_is_reported() {
    let decode = |bytes: &[u8]| Program::from_bytes(bytes, None).unwrap_err();
    assert_eq!(decode(&[]), DecodeError::Empty);
    for n in [1, 11, 13, 23] {
        assert_eq!(decode(&vec![0; n]), DecodeError::Misaligned(n));
    }
    let too_many = vec![0; (MAX_WORDS + 1) * 12];
    assert_eq!(decode(&too_many), DecodeError::TooLarge(MAX_WORDS + 1));

    let exec = |addr, count| {
        let cf = Cf::Exec(Exec {
            addr,
            count,
            yields: false,
            seq: 0,
            vc: 0,
            cond: Cond::Always,
            clean: true,
            end: true,
        });
        Program::from_words(vec![Cf::pack(cf.encode(), 0), [0; 3]], None)
    };
    assert!(exec(1, 1).is_ok());
    assert_eq!(exec(0, 1).unwrap_err(), DecodeError::ClauseInControlFlow { cf: 0, addr: 0 });
    assert_eq!(exec(1, 2).unwrap_err(), DecodeError::ClauseOutOfBounds { cf: 0, addr: 1, count: 2, len: 2 });
    assert_eq!(exec(1, 7).unwrap_err(), DecodeError::ClauseTooLong { cf: 0, count: 7 });
    let jump = Cf::Jump { target: 3, cond: Cond::Always }.encode();
    assert_eq!(
        Program::from_words(vec![Cf::pack(jump, 0)], None).unwrap_err(),
        DecodeError::BranchOutOfBounds { cf: 0, target: 3, len: 2 }
    );
}

#[test]
fn truncating_a_shader_never_panics() {
    for preset in &xenos_core::presets::PRESETS {
        let bytes = assemble(preset.source).unwrap().to_bytes();
        for len in 0..bytes.len() {
            if let Ok(p) = Program::from_bytes(&bytes[..len], None) {
                disassemble(&p);
            }
        }
    }
}

fn container(code: &[u8], truncate: usize) -> Vec<u8> {
    let be = |v: &[u32]| v.iter().flat_map(|d| d.to_be_bytes()).collect::<Vec<u8>>();
    // Header 9 dwords, shader header at 36, definition table at 60, physical part at 112.
    let literal = [1.5f32, -2.0, 0.25, 8.0].map(f32::to_bits);
    let mut out = be(&[0x102A_1100, 112, 16 + code.len() as u32, 0, 0, 60, 36, 0, 0]);
    out.extend(be(&[16, code.len() as u32, 0, 0, 0, 0]));
    out.extend(be(&[0, 0, 0, 0, 32]));
    // c7 of a pixel shader is register 263; i2 is 8992 + 2 * 4.
    out.extend(be(&[263 << 16 | 4, 0, 0, 9000 << 16 | 1, 0x00FF_0305, 0]));
    out.resize(112, 0);
    out.extend(be(&literal));
    out.extend_from_slice(code);
    out.truncate(out.len() - truncate);
    out
}

#[test]
fn containers_carry_stage_and_literals() {
    let code = assemble("xps_3_0\nexece\nmul oC0, r0, c7\n").unwrap();
    let p = Program::from_bytes(&container(&code.to_bytes(), 0), None).unwrap();
    assert_eq!(p.stage, Stage::Pixel);
    assert_eq!(p.words, code.words);
    assert_eq!(p.defs.floats[&7], [1.5, -2.0, 0.25, 8.0]);
    assert_eq!(p.defs.loops[&2], [5, 3, -1]);
    let full = container(&code.to_bytes(), 0);
    for cut in 1..full.len() {
        // Every shorter file is an error, never a panic.
        assert!(Program::from_bytes(&full[..full.len() - cut], None).is_err(), "cut {cut}");
    }
}

#[test]
fn hex_text_accepts_common_dump_styles() {
    assert_eq!(
        parse_hex("0xDEADBEEF, 00 01 ; note\n02 // x\n# y").unwrap(),
        [0xDE, 0xAD, 0xBE, 0xEF, 0, 1, 2]
    );
    assert_eq!(parse_hex("123"), Err(DecodeError::Hex("odd number of digits (3)".into())));
    assert_eq!(parse_hex("00\n0g"), Err(DecodeError::Hex("line 2: 'g' is not a hex digit".into())));
}

#[test]
fn assembler_errors_name_the_line() {
    let errors = assemble("xps_3_0\nexece\nmov r0, r64\nfoo r1\nadd r1, r2\nmov c0, r1\n").unwrap_err();
    let lines: Vec<usize> = errors.iter().map(|e| e.line).collect();
    assert_eq!(lines, [3, 4, 5, 6]);
    assert!(errors[0].message.contains("out of range"), "{errors:?}");
    let one = |text: &str| assemble(text).unwrap_err()[0].clone();
    assert_eq!(one("exec\nmov r0, r1\njmp L_x\n").line, 3);
    assert_eq!(one("mov r0, r1\n").line, 1);
    assert!(one("").message.contains("no control flow"));
    assert!(one("exece\nmul r0, r1, r2 + mov r1, r2\n").message.contains("one vector"));
    assert!(one("exece\nmad r0, r1, r2, r3 + rcp r1.x, r4.x\n").message.contains("same register"));
    assert!(one("exece\nadd r0, c[a0+1], c[aL+2]\n").message.contains("a0 and aL"));
}

#[test]
fn long_clauses_are_split_and_labels_follow() {
    let body = "add r1, r1, r0\n".repeat(13);
    let p = assemble(&format!("xps_3_0\n(p0) jmp L_end\nexec\n{body}L_end:\nexece\nmov oC0, r1\n")).unwrap();
    let counts: Vec<u8> =
        p.cfs.iter().filter_map(|s| if let Cf::Exec(e) = s.cf { Some(e.count) } else { None }).collect();
    assert_eq!(counts, [6, 6, 1, 1]);
    assert_eq!(p.cfs[0].cf, Cf::Jump { target: 4, cond: Cond::Pred(true) });
}
