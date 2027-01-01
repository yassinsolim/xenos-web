mod common;

use xenos_core::lint::{lint, Workload, BACKENDS};
use xenos_core::presets::PRESETS;
use xenos_core::transpile::{transpile, Options, Target};
use xenos_core::{assemble, disassemble, Program};

fn load(source: &str) -> Program {
    assemble(source).unwrap_or_else(|e| panic!("{}", e.iter().map(|e| format!("{e}\n")).collect::<String>()))
}

#[test]
fn presets_round_trip_through_bytes_and_text() {
    for p in &PRESETS {
        let program = load(p.source);
        assert_eq!(program.stage, p.stage, "{}", p.id);
        let bytes = Program::from_bytes(&program.to_bytes(), None).unwrap();
        assert_eq!(bytes.stage, p.stage, "{}: guessed stage", p.id);
        assert_eq!(bytes.words, program.words, "{}", p.id);
        let text = disassemble(&program);
        assert!(!text.contains('^') && !text.contains("Addr="), "{}:\n{text}", p.id);
        assert_eq!(load(&text), program, "{}", p.id);
    }
}

#[test]
fn presets_compile_in_every_target() {
    for p in &PRESETS {
        common::check_targets(&load(p.source), p.id);
    }
}

#[test]
fn presets_read_nothing_undefined() {
    for p in &PRESETS {
        let out = transpile(&load(p.source), Target::Glsl450, Options::default());
        let bad: Vec<_> = out.warnings.iter().filter(|w| !w.message.contains("memexport")).collect();
        assert!(bad.is_empty(), "{}: {bad:?}", p.id);
    }
}

#[test]
fn every_instruction_maps_to_output_lines() {
    for p in &PRESETS {
        let program = load(p.source);
        for target in [Target::Wgsl, Target::Glsl, Target::Glsl450, Target::Hlsl] {
            let out = transpile(&program, target, Options::default());
            let lines = out.code.lines().count();
            let mut covered = vec![false; program.nodes.len()];
            for s in &out.spans {
                assert!(s.start >= 1 && s.start <= s.end && s.end <= lines);
                covered[s.ir] = true;
            }
            // The odd control flow slot is padded with a nop that nothing reaches.
            let padding = |i: usize| program.cfs[program.nodes[i].cf].raw == 0;
            let missing: Vec<usize> = (0..covered.len()).filter(|&i| !covered[i] && !padding(i)).collect();
            assert!(missing.is_empty(), "{} {target:?}: {missing:?}", p.id);
        }
    }
}

#[test]
fn hazard_showcase_trips_each_backend() {
    let program = load(xenos_core::presets::find("hazards").unwrap().source);
    let rules =
        BACKENDS.map(|b| lint(&program, b, Workload::default()).iter().map(|f| f.rule).collect::<Vec<_>>());
    for rule in [
        "register-pressure",
        "stale-resolve",
        "half-precision-range",
        "unguarded-reciprocal",
        "predicated-derivatives",
        "late-depth",
    ] {
        assert!(rules[0].contains(&rule), "turnip lacks {rule}: {:?}", rules[0]);
    }
    assert!(rules[1].contains(&"dependent-fetches"), "{:?}", rules[1]);
    assert!(rules[2].contains(&"gamma-mismatch") && rules[2].contains(&"late-depth"), "{:?}", rules[2]);
}
