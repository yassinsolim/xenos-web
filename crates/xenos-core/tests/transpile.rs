mod common;

use common::{check_targets, random_program, Rng};
use xenos_core::isa::{ScalarArgs, SCALAR_OPS, VECTOR_OPS};
use xenos_core::transpile::{transpile, Options, Target};
use xenos_core::{assemble, Stage};

fn glsl(source: &str) -> String {
    transpile(&assemble(source).unwrap(), Target::Glsl, Options::default()).code
}

#[test]
fn every_vector_opcode_compiles() {
    for mask in ["xyzw", "xz", "yzw", "y"] {
        let mut source = String::from("xps_3_0\nexec\n");
        for op in &VECTOR_OPS {
            let args: String = (0..3)
                .filter(|&i| op.reads[i] != 0)
                .map(|i| format!(", {}", ["-r1.wzyx", "|r2|", "c3.x"][i]))
                .collect();
            source += &format!("{}_sat r5.{mask}{args}\n", op.name);
        }
        source += "exece\nmov oC0, r5\n";
        check_targets(&assemble(&source).unwrap(), mask);
    }
}

#[test]
fn every_scalar_opcode_compiles() {
    let mut source = String::from("xps_3_0\nexec\n");
    for op in SCALAR_OPS.iter().filter(|op| !op.name.is_empty()) {
        let args = match op.args {
            ScalarArgs::None => "",
            ScalarArgs::A => ", r1.y",
            ScalarArgs::Ab => ", -r1.yz",
            ScalarArgs::ConstReg => ", c4.x, r1.w",
        };
        source += &format!("add r2, r0, r1\n+ {} r5.xz{args}\n{} r6.w{args}\n", op.name, op.name);
    }
    source += "exece\nadd oC0, r5, r6\n";
    check_targets(&assemble(&source).unwrap(), "scalar opcodes");
}

#[test]
fn every_fetch_compiles() {
    let mut vs = String::from("xvs_3_0\nexec\n");
    for (i, (_, name, ..)) in xenos_core::isa::VERTEX_FORMATS.iter().enumerate() {
        for (k, flags) in
            ["", ", Signed=true", ", Integer=true", ", Signed=true, Integer=true"].iter().enumerate()
        {
            // A stage has 16 inputs, so each combination gets its own shader below.
            let _ = (i, k);
            let one = format!("xvs_3_0\nexec\nvfetch_full r1, r0.x, vf0, DataFormat={name}, Stride=4, ExpAdjust=-3{flags}\nexece\nmov oPos, r1\n");
            check_targets(&assemble(&one).unwrap(), name);
        }
        vs += &format!("vfetch_full r{}, r0.x, vf{i}, DataFormat={name}, Stride=4\n", i + 1);
    }
    vs += "exece\nmov oPos, r1\n";
    check_targets(&assemble(&vs).unwrap(), "all vertex formats");

    let mut ps = String::from("xps_3_0\nexec\n");
    for dim in ["1D", "2D", "3D", "Cube"] {
        let slot = match dim {
            "3D" => 1,
            "Cube" => 2,
            _ => 0,
        };
        ps += &format!("tfetch{dim} r1, r0.xyz, tf{slot}\n");
        ps += &format!(
            "tfetch{dim} r2, r0.zyx, tf{slot}, LODBias=-1.5, OffsetX=0.5, UnnormalizedTextureCoords=true\n"
        );
        ps += &format!("tfetch{dim} r3, r0.xyz, tf{slot}, UseComputedLOD=false\n");
        ps += &format!("setTexLOD r0.w\ntfetch{dim} r4.zx1_, r0.xyz, tf{slot}, UseComputedLOD=false, UseRegisterLOD=true, LODBias=1\n");
        ps += &format!("setGradientH r1.xyz\nsetGradientV r2.xyz\ntfetch{dim} r5, r0.xyz, tf{slot}, UseRegisterGradients=true\n");
        ps += &format!("getWeights{dim} r6, r0.xyz, tf{slot}\ngetCompTexLOD{dim} r7, r0.xyz, tf{slot}\ngetBCF{dim} r8, r0.xyz, tf{slot}\n");
    }
    ps += "getGradients2D r9, r0.xy, tf0\nexece\nadd oC0, r1, r9\n";
    check_targets(&assemble(&ps).unwrap(), "texture fetches");
}

#[test]
fn structured_flow_becomes_loops_and_ifs() {
    let source = "xps_3_0\ndefi i1, 4, 0, 2
        loop i0, L_outer_end
L_outer:
        loop i1, L_inner_end
L_inner:
        exec
            add r1, r1, c[aL+4]
            setp_gt r2.x, r1.x
        (p0) endloop i1, L_inner
L_inner_end:
        cjmp b3, L_skip
        exec
            mov r[aL+2], r1
L_skip:
        endloop i0, L_outer
L_outer_end:
        (!p0) exec
            mov r1, r2
        exece
            mov oC0, r1\n";
    let program = assemble(source).unwrap();
    check_targets(&program, "nested loops");
    let code = transpile(&program, Target::Glsl, Options::default()).code;
    assert!(!code.contains("switch"), "{code}");
    assert!(code.contains("n1 < 4") && code.contains("aL += 2"), "{code}");
}

#[test]
fn irregular_flow_uses_the_dispatch_loop() {
    let source = "xps_3_0
L_top:
        exec
            add r1, r1, r0
            setp_gt _, r1.x
        (!p0) jmp L_top
        call L_sub
        cexec b7
            mov r2, r1
        exece
            mov oC0, r2
L_sub:
        loop i3, L_after
L_body:
        exec
            mul r1, r1, c[aL+1]
        endloop i3, L_body
L_after:
        ret\n"
        .replace("            setp_gt _, r1.x", "            mov r3, r1\n          + setp_gt _, r1.x");
    let program = assemble(&source).unwrap();
    let out = transpile(&program, Target::Glsl, Options::default());
    assert!(out.code.contains("switch (pc)"));
    assert_eq!(out.warnings.len(), 1, "{:?}", out.warnings);
    check_targets(&program, "dispatch loop");
}

#[test]
fn early_ends_inside_blocks_compile() {
    for source in [
        "xps_3_0\nloop i0, L_end\nL_b:\nexece\nmov oC0, r0\nendloop i0, L_b\nL_end:\nexece\nmov oC0, r1\n",
        "xps_3_0\ncjmp b0, L_a\nexece\nmov oC0, r0\nL_a:\nexece\nmov oC0, r1\n",
        "xps_3_0\nexece\nmov oC0, r0\nexece\nmov oC0, r1\n",
        "xps_3_0\n(p0) exece\nmov oC0, r0\nexec\nmov oC0, r1\n",
    ] {
        check_targets(&assemble(source).unwrap(), source);
    }
}

#[test]
fn halves_of_a_pair_read_before_either_writes() {
    let code = glsl("xps_3_0\nexece\nmov r1, r0\n+ rcp r0.x, r1.x\n");
    let scalar = code.find("ps = 1.0 / r1.x;").expect(&code);
    let vector = code.find("r1 = r0;").expect(&code);
    let store = code.find("r0.x = ps;").expect(&code);
    assert!(scalar < vector && vector < store, "{code}");
}

#[test]
fn vertex_inputs_describe_the_buffer() {
    let source = "xvs_3_0\nexec\nvfetch_full r1, r0.x, vf2, DataFormat=FMT_32_32_32_FLOAT, Stride=7
        vfetch_mini r2, DataFormat=FMT_16_16, Offset=3, Signed=true\nexece\nadd oPos, r1, r2\n";
    let out = transpile(&assemble(source).unwrap(), Target::Glsl, Options::default());
    let a: Vec<_> = out.attributes.iter().map(|a| (a.slot, a.offset, a.stride, a.signed)).collect();
    assert_eq!(a, [(2, 0, 7, false), (2, 3, 7, true)]);
}

#[test]
fn random_programs_compile() {
    let mut rng = Rng(4);
    for n in 0..250 {
        let stage = if n % 2 == 0 { Stage::Pixel } else { Stage::Vertex };
        check_targets(&random_program(&mut rng, stage), &format!("program {n}"));
    }
}
