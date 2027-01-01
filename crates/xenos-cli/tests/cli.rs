use std::io::Write;
use std::process::{Command, Output, Stdio};

fn run(args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_xenos-cli"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Commands that fail on their arguments never read the pipe.
    let _ = child.stdin.take().unwrap().write_all(input);
    child.wait_with_output().unwrap()
}

fn ok(args: &[&str], input: &[u8]) -> String {
    let out = run(args, input);
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn binary_files_survive_asm_and_disasm() {
    let path = std::env::temp_dir().join(format!("xenos-cli-{}.bin", std::process::id()));
    let file = path.to_str().unwrap();
    ok(&["asm", "preset:water", "-o", file], b"");
    let text = ok(&["disasm", file], b"");
    let words = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(words.len() % 12, 0);
    let bytes: String = words.iter().map(|b| format!("{b:02X}")).collect();
    let back: String = ok(&["asm", "-"], text.as_bytes()).split_whitespace().collect();
    assert_eq!(back, bytes);
}

#[test]
fn transpile_picks_the_language() {
    for (target, mark) in [
        ("wgsl", "@fragment"),
        ("glsl", "#version 300 es"),
        ("glsl450", "#version 450"),
        ("hlsl", "SV_Target0"),
    ] {
        assert!(ok(&["transpile", "preset:surface", "--target", target], b"").contains(mark));
    }
}

#[test]
fn lint_filters_and_denies() {
    let text = ok(&["lint", "preset:hazards", "--backend", "metal"], b"");
    assert!(text.starts_with("Metal:") && !text.contains("Turnip:"));
    let code = |args: &[&str]| run(args, b"").status.code();
    assert_eq!(code(&["lint", "preset:hazards", "--deny", "warning"]), Some(1));
    assert_eq!(code(&["lint", "preset:hazards", "--deny", "error"]), Some(0));
}

#[test]
fn stats_and_inspect_agree() {
    let stats = ok(&["stats", "preset:bloom"], b"");
    let json: serde_json::Value = serde_json::from_str(&ok(&["inspect", "preset:bloom"], b"")).unwrap();
    let alu = json["analysis"]["counts"]["alu"].as_u64().unwrap();
    assert!(stats.contains(&format!("ALU instructions      {alu} ")), "{stats}");
}

#[test]
fn mistakes_exit_with_2_and_a_reason() {
    for (args, input, reason) in [
        (&["frob"][..], "", "unknown command"),
        (&["disasm"], "", "no input"),
        (&["disasm", "no-such-file"], "", "no-such-file"),
        (&["transpile", "preset:water"], "", "--target"),
        (&["lint", "-", "--size", "0x5"], "", "bad value"),
        (&["asm", "-"], "xps_3_0\nexece\nbogus r1\n", "line 3"),
    ] {
        let out = run(args, input.as_bytes());
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(text.contains(reason), "{args:?}: {text}");
    }
}
