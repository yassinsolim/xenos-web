use xenos_core::analysis::{analyze, LIVE, READ, WRITE};
use xenos_core::assemble;
use xenos_core::lint::{lint, Backend, Severity, Workload};
use xenos_core::report::{load, LoadError};

fn rules(source: &str, backend: Backend) -> Vec<(&'static str, Severity)> {
    let program = assemble(source).unwrap();
    lint(&program, backend, Workload::default()).iter().map(|f| (f.rule, f.severity)).collect()
}

fn has(source: &str, backend: Backend, rule: &str) -> bool {
    rules(source, backend).iter().any(|r| r.0 == rule)
}

#[test]
fn co_issue_and_ratios_are_counted() {
    let p = assemble(
        "xps_3_0\nexece\ntfetch2D r1, r0.xy, tf0\nadd r2, r1, r0\n+ rcp r3.x, r0.x\nmul r2, r2, r1\n\
         rcp r3.y, r0.y\nmul oC0, r2, r3.xyxy\n",
    )
    .unwrap();
    let a = analyze(&p);
    assert_eq!((a.counts.alu, a.counts.vector, a.counts.scalar, a.counts.dual), (4, 3, 2, 1));
    // 5 of 8 slots busy; 3 * 4 + 2 of 20 lanes write something.
    assert_eq!(a.dual_issue_percent, 62.5);
    assert_eq!(a.lane_percent, 70.0);
    assert_eq!(a.alu_tex_ratio, Some(4.0));
    assert_eq!(a.gpr_allocated, 4);
    assert_eq!(a.inputs, [(0, 15)]);
}

#[test]
fn lifetimes_end_at_the_last_read() {
    let p = assemble("xps_3_0\nexece\nmov r1, r0\nmov r2, r0\nmov r3, r1\nmov oC0, r3\n").unwrap();
    let a = analyze(&p);
    // Node 0 is the exec; the dead write to r2 occupies nothing afterwards.
    let r1 = &a.lifetimes.iter().find(|l| l.reg == 1).unwrap().cells;
    assert_eq!(r1[1] & WRITE, WRITE);
    assert_eq!(r1[2] & LIVE, LIVE);
    assert_eq!(r1[3] & READ, READ);
    assert_eq!(r1[4], 0);
    let r2 = &a.lifetimes.iter().find(|l| l.reg == 2).unwrap().cells;
    assert_eq!(r2[3], 0);
    let edges: Vec<_> = a.deps.iter().map(|d| (d.from, d.to, d.reg, d.mask)).collect();
    assert_eq!(edges, [(1, 3, 1, 15), (3, 4, 3, 15)]);
}

#[test]
fn values_stay_live_around_loops() {
    let p = assemble(
        "xps_3_0\ndefi i0, 5, 0, 1\nloop i0, L_e\nL_b:\nexec\nadd r1, r1, r2\nmov r2, r1\n\
         endloop i0, L_b\nL_e:\nexece\nmov oC0, r1\n",
    )
    .unwrap();
    let a = analyze(&p);
    // r2 is written last in the body and read first in the next iteration.
    assert!(a.deps.iter().any(|d| d.reg == 2 && d.from > d.to));
    assert_eq!(a.work.alu, 11.0);
    assert!(!a.work.unknown_loops);
}

#[test]
fn reciprocals_are_flagged_only_without_a_guard() {
    let shader =
        |body: &str| format!("xps_3_0\ndef c1, 0.001, 1.0, 0.0, -1.0\nexece\n{body}\nmul oC0, r1, r2.x\n");
    let flagged = |body: &str| has(&shader(body), Backend::Turnip, "unguarded-reciprocal");
    assert!(flagged("rcp r2.x, r0.x"));
    assert!(flagged("rsq r2.x, r0.x"));
    assert!(flagged("max r3, r0, c1.z\nrcp r2.x, r3.x"));
    assert!(flagged("exp r3.x, r0.x\nrcp r2.x, r3.x"), "exp can underflow to zero");
    assert!(!flagged("max r3, r0, c1.x\nrcp r2.x, r3.x"));
    assert!(!flagged("rcpc r2.x, r0.x"));
    assert!(!flagged("max r3, r0, c1.x\nadd r3, r3, |r0|\nrsq r2.x, r3.x"));
}

#[test]
fn backends_report_their_own_hazards() {
    use Backend::{Metal, Nvk, Turnip};
    let depth = "xps_3_0\nexece\nkill_gt _, r0, c0\nmov oC0, r0\nmov oDepth.x, r0.x\n";
    for backend in [Turnip, Nvk, Metal] {
        assert!(rules(depth, backend).contains(&("late-depth", Severity::Warning)));
        assert!(!has("xps_3_0\nexece\nmov oC0, r0\n", backend, "late-depth"));
    }
    let past = "xvs_3_0\nexece\nvfetch_full r1, r0.x, vf0, DataFormat=FMT_32_32_FLOAT, Stride=3, Offset=2\nmov oPos, r1\n";
    assert!(rules(past, Metal).contains(&("attribute-past-stride", Severity::Error)));
    assert!(!has(past, Turnip, "attribute-past-stride"));
    let export = "xvs_3_0\nexece\nmov eA, c0\nmov eM0, r0\nmov oPos, r0\n";
    for backend in [Turnip, Nvk, Metal] {
        assert!(has(export, backend, "memexport"));
    }
    let mixed = "xps_3_0\nexece\ntfetch2D r1, r0.xy, tf4\ntfetchCube r2, r0.xyz, tf4\nadd oC0, r1, r2\n";
    assert!(rules(mixed, Nvk).contains(&("mixed-dimensions", Severity::Error)));
}

#[test]
fn clock_budget_follows_loops_and_workload() {
    let source = |count: u32| {
        format!(
        "xps_3_0\ndefi i0, {count}, 0, 1\nloop i0, L_e\nL_b:\nexec\nmad r1, r1, r0, r0\nmad r1, r1, r0, r0\n\
         endloop i0, L_b\nL_e:\nexece\nmov oC0, r1\n"
    )
    };
    assert!(!has(&source(2), Backend::Nvk, "stock-clock-budget"));
    assert!(rules(&source(60), Backend::Nvk).contains(&("stock-clock-budget", Severity::Warning)));
    assert!(rules(&source(250), Backend::Nvk).contains(&("stock-clock-budget", Severity::Error)));
    let p = assemble(&source(60)).unwrap();
    let small = Workload { width: 320, height: 180, fps: 30 };
    assert!(lint(&p, Backend::Nvk, small).iter().all(|f| f.rule != "stock-clock-budget"));
}

#[test]
fn input_kinds_are_detected() {
    let source = "xps_3_0\nexece\nmov oC0, r0\n";
    let p = load(source.as_bytes(), None).unwrap();
    assert_eq!(load(&p.to_bytes(), None).unwrap().words, p.words);
    let hex = xenos_core::program::format_hex(&p.words);
    assert_eq!(load(hex.as_bytes(), None).unwrap().words, p.words);
    assert!(matches!(load(b"0x0000000G", None), Err(LoadError::Assemble(_))));
    assert!(matches!(load(b"00000000 0000000G", None), Err(LoadError::Decode(_))));
    assert!(matches!(load(b"", None), Err(LoadError::Assemble(_))));
    assert!(matches!(load(&[0; 7], None), Err(LoadError::Decode(_))));
}
