//! Static analysis: instruction mix, co-issue use, register liveness and data dependencies.

use crate::isa::*;
use crate::program::{NodeKind, Program};
use serde::Serialize;
use std::collections::BTreeMap;

/// One bit per register component, `r0.x` first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Regs([u64; 4]);

impl Regs {
    pub const ALL: Regs = Regs([u64::MAX; 4]);

    pub fn add(&mut self, reg: u8, mask: u8) {
        self.0[usize::from(reg >> 4)] |= u64::from(mask) << ((reg & 15) * 4);
    }

    pub fn mask(&self, reg: u8) -> u8 {
        (self.0[usize::from(reg >> 4)] >> ((reg & 15) * 4)) as u8 & 15
    }

    pub fn union(self, other: Regs) -> Regs {
        Regs(std::array::from_fn(|i| self.0[i] | other.0[i]))
    }

    pub fn minus(self, other: Regs) -> Regs {
        Regs(std::array::from_fn(|i| self.0[i] & !other.0[i]))
    }

    /// Registers with at least one component set.
    pub fn registers(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        (0..64).map(|r| (r, self.mask(r))).filter(|&(_, m)| m != 0)
    }

    pub fn count(&self) -> usize {
        self.registers().count()
    }
}

/// Register effects of one node.
#[derive(Clone, Copy, Debug, Default)]
pub struct Access {
    pub reads: Regs,
    /// Components that may be written.
    pub writes: Regs,
    /// Components that are written whenever the instruction is reached.
    pub kills: Regs,
    /// Uses `r[aL+n]`, so which register is touched is unknown.
    pub indexed: bool,
}

pub fn access(instr: &Instr) -> Access {
    let mut a = Access::default();
    let read = |a: &mut Access, reg: u8, rel: bool, mask: u8| {
        if mask == 0 {
            return;
        }
        if rel {
            a.indexed = true;
            a.reads = Regs::ALL;
        } else {
            a.reads.add(reg, mask);
        }
    };
    let write = |a: &mut Access, reg: u8, rel: bool, mask: u8| {
        if mask == 0 {
            return;
        }
        if rel {
            a.indexed = true;
            a.writes = Regs::ALL;
            return;
        }
        a.writes.add(reg, mask);
        if instr.pred().is_none() {
            a.kills.add(reg, mask);
        }
    };
    match instr {
        Instr::Alu(alu) => {
            for i in 0..3 {
                let src = alu.src(i);
                if src.temp {
                    let needed = alu.vector_reads(i);
                    let mask = (0..4).filter(|c| needed >> c & 1 == 1).fold(0, |m, c| m | 1 << src.swz[c]);
                    read(&mut a, src.reg, src.rel != Rel::None, mask);
                }
            }
            for (src, comp) in alu.scalar_args() {
                if src.temp {
                    read(&mut a, src.reg, src.rel != Rel::None, 1 << comp);
                }
            }
            if !alu.export {
                write(&mut a, alu.vdst, alu.vdst_rel, alu.vector_writes());
                write(&mut a, alu.sdst, alu.sdst_rel, alu.scalar_writes());
            }
        }
        Instr::Vertex(f) => {
            if !f.mini {
                read(&mut a, f.src, f.src_rel, 1 << f.src_swz);
            }
            write(&mut a, f.dst, f.dst_rel, fetch_write_mask(f.dst_swz));
        }
        Instr::Texture(f) => {
            read(&mut a, f.src, f.src_rel, f.src_mask());
            if f.has_dest() {
                write(&mut a, f.dst, f.dst_rel, fetch_write_mask(f.dst_swz));
            }
        }
        Instr::Unknown { .. } => {}
    }
    a
}

/// A possible step to another node, with the predicate value it requires.
type Edge = (usize, Option<bool>);

/// Successors of every node. The index `nodes.len()` is the end of the shader.
fn flow(program: &Program) -> Vec<Vec<Edge>> {
    let end = program.nodes.len();
    let mut cf_node: Vec<usize> = (0..end).filter(|&i| program.nodes[i].kind == NodeKind::Cf).collect();
    cf_node.push(end);
    let calls: Vec<Edge> = (0..program.cfs.len())
        .filter(|&i| matches!(program.cfs[i].cf, Cf::Call { .. }))
        .map(|i| (cf_node[i + 1], None))
        .collect();
    let mut out = vec![Vec::new(); end];
    for (i, slot) in program.cfs.iter().enumerate() {
        let (node, next) = (cf_node[i], cf_node[i + 1]);
        let goto = |target: u16| cf_node[usize::from(target)];
        let branch = |taken: usize, cond: Cond| match cond {
            Cond::Always => vec![(taken, None)],
            Cond::Bool(..) => vec![(taken, None), (next, None)],
            Cond::Pred(v) => vec![(taken, Some(v)), (next, Some(!v))],
        };
        out[node] = match slot.cf {
            Cf::Exec(e) => {
                let after = if e.end { end } else { next };
                let first = if next > node + 1 { node + 1 } else { after };
                for (body, steps) in out.iter_mut().enumerate().take(next).skip(node + 1) {
                    steps.push((if body + 1 < next { body + 1 } else { after }, None));
                }
                branch(first, e.cond)
            }
            Cf::LoopStart { target, .. } => vec![(next, None), (goto(target), None)],
            Cf::LoopEnd { target, pred_break, .. } => {
                vec![(next, None), (goto(target), pred_break.map(|v| !v))]
            }
            Cf::Jump { target, cond } | Cf::Call { target, cond } => branch(goto(target), cond),
            Cf::Return if !calls.is_empty() => calls.clone(),
            _ => vec![(next, None)],
        };
    }
    out
}

pub fn sets_predicate(instr: &Instr) -> bool {
    let Instr::Alu(alu) = instr else { return false };
    alu.vector_op().is_some_and(|op| op.effect == Effect::Predicate)
        || alu.scalar_op().is_some_and(|op| op.effect == Effect::Predicate)
}

/// A value written by `from` and read by `to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Dep {
    pub from: usize,
    pub to: usize,
    pub reg: u8,
    pub mask: u8,
}

fn dependencies(accesses: &[Access], preds: &[Vec<usize>]) -> Vec<Dep> {
    let mut deps: BTreeMap<(usize, usize, u8), u8> = BTreeMap::new();
    let mut seen = vec![0u8; accesses.len()];
    let mut touched = Vec::new();
    for (to, a) in accesses.iter().enumerate() {
        if a.indexed {
            // An indexed read may see any write; edges to everything would say nothing.
            continue;
        }
        for (reg, mask) in a.reads.registers() {
            let mut work = vec![(to, mask)];
            while let Some((node, mask)) = work.pop() {
                for &p in &preds[node] {
                    let fresh = mask & !seen[p];
                    if fresh == 0 {
                        continue;
                    }
                    if seen[p] == 0 {
                        touched.push(p);
                    }
                    seen[p] |= fresh;
                    let hit = accesses[p].writes.mask(reg) & fresh;
                    if hit != 0 && !accesses[p].indexed {
                        *deps.entry((p, to, reg)).or_default() |= hit;
                    }
                    let rest = fresh & !accesses[p].kills.mask(reg);
                    if rest != 0 {
                        work.push((p, rest));
                    }
                }
            }
            for p in touched.drain(..) {
                seen[p] = 0;
            }
        }
    }
    deps.into_iter().map(|((from, to, reg), mask)| Dep { from, to, reg, mask }).collect()
}

/// Cell flags of [`Lifetime::cells`].
pub const LIVE: u8 = 1;
pub const READ: u8 = 2;
pub const WRITE: u8 = 4;

#[derive(Clone, Debug, Serialize)]
pub struct Lifetime {
    pub reg: u8,
    /// One entry per node: a combination of [`LIVE`], [`READ`] and [`WRITE`].
    pub cells: Vec<u8>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Counts {
    pub cf: usize,
    pub exec: usize,
    pub alu: usize,
    pub vfetch: usize,
    pub tfetch: usize,
    pub unknown: usize,
    /// ALU instructions whose vector half does something.
    pub vector: usize,
    pub scalar: usize,
    pub dual: usize,
    pub predicated: usize,
    pub kills: usize,
    pub memexports: usize,
}

/// Work weighted by how often each clause runs.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Work {
    pub alu: f64,
    pub tfetch: f64,
    /// Single-component operations, the unit scalar GPUs issue.
    pub scalar_ops: f64,
    /// True when a loop count is not known from a `defi`, so the loop was counted once.
    pub unknown_loops: bool,
}

/// Peak rate on the Xbox 360 from published unit counts: 48 ALUs and 16 texture units at 500 MHz.
/// Latency, cache misses and filtering modes are not modelled.
#[derive(Clone, Debug, Serialize)]
pub struct Throughput {
    /// Threads finished per GPU clock.
    pub per_clock: f64,
    pub bound_by: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct Analysis {
    pub counts: Counts,
    pub opcodes: BTreeMap<String, usize>,
    /// Share of vector and scalar slots that do something, 0 to 100.
    pub dual_issue_percent: f64,
    /// Share of the five component lanes per ALU instruction that produce a used result.
    pub lane_percent: f64,
    /// `None` when the shader has no texture fetch.
    pub alu_tex_ratio: Option<f64>,
    /// Highest register index plus one: what the hardware allocates.
    pub gpr_allocated: usize,
    /// Most registers holding a needed value at once.
    pub gpr_peak: usize,
    pub gpr_peak_at: usize,
    /// Live registers at every node.
    pub pressure: Vec<usize>,
    pub lifetimes: Vec<Lifetime>,
    pub deps: Vec<Dep>,
    /// Registers read before they are written: interpolators or vertex inputs.
    pub inputs: Vec<(u8, u8)>,
    /// Longest chain of texture fetches that feed each other's coordinates.
    pub fetch_depth: usize,
    /// Nodes of fetches whose coordinates come from another fetch.
    pub dependent_fetches: Vec<usize>,
    pub work: Work,
    pub throughput: Option<Throughput>,
}

/// How often each control flow instruction runs, from `defi` loop counts.
fn weights(program: &Program) -> (Vec<f64>, bool) {
    let mut out = vec![1.0; program.cfs.len()];
    let mut unknown = false;
    for (i, slot) in program.cfs.iter().enumerate() {
        if let Cf::LoopStart { target, id, .. } = slot.cf {
            let count = program.defs.loops.get(&id).map(|l| f64::from(l[0]));
            unknown |= count.is_none();
            for w in out.iter_mut().take(target.into()).skip(i + 1) {
                *w *= count.unwrap_or(1.0);
            }
        }
    }
    (out, unknown)
}

/// Single-component operations of the vector half.
fn vector_ops(alu: &Alu) -> u32 {
    let Some(op) = alu.vector_op() else { return 0 };
    if !alu.vector_active() {
        return 0;
    }
    match op.name {
        "dp4" | "max4" | "cube" => 4,
        "dp3" => 3,
        "dp2add" => 2,
        "kill_eq" | "kill_gt" | "kill_ge" | "kill_ne" => 4,
        _ => alu.vector_writes().count_ones().max(1),
    }
}

fn fetch_depths(program: &Program, deps: &[Dep]) -> (usize, Vec<usize>) {
    let n = program.nodes.len();
    let mut producers = vec![Vec::new(); n];
    for d in deps {
        producers[d.to].push(d.from);
    }
    let is_fetch: Vec<bool> = program
        .nodes
        .iter()
        .map(|node| matches!(node.kind, NodeKind::Instr { instr: Instr::Texture(f), .. } if f.has_dest()))
        .collect();
    // Depth of the deepest fetch feeding a node. Loops are cut by stopping at a fixed number of
    // rounds: no real chain is longer than the number of fetches.
    let mut depth = vec![0usize; n];
    let limit = is_fetch.iter().filter(|&&f| f).count();
    let mut changed = true;
    let mut rounds = 0;
    while changed && rounds <= n {
        changed = false;
        rounds += 1;
        for i in 0..n {
            let fed = producers[i].iter().map(|&p| depth[p]).max().unwrap_or(0);
            let value = (fed + usize::from(is_fetch[i])).min(limit);
            if value > depth[i] {
                depth[i] = value;
                changed = true;
            }
        }
    }
    let dependent = (0..n).filter(|&i| is_fetch[i] && producers[i].iter().any(|&p| depth[p] > 0)).collect();
    (depth.into_iter().max().unwrap_or(0), dependent)
}

pub fn analyze(program: &Program) -> Analysis {
    let n = program.nodes.len();
    let accesses: Vec<Access> = program
        .nodes
        .iter()
        .map(|node| match &node.kind {
            NodeKind::Instr { instr, .. } => access(instr),
            NodeKind::Cf => Access::default(),
        })
        .collect();
    let succs = flow(program);
    let mut preds = vec![Vec::new(); n];
    for (i, list) in succs.iter().enumerate() {
        for &(s, _) in list.iter().filter(|e| e.0 < n) {
            preds[s].push(i);
        }
    }

    // Liveness, backwards to a fixed point. It is kept apart for each value of the predicate, so
    // that `(p0) mov r1` followed by `(!p0) mov r1` counts as a full write.
    let mut live_in = vec![[Regs::default(); 2]; n + 1];
    let mut work: Vec<usize> = (0..n).collect();
    let mut queued = vec![true; n];
    while let Some(i) = work.pop() {
        queued[i] = false;
        let mut out = [Regs::default(); 2];
        for &(s, needs) in &succs[i] {
            for p in 0..2 {
                if needs.is_none_or(|v| usize::from(v) == p) {
                    out[p] = out[p].union(live_in[s][p]);
                }
            }
        }
        let value = match &program.nodes[i].kind {
            NodeKind::Cf => out,
            NodeKind::Instr { instr, .. } => {
                let any = out[0].union(out[1]);
                std::array::from_fn(|p| {
                    if instr.pred().is_some_and(|v| usize::from(v) != p) {
                        return out[p];
                    }
                    let after = if sets_predicate(instr) { any } else { out[p] };
                    let a = &accesses[i];
                    let kills = if a.indexed { Regs::default() } else { a.writes };
                    after.minus(kills).union(a.reads)
                })
            }
        };
        if value != live_in[i] {
            live_in[i] = value;
            for &p in &preds[i] {
                if !queued[p] {
                    queued[p] = true;
                    work.push(p);
                }
            }
        }
    }
    let live_in: Vec<Regs> = live_in.iter().map(|[a, b]| a.union(*b)).collect();

    let mut highest = None;
    for a in &accesses {
        if !a.indexed {
            highest = highest.max(a.reads.union(a.writes).registers().map(|(r, _)| r).last());
        }
    }
    for (_, instr) in program.instrs() {
        // Indexed operands name their base register.
        if let Instr::Alu(alu) = instr {
            for i in 0..3 {
                let s = alu.src(i);
                if s.temp && s.rel == Rel::Loop && alu.vector_reads(i) != 0 {
                    highest = highest.max(Some(s.reg));
                }
            }
            if alu.vdst_rel && !alu.export && alu.vmask != 0 {
                highest = highest.max(Some(alu.vdst));
            }
        }
    }
    let allocated = highest.map_or(0, |r| usize::from(r) + 1);

    let occupied = |i: usize| live_in[i].union(accesses[i].writes);
    let capped = |r: Regs| r.registers().filter(|&(r, _)| usize::from(r) < allocated).count();
    let pressure: Vec<usize> = (0..n).map(|i| capped(occupied(i))).collect();
    let gpr_peak = pressure.iter().copied().max().unwrap_or(0);
    let gpr_peak_at = pressure.iter().position(|&p| p == gpr_peak).unwrap_or(0);

    let lifetimes = (0..allocated as u8)
        .map(|reg| Lifetime {
            reg,
            cells: (0..n)
                .map(|i| {
                    let a = &accesses[i];
                    let on = |r: Regs, f: u8| if r.mask(reg) != 0 { f } else { 0 };
                    on(live_in[i], LIVE) | on(a.reads, READ) | on(a.writes, WRITE)
                })
                .collect(),
        })
        .collect();

    let deps = dependencies(&accesses, &preds);
    let (fetch_depth, dependent_fetches) = fetch_depths(program, &deps);
    let (weight, unknown_loops) = weights(program);

    let mut counts = Counts { cf: program.cfs.len(), ..Counts::default() };
    counts.exec = program.cfs.iter().filter(|s| matches!(s.cf, Cf::Exec(_))).count();
    let mut opcodes: BTreeMap<String, usize> = BTreeMap::new();
    let mut total = Work { unknown_loops, ..Work::default() };
    let mut lanes = 0;
    let mut count_op = |name: &str| *opcodes.entry(name.to_string()).or_default() += 1;
    for (i, instr) in program.instrs() {
        let weight = weight[program.nodes[i].cf];
        counts.predicated += usize::from(instr.pred().is_some());
        match instr {
            Instr::Alu(alu) => {
                counts.alu += 1;
                total.alu += weight;
                let (v, s) = (alu.vector_active(), alu.scalar_active());
                let constant = alu.const0_writes() | alu.const1_writes() != 0;
                counts.vector += usize::from(v);
                counts.scalar += usize::from(s);
                counts.dual += usize::from(v && s);
                let mut kill = false;
                if let (true, Some(op)) = (v, alu.vector_op()) {
                    count_op(op.name);
                    kill |= op.effect == Effect::Kill;
                } else if constant {
                    count_op("const export");
                }
                if let (true, Some(op)) = (s, alu.scalar_op()) {
                    count_op(op.name);
                    kill |= op.effect == Effect::Kill;
                }
                counts.kills += usize::from(kill);
                let memory = EXPORT_ADDRESS..=EXPORT_DATA0 + 4;
                counts.memexports += usize::from(alu.export && memory.contains(&alu.vdst));
                lanes += alu.vector_writes().count_ones() + u32::from(s);
                total.scalar_ops += weight * f64::from(vector_ops(alu) + u32::from(s));
            }
            Instr::Vertex(f) => {
                counts.vfetch += 1;
                count_op(if f.mini { "vfetch_mini" } else { "vfetch_full" });
            }
            Instr::Texture(f) => {
                let name = f.op_name().unwrap_or("");
                if f.has_dest() {
                    counts.tfetch += 1;
                    total.tfetch += weight;
                    count_op(&format!("{name}{}", DIM_NAMES[usize::from(f.dim)]));
                } else {
                    count_op(name);
                }
            }
            Instr::Unknown { .. } => counts.unknown += 1,
        }
    }
    let percent = |part: f64, whole: usize| {
        if whole == 0 {
            0.0
        } else {
            100.0 * part / whole as f64
        }
    };
    let alu_rate = if total.alu > 0.0 { 48.0 / total.alu } else { f64::INFINITY };
    let tex_rate = if total.tfetch > 0.0 { 16.0 / total.tfetch } else { f64::INFINITY };
    let per_clock = alu_rate.min(tex_rate);
    Analysis {
        dual_issue_percent: percent((counts.vector + counts.scalar) as f64, 2 * counts.alu),
        lane_percent: percent(lanes.into(), 5 * counts.alu),
        alu_tex_ratio: (counts.tfetch > 0).then_some(counts.alu as f64 / counts.tfetch as f64),
        gpr_allocated: allocated,
        gpr_peak,
        gpr_peak_at,
        pressure,
        lifetimes,
        deps,
        inputs: live_in[0].registers().filter(|&(r, _)| usize::from(r) < allocated).collect(),
        fetch_depth,
        dependent_fetches,
        throughput: per_clock.is_finite().then_some(Throughput {
            per_clock,
            bound_by: if alu_rate <= tex_rate { "ALU" } else { "texture" },
        }),
        work: total,
        counts,
        opcodes,
    }
}
