//! Command line front end for `xenos-core`.

use std::io::{Read, Write};
use std::process::ExitCode;
use xenos_core::analysis::analyze;
use xenos_core::lint::{lint, x1_cost_ms, Backend, Severity, Workload, BACKENDS};
use xenos_core::presets::{find, PRESETS};
use xenos_core::program::format_hex;
use xenos_core::report::{inspect, load, Settings};
use xenos_core::transpile::{transpile, Options, Target};
use xenos_core::{disassemble, Program, Stage};

const USAGE: &str = "\
xenos-cli: Xbox 360 Xenos shader microcode tools

USAGE
    xenos-cli <command> <input> [options]

COMMANDS
    disasm      Print assembly that assembles to the same microcode
    asm         Assemble to microcode (big-endian binary with -o, else a hex dump)
    transpile   Translate to another language (--target wgsl|glsl|glsl450|hlsl)
    lint        Report hazards (--backend turnip|nvk|metal, default all)
    stats       Print instruction mix, co-issue use and register pressure
    inspect     Print everything as JSON
    presets     List the built-in shaders

INPUT
    A shader container, raw microcode, a hex dump or assembly; the kind is detected.
    `-` reads standard input and `preset:<id>` a built-in shader.

OPTIONS
    -o, --output <file>     Write there instead of to standard output
    --stage vertex|pixel    Stage of raw microcode, when the guess is wrong
    --ieee-mul              transpile: plain multiplication, 0 * inf is NaN
    --size <W>x<H>          lint, stats: resolution of the frame budget (1280x720)
    --fps <n>               lint: frame rate of the budget (60)
    --deny info|warning|error   lint: exit with 1 when a finding is at least this bad
";

#[derive(Default)]
struct Args {
    input: Option<String>,
    output: Option<String>,
    stage: Option<Stage>,
    target: Option<Target>,
    backend: Option<Backend>,
    ieee_mul: bool,
    workload: Workload,
    deny: Option<Severity>,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut out = Args::default();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let bad = |v: &str| format!("bad value '{v}' for {arg}");
        match arg.as_str() {
            "-o" | "--output" => out.output = Some(value()?),
            "--ieee-mul" => out.ieee_mul = true,
            "--stage" => {
                let v = value()?;
                out.stage = Some(match v.as_str() {
                    "vertex" | "vs" => Stage::Vertex,
                    "pixel" | "ps" => Stage::Pixel,
                    _ => return Err(bad(&v)),
                });
            }
            "--target" => {
                let v = value()?;
                out.target = Some(match v.as_str() {
                    "wgsl" => Target::Wgsl,
                    "glsl" => Target::Glsl,
                    "glsl450" => Target::Glsl450,
                    "hlsl" => Target::Hlsl,
                    _ => return Err(bad(&v)),
                });
            }
            "--backend" => {
                let v = value()?;
                out.backend = match v.as_str() {
                    "turnip" => Some(Backend::Turnip),
                    "nvk" => Some(Backend::Nvk),
                    "metal" => Some(Backend::Metal),
                    "all" => None,
                    _ => return Err(bad(&v)),
                };
            }
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or_else(|| bad(&v))?;
                out.workload.width = positive(w).ok_or_else(|| bad(&v))?;
                out.workload.height = positive(h).ok_or_else(|| bad(&v))?;
            }
            "--fps" => {
                let v = value()?;
                out.workload.fps = positive(&v).ok_or_else(|| bad(&v))?;
            }
            "--deny" => {
                let v = value()?;
                out.deny = Some(match v.as_str() {
                    "info" => Severity::Info,
                    "warning" => Severity::Warning,
                    "error" => Severity::Error,
                    _ => return Err(bad(&v)),
                });
            }
            flag if flag.starts_with('-') && flag != "-" => {
                return Err(format!("unknown option {flag}"));
            }
            _ if out.input.is_none() => out.input = Some(arg),
            _ => return Err(format!("unexpected argument '{arg}'")),
        }
    }
    Ok(out)
}

fn positive(text: &str) -> Option<u32> {
    text.parse().ok().filter(|&n| n > 0)
}

fn read(args: &Args) -> Result<Program, String> {
    let input = args.input.as_deref().ok_or("no input; see `xenos-cli help`")?;
    let bytes = if let Some(id) = input.strip_prefix("preset:") {
        let preset = find(id).ok_or(format!("no preset '{id}'; see `xenos-cli presets`"))?;
        preset.source.as_bytes().to_vec()
    } else if input == "-" {
        let mut bytes = Vec::new();
        std::io::stdin().read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        bytes
    } else {
        std::fs::read(input).map_err(|e| format!("{input}: {e}"))?
    };
    load(&bytes, args.stage).map_err(|e| format!("{input}: {e}"))
}

fn stats(program: &Program, args: &Args) -> String {
    let a = analyze(program);
    let c = &a.counts;
    let stage = if program.stage == Stage::Vertex { "vertex" } else { "pixel" };
    let ratio = a.alu_tex_ratio.map_or("no texture fetches".into(), |r| format!("{r:.2}"));
    let (alu, tex) = x1_cost_ms(program, &a, &args.workload);
    let mut out = format!(
        "stage                 {stage}\n\
         microcode             {} words, {} bytes\n\
         control flow          {} ({} exec)\n\
         ALU instructions      {} ({} vector, {} scalar, {} co-issued)\n\
         fetches               {} vertex, {} texture\n\
         dual-issue use        {:.1}%\n\
         lane use              {:.1}%\n\
         ALU:TEX               {ratio}\n\
         registers             {} allocated, {} live at most\n\
         dependent fetches     {} (longest chain {})\n",
        program.words.len(),
        program.words.len() * 12,
        c.cf,
        c.exec,
        c.alu,
        c.vector,
        c.scalar,
        c.dual,
        c.vfetch,
        c.tfetch,
        a.dual_issue_percent,
        a.lane_percent,
        a.gpr_allocated,
        a.gpr_peak,
        a.dependent_fetches.len(),
        a.fetch_depth,
    );
    if let Some(t) = &a.throughput {
        out += &format!("Xbox 360 peak rate    {:.2} per clock, {} bound\n", t.per_clock, t.bound_by);
    }
    if program.stage == Stage::Pixel {
        let Workload { width, height, .. } = args.workload;
        out += &format!("Tegra X1 best case    {alu:.2} ms ALU, {tex:.2} ms texture at {width}x{height}\n");
    }
    out += "opcodes              ";
    for (name, count) in &a.opcodes {
        out += &format!(" {name}:{count}");
    }
    out + "\n"
}

/// The report and the worst severity in it.
fn lint_text(program: &Program, args: &Args) -> (String, Option<Severity>) {
    let (mut out, mut worst) = (String::new(), None);
    let listing = xenos_core::disasm::lines(program);
    for backend in BACKENDS.into_iter().filter(|b| args.backend.is_none_or(|only| only == *b)) {
        let findings = lint(program, backend, args.workload);
        out += &format!("{backend:?}: {} finding(s)\n", findings.len());
        for f in findings {
            worst = worst.max(Some(f.severity));
            let severity = format!("{:?}", f.severity).to_lowercase();
            out += &format!("  {severity}[{}] {}\n    {}\n    fix: {}\n", f.rule, f.title, f.detail, f.fix);
            for line in f.nodes.iter().take(4).filter_map(|&n| listing.iter().find(|l| l.ir == n)) {
                out += &format!("    at {}: {}\n", line.addr, line.to_source(" "));
            }
            if f.nodes.len() > 4 {
                out += &format!("    and {} more\n", f.nodes.len() - 4);
            }
        }
    }
    (out, worst)
}

fn run() -> Result<ExitCode, String> {
    let mut argv = std::env::args().skip(1);
    let command = argv.next().unwrap_or_else(|| "help".into());
    if matches!(command.as_str(), "help" | "--help" | "-h") {
        print!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    if matches!(command.as_str(), "--version" | "-V") {
        println!("xenos-cli {}", env!("CARGO_PKG_VERSION"));
        return Ok(ExitCode::SUCCESS);
    }
    let args = parse_args(argv)?;
    let options = Options { legacy_mul: !args.ieee_mul, ..Options::default() };
    let mut code = ExitCode::SUCCESS;
    let output: Vec<u8> = match command.as_str() {
        "disasm" => disassemble(&read(&args)?).into(),
        "asm" => {
            let program = read(&args)?;
            if args.output.is_some() {
                program.to_bytes()
            } else {
                format_hex(&program.words).into()
            }
        }
        "transpile" => {
            let target = args.target.ok_or("transpile needs --target wgsl|glsl|glsl450|hlsl")?;
            let out = transpile(&read(&args)?, target, options);
            for w in &out.warnings {
                eprintln!("warning: {}", w.message);
            }
            out.code.into()
        }
        "lint" => {
            let (text, worst) = lint_text(&read(&args)?, &args);
            if args.deny.is_some_and(|limit| worst >= Some(limit)) {
                code = ExitCode::from(1);
            }
            text.into()
        }
        "stats" => stats(&read(&args)?, &args).into(),
        "inspect" => {
            let settings = Settings { options, workload: args.workload };
            let report = inspect(&read(&args)?, &settings);
            serde_json::to_vec(&report).map_err(|e| e.to_string())?
        }
        "presets" => PRESETS
            .iter()
            .map(|p| format!("{:<12}{:<8}{}\n", p.id, format!("{:?}", p.stage).to_lowercase(), p.summary))
            .collect::<String>()
            .into(),
        other => return Err(format!("unknown command '{other}'; see `xenos-cli help`")),
    };
    match &args.output {
        Some(path) => std::fs::write(path, output).map_err(|e| format!("{path}: {e}"))?,
        None => {
            // A closed pipe, as with `| head`, is not an error.
            let mut stdout = std::io::stdout().lock();
            let _ = stdout.write_all(&output).and_then(|()| stdout.flush());
        }
    }
    Ok(code)
}

fn main() -> ExitCode {
    run().unwrap_or_else(|message| {
        eprintln!("error: {message}");
        ExitCode::from(2)
    })
}
