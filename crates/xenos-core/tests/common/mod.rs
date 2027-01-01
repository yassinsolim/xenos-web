#![allow(dead_code)]
//! Shared by the integration tests: a seeded generator and compilers for the generated code.

use xenos_core::isa::*;
use xenos_core::transpile::{transpile, Options, Target};
use xenos_core::{Program, Stage};

/// SplitMix64: deterministic, so a failure names a seed that reproduces it.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn words(&mut self) -> Words {
        [self.next() as u32, self.next() as u32, self.next() as u32]
    }
}

/// A random word whose opcodes are defined. Everything else is arbitrary.
pub fn defined_word(rng: &mut Rng, fetch: bool) -> Words {
    loop {
        let w = rng.words();
        if !matches!(Instr::decode(w, fetch), Instr::Unknown { .. }) {
            return w;
        }
    }
}

/// A random shader with valid control flow: clauses only, so it always ends.
pub fn random_program(rng: &mut Rng, stage: Stage) -> Program {
    let clauses = 1 + rng.below(4) as usize;
    let cf_words = clauses.div_ceil(2);
    let mut cfs = Vec::new();
    let mut body = Vec::new();
    for i in 0..clauses {
        let count = 1 + rng.below(6) as u8;
        let mut seq = 0;
        for k in 0..count {
            let fetch = rng.below(4) == 0;
            let mut word = defined_word(rng, fetch);
            if fetch && stage == Stage::Vertex && rng.below(2) == 0 {
                word[0] &= !31;
            }
            seq |= u16::from(fetch) << (2 * k);
            body.push(word);
        }
        let cond = match rng.below(4) {
            0 => Cond::Pred(rng.below(2) == 0),
            1 => Cond::Bool(rng.below(256) as u8, rng.below(2) == 0),
            _ => Cond::Always,
        };
        cfs.push(
            Cf::Exec(Exec {
                addr: (cf_words + body.len()) as u16 - u16::from(count),
                count,
                yields: false,
                seq,
                vc: 0,
                cond,
                clean: true,
                end: i + 1 == clauses,
            })
            .encode(),
        );
    }
    if cfs.len() % 2 == 1 {
        cfs.push(0);
    }
    let mut words: Vec<Words> = cfs.chunks(2).map(|p| Cf::pack(p[0], p[1])).collect();
    words.extend(body);
    Program::from_words(words, Some(stage)).expect("generated program")
}

fn validate(module: &naga::Module) -> Result<(), String> {
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(module)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

pub fn check_wgsl(code: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(code).map_err(|e| e.emit_to_string(code))?;
    validate(&module)
}

pub fn check_glsl450(code: &str, stage: Stage) -> Result<(), String> {
    let stage = match stage {
        Stage::Vertex => naga::ShaderStage::Vertex,
        Stage::Pixel => naga::ShaderStage::Fragment,
    };
    let module = naga::front::glsl::Frontend::default()
        .parse(&naga::front::glsl::Options::from(stage), code)
        .map_err(|e| e.emit_to_string(code))?;
    validate(&module)
}

/// Compiles with the Direct3D shader compiler that ships with Windows.
#[cfg(windows)]
pub fn check_hlsl(code: &str, stage: Stage) -> Result<(), String> {
    use std::ffi::{c_char, c_void};
    use std::ptr::null;

    #[repr(C)]
    struct BlobVtable {
        query_interface: *const c_void,
        add_ref: *const c_void,
        release: unsafe extern "system" fn(*mut Blob) -> u32,
        pointer: unsafe extern "system" fn(*mut Blob) -> *const u8,
        size: unsafe extern "system" fn(*mut Blob) -> usize,
    }
    #[repr(C)]
    struct Blob {
        vtable: *const BlobVtable,
    }
    type Compile = unsafe extern "system" fn(
        data: *const u8,
        size: usize,
        name: *const c_char,
        defines: *const c_void,
        include: *const c_void,
        entry: *const c_char,
        target: *const c_char,
        flags1: u32,
        flags2: u32,
        code: *mut *mut Blob,
        errors: *mut *mut Blob,
    ) -> i32;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    static COMPILE: std::sync::LazyLock<Compile> = std::sync::LazyLock::new(|| {
        // SAFETY: the library is a Windows component and the type is its documented signature.
        unsafe {
            let module = LoadLibraryA(c"d3dcompiler_47.dll".as_ptr());
            assert!(!module.is_null(), "d3dcompiler_47.dll is missing");
            let compile = GetProcAddress(module, c"D3DCompile".as_ptr());
            assert!(!compile.is_null(), "D3DCompile is missing");
            std::mem::transmute::<*mut c_void, Compile>(compile)
        }
    });
    const SKIP_OPTIMIZATION: u32 = 1 << 2;
    let target = match stage {
        Stage::Vertex => c"vs_5_0",
        Stage::Pixel => c"ps_5_0",
    };
    let (mut blob, mut errors) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: every pointer is valid for the call; the blobs are released exactly once.
    unsafe {
        let status = (*COMPILE)(
            code.as_ptr(),
            code.len(),
            null(),
            null(),
            null(),
            c"main".as_ptr(),
            target.as_ptr(),
            SKIP_OPTIMIZATION,
            0,
            &mut blob,
            &mut errors,
        );
        let mut text = String::new();
        if !errors.is_null() {
            let v = &*(*errors).vtable;
            let bytes = std::slice::from_raw_parts((v.pointer)(errors), (v.size)(errors));
            text = String::from_utf8_lossy(bytes).into_owned();
            (v.release)(errors);
        }
        if !blob.is_null() {
            ((*(*blob).vtable).release)(blob);
        }
        if status < 0 {
            Err(text)
        } else {
            Ok(())
        }
    }
}

#[cfg(not(windows))]
pub fn check_hlsl(_code: &str, _stage: Stage) -> Result<(), String> {
    Ok(())
}

/// Translates to every target and compiles the results.
pub fn check_targets(program: &Program, what: &str) {
    for legacy_mul in [true, false] {
        let options = Options { legacy_mul, instrument: false };
        for target in [Target::Wgsl, Target::Glsl450, Target::Hlsl] {
            let code = transpile(program, target, options).code;
            let result = match target {
                Target::Wgsl => check_wgsl(&code),
                Target::Hlsl => check_hlsl(&code, program.stage),
                _ => check_glsl450(&code, program.stage),
            };
            if let Err(e) = result {
                let numbered: String =
                    code.lines().enumerate().map(|(i, l)| format!("{:4} {l}\n", i + 1)).collect();
                panic!("{what}, {target:?}, legacy_mul {legacy_mul}:\n{e}\n{numbered}");
            }
        }
    }
}
