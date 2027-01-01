//! WebAssembly interface: one call that takes a JSON request and returns a JSON response.
//!
//! The host writes the request into memory from [`xe_alloc`], calls [`xe_call`] and reads the
//! response at the returned address: a little-endian `u32` length, then UTF-8 text. It stays valid
//! until the next call.

use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use xenos_core::asm::AsmError;
use xenos_core::presets::{Preset, PRESETS};
use xenos_core::program::parse_hex;
use xenos_core::report::{inspect, load, load_text, LoadError, Report, Settings};
use xenos_core::Stage;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
enum Request {
    Presets,
    /// Assembly or a hex dump.
    Text {
        text: String,
        stage: Option<Stage>,
        #[serde(default)]
        settings: Settings,
    },
    /// The bytes of a file, as hex.
    File {
        hex: String,
        stage: Option<Stage>,
        #[serde(default)]
        settings: Settings,
    },
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum Response {
    Presets(&'static [Preset]),
    Report(Box<Report>),
    Errors(Vec<AsmError>),
}

fn answer(request: Request) -> Response {
    let (program, settings) = match request {
        Request::Presets => return Response::Presets(&PRESETS),
        Request::Text { text, stage, settings } => (load_text(&text, stage), settings),
        Request::File { hex, stage, settings } => {
            (parse_hex(&hex).map_err(LoadError::Decode).and_then(|b| load(&b, stage)), settings)
        }
    };
    match program {
        Ok(program) => Response::Report(Box::new(inspect(&program, &settings))),
        Err(e) => Response::Errors(e.messages()),
    }
}

/// Handles one request. Malformed JSON is reported as an error response.
pub fn call(request: &[u8]) -> String {
    let response = match serde_json::from_slice(request) {
        Ok(request) => answer(request),
        Err(e) => Response::Errors(vec![AsmError { line: 0, message: format!("bad request: {e}") }]),
    };
    serde_json::to_string(&response).expect("responses have string keys only")
}

thread_local! {
    static REQUEST: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static RESPONSE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Returns room for a request of `len` bytes.
#[unsafe(no_mangle)]
pub extern "C" fn xe_alloc(len: usize) -> *mut u8 {
    REQUEST.with_borrow_mut(|r| {
        r.clear();
        r.resize(len, 0);
        r.as_mut_ptr()
    })
}

/// Handles the request written to the last [`xe_alloc`].
#[unsafe(no_mangle)]
pub extern "C" fn xe_call() -> *const u8 {
    let text = REQUEST.with_borrow(|r| call(r));
    RESPONSE.with_borrow_mut(|out| {
        out.clear();
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
        out.as_ptr()
    })
}
