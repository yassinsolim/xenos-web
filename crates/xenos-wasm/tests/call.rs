use serde_json::{json, Value};

fn call(request: Value) -> Value {
    serde_json::from_str(&xenos_wasm::call(request.to_string().as_bytes())).unwrap()
}

#[test]
fn text_and_file_give_the_same_report() {
    let text = call(json!({"op": "text", "text": "xps_3_0\nexece\nmov oC0, r0\n"}));
    let hex = text["report"]["hex"].as_str().unwrap();
    let file = call(json!({"op": "file", "hex": hex}));
    assert_eq!(text, file);
}

#[test]
fn settings_reach_the_translation() {
    let source = "xps_3_0\nexece\nmul oC0, r0, r1\n";
    let plain = call(json!({"op": "text", "text": source, "settings": {"options": {"legacyMul": false}}}));
    let legacy = call(json!({"op": "text", "text": source}));
    let code = |r: &Value| r["report"]["targets"]["wgsl"]["code"].as_str().unwrap().to_string();
    assert!(!code(&plain).contains("xe_mul") && code(&legacy).contains("xe_mul"));
}

#[test]
fn errors_come_back_as_data() {
    let r = call(json!({"op": "text", "text": "xps_3_0\nexece\nbogus r1\n"}));
    assert_eq!(r["errors"][0]["line"], 3);
    assert_eq!(call(json!({"op": "file", "hex": "00"}))["errors"][0]["line"], 0);
    assert!(call(json!({"op": "nope"}))["errors"][0]["message"].as_str().unwrap().contains("bad request"));
}
