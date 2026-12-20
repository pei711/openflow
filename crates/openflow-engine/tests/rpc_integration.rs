use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

#[test]
fn rpc_server_round_trips_core_methods() {
    let ws = tempfile::tempdir().unwrap();
    let target = ws.path().join("demo.txt");
    std::fs::write(&target, "alpha\n").unwrap();

    let bin = env!("CARGO_BIN_EXE_openflow-engine");
    let mut child = Command::new(bin)
        .args(["--workspace", ws.path().to_str().unwrap(), "serve"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn openflow-engine serve");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let mut call = |id: u64, method: &str, params: Value| -> Value {
        let req = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        let resp: Value = serde_json::from_str(line.trim()).expect("valid json-rpc response");
        assert!(resp.get("error").is_none(), "rpc error for {method}: {resp}");
        resp["result"].clone()
    };

    let health = call(1, "engine.health", json!({}));
    assert_eq!(health["ok"], true);

    call(
        2,
        "memory.append_summary",
        json!({ "session_key": "s1", "text": "Implemented tokio lane scheduler and RRF memory" }),
    );
    let hits = call(3, "memory.search", json!({ "query": "tokio scheduler", "limit": 3 }));
    assert_eq!(hits["hits"].as_array().unwrap().len(), 1);

    let rec = call(
        4,
        "checkpoint.record_step",
        json!({
            "session_key": "s1",
            "step_index": 0,
            "idempotency_key": "write-demo",
            "tool_name": "write_file",
            "tool_result": { "ok": true },
            "tracked_files": ["demo.txt"]
        }),
    );
    assert_eq!(rec["idempotency_key"], "write-demo");

    let clean = call(5, "checkpoint.verify_resume", json!({ "session_key": "s1" }));
    assert_eq!(clean["can_resume"], true);
    assert_eq!(clean["drift_detected"], false);

    // Trigger external drift.
    std::fs::write(&target, "external edit\n").unwrap();
    let drifted = call(6, "checkpoint.verify_resume", json!({ "session_key": "s1" }));
    assert_eq!(drifted["can_resume"], false);
    assert_eq!(drifted["drift_detected"], true);
    assert_eq!(drifted["drifted_files"], json!(["demo.txt"]));

    let bad_cfg = call(
        7,
        "sandbox.validate_config",
        json!({ "network": { "type": "allowlist", "domains": [] } }),
    );
    assert_eq!(bad_cfg["valid"], false);

    let blocked = call(
        8,
        "sandbox.check_command",
        json!({ "command": "npm install react" }),
    );
    assert_eq!(blocked["allowed"], false);

    call(9, "sandbox.set_mode", json!({ "mode": "install" }));
    let allowed = call(
        10,
        "sandbox.check_command",
        json!({ "command": "npm install react" }),
    );
    assert_eq!(allowed["allowed"], true);

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
}
