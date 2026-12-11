//! The webview is untrusted: it must not be granted the filesystem or native
//! dialogs, and only the window actions the title bar uses. File pickers open from Rust and the webview refers to projects and
//! models by id.

use std::{fs, path::Path};

fn permissions(path: &Path) -> Vec<String> {
    let json: serde_json::Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    json["permissions"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|p| match p {
                    serde_json::Value::String(s) => Some(s.clone()),
                    serde_json::Value::Object(o) => o
                        .get("identifier")
                        .and_then(|i| i.as_str())
                        .map(String::from),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn no_capability_grants_fs_or_dialog() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("capabilities");
    let mut checked = 0;
    for entry in fs::read_dir(&dir).unwrap().flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "json") {
            checked += 1;
            for p in permissions(&path) {
                assert!(
                    !p.starts_with("fs:") && !p.starts_with("dialog:"),
                    "{} grants {p}",
                    path.display()
                );
            }
        }
    }
    assert!(checked > 0, "no capability files found");
}

/// The title bar on Windows and Linux drives the window itself. Anything else
/// under `core:window:` (resize, set-title, destroy, ...) is not granted by
/// accident: it has to be added here on purpose.
#[test]
fn window_permissions_are_only_the_ones_the_title_bar_uses() {
    const ALLOWED: [&str; 5] = [
        "core:window:allow-start-dragging",
        "core:window:allow-minimize",
        "core:window:allow-toggle-maximize",
        "core:window:allow-close",
        "core:window:allow-is-maximized",
    ];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("capabilities");
    for entry in fs::read_dir(&dir).unwrap().flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "json") {
            for p in permissions(&path) {
                if p.starts_with("core:window:") {
                    assert!(
                        ALLOWED.contains(&p.as_str()),
                        "{} grants {p}, which the title bar does not use",
                        path.display()
                    );
                }
            }
        }
    }
}
