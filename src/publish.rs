//! Put a GGUF on the configured Hub and report exactly what was published: the
//! commit and SHA-256 that a model version is made of.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::hf_upload::{UploadConfig, UploadProgress};
use crate::jobs::Reporter;

/// What to publish, as it is stored with the job. The token is not part of it:
/// it comes from `HF_TOKEN`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishRequest {
    pub file: PathBuf,
    /// `owner/name`.
    pub repo_id: String,
    /// The file's name in the repo; its own name by default.
    pub path_in_repo: Option<String>,
    /// Anyone may download it. Off unless asked for.
    #[serde(default)]
    pub public: bool,
    /// The Hub the caller expects to publish to.
    pub hub: Option<String>,
    pub message: Option<String>,
}

/// The Hub `HF_ENDPOINT` names, once the request is known to mean that one.
///
/// A request can't choose another: `HF_TOKEN` goes with the upload, so where it
/// goes is the person's setting, not an argument an agent fills in.
fn hub_for(request: &PublishRequest) -> Result<String> {
    let configured = crate::hub::url("")?;
    if let Some(asked) = &request.hub {
        anyhow::ensure!(
            asked.trim_end_matches('/') == configured,
            "This `onde` publishes to {configured}. To publish to {asked}, set HF_ENDPOINT \
             and HF_TOKEN for that Hub and start `onde` again."
        );
    }
    Ok(configured)
}

/// The name the file gets in the repo.
fn path_in_repo(request: &PublishRequest) -> Result<String> {
    let name = match &request.path_in_repo {
        Some(path) => path.clone(),
        None => request
            .file
            .file_name()
            .and_then(|name| name.to_str())
            .context("The file has no name.")?
            .to_string(),
    };
    anyhow::ensure!(
        !name.is_empty()
            && !name.contains('\\')
            && name.split('/').all(|part| !matches!(part, "" | "." | "..")),
        "`{name}` is not a path inside a repo."
    );
    Ok(name)
}

/// Fail at once on what would otherwise fail after the job has started.
pub fn check(request: &PublishRequest) -> Result<()> {
    anyhow::ensure!(
        request.file.is_absolute() && request.file.is_file(),
        "`file` must be the full path of a file: {}",
        request.file.display()
    );
    anyhow::ensure!(
        request.file.extension().is_some_and(|e| e == "gguf"),
        "`file` must be a .gguf file."
    );
    anyhow::ensure!(
        is_owner_name(&request.repo_id),
        "`repo_id` must look like owner/name."
    );
    path_in_repo(request)?;
    hub_for(request)?;
    token()?;
    Ok(())
}

/// Whether `id` is `owner/name`, safe to put in a URL or a path.
pub(crate) fn is_owner_name(id: &str) -> bool {
    let parts: Vec<_> = id.split('/').collect();
    parts.len() == 2
        && parts.iter().all(|part| {
            !part.is_empty()
                && !part.starts_with('.')
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        })
}

fn token() -> Result<String> {
    let token = crate::config::hf_token();
    anyhow::ensure!(
        !token.is_empty(),
        "Set HF_TOKEN to a write token for the Hub, then start `onde` again."
    );
    Ok(token)
}

/// Whether a repo that already exists can be downloaded by anyone. Creating a
/// repo leaves an existing one as it is, so this is checked before uploading.
async fn is_public(token: &str, repo_id: &str) -> Result<bool> {
    let response = reqwest::Client::new()
        .get(crate::hub::url(&format!("/api/models/{repo_id}"))?)
        .bearer_auth(token)
        .send()
        .await
        .context("Could not reach the Hub.")?;
    if response.status().as_u16() == 404 {
        return Ok(false);
    }
    let body: Value = response
        .error_for_status()
        .context("Could not look up the repo.")?
        .json()
        .await?;
    // Only an explicit `true` counts as private.
    Ok(body["private"].as_bool() != Some(true))
}

/// Upload, and return what a model version needs.
pub async fn run(request: PublishRequest, reporter: Reporter) -> Result<Value> {
    check(&request)?;
    let hub = hub_for(&request)?;
    let token = token()?;
    let file_name = path_in_repo(&request)?;
    anyhow::ensure!(
        request.public || !is_public(&token, &request.repo_id).await?,
        "{} is already public. Publish to another repo, or pass `public` to publish there.",
        request.repo_id
    );

    let config = UploadConfig {
        file_path: request.file.clone(),
        repo_id: request.repo_id.clone(),
        path_in_repo: file_name.clone(),
        hf_token: token,
        commit_message: request
            .message
            .clone()
            .unwrap_or_else(|| format!("Publish {}", short_name(&request.file))),
        private: !request.public,
        extra_files: Vec::new(),
        tag: None,
    };
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let report = tokio::spawn(async move {
        let mut last = String::new();
        while let Some(event) = rx.recv().await {
            let line = describe(&event);
            if line != last {
                reporter.progress(line.clone());
                last = line;
            }
        }
    });
    let published = crate::hf_upload::upload(&config, &tx).await;
    drop(tx);
    let _ = report.await;
    let published = published?;

    Ok(json!({
        "hub": hub,
        "repo_id": request.repo_id,
        "revision": published.revision.context(
            "The file was uploaded, but the Hub did not say which commit holds it."
        )?,
        "gguf_file": file_name,
        "sha256": published.sha256,
        "size_bytes": published.size_bytes,
        "public": request.public,
    }))
}

fn short_name(file: &Path) -> String {
    file.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

fn describe(event: &UploadProgress) -> String {
    let percent = |done: u64, total: u64| done.saturating_mul(100) / total.max(1);
    match event {
        UploadProgress::CreatingRepo => "Creating the repo".to_string(),
        UploadProgress::Hashing {
            bytes_done,
            bytes_total,
        } => format!("Hashing {}%", percent(*bytes_done, *bytes_total)),
        UploadProgress::Uploading {
            bytes_sent,
            bytes_total,
        } => format!("Uploading {}%", percent(*bytes_sent, *bytes_total)),
        UploadProgress::Committing => "Committing".to_string(),
        UploadProgress::Done { .. } => "Uploaded".to_string(),
        UploadProgress::Failed(error) => error.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(file: &Path) -> PublishRequest {
        PublishRequest {
            file: file.to_path_buf(),
            repo_id: "me/model".to_string(),
            path_in_repo: None,
            public: false,
            hub: None,
            message: None,
        }
    }

    #[test]
    fn a_request_cannot_send_the_token_somewhere_else() {
        let asked = |hub: &str| PublishRequest {
            hub: Some(hub.to_string()),
            ..request(Path::new("/tmp/m.gguf"))
        };
        let configured = crate::hub::url("").unwrap();
        assert_eq!(
            hub_for(&asked(&format!("{configured}/"))).unwrap(),
            configured
        );
        assert!(hub_for(&asked("https://attacker.example.com")).is_err());
    }

    #[test]
    fn keeps_the_file_inside_the_repo() {
        let mut request = request(Path::new("/tmp/tuned.gguf"));
        assert_eq!(path_in_repo(&request).unwrap(), "tuned.gguf");
        for bad in ["../x.gguf", "/x.gguf", "a//b", "a\\b", ""] {
            request.path_in_repo = Some(bad.to_string());
            assert!(path_in_repo(&request).is_err(), "{bad}");
        }
    }

    #[test]
    fn refuses_what_is_not_a_gguf_or_a_repo() {
        let dir = tempfile::tempdir().unwrap();
        let text = dir.path().join("notes.txt");
        std::fs::write(&text, "x").unwrap();
        assert!(check(&request(&text)).is_err());
        assert!(check(&request(Path::new("relative.gguf"))).is_err());

        let gguf = dir.path().join("m.gguf");
        std::fs::write(&gguf, "x").unwrap();
        for repo in ["model", "a/b/c", "a/..", "a/b?x"] {
            let mut bad = request(&gguf);
            bad.repo_id = repo.to_string();
            assert!(check(&bad).is_err(), "{repo}");
        }
    }
}
