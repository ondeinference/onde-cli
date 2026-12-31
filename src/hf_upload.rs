//! Upload fine-tuned GGUF models to a HuggingFace repository.
//!
//! Uses the HuggingFace Hub LFS upload flow:
//!   1. `POST /api/repos/create` — create the repo (409 = already exists, OK)
//!   2. `POST /api/models/{repo}/preupload/main` — check upload mode
//!   3. Compute SHA-256 of the local file
//!   4. `POST /{repo}.git/info/lfs/objects/batch` — get the S3 upload URL
//!   5. `PUT {s3_url}` — stream the file to S3
//!   6. `POST /{repo}.git/info/lfs/objects/verify` — confirm the upload
//!   7. `POST /api/models/{repo}/commit/main` — create the commit (ndjson),
//!      with any extra files as regular entries next to the LFS pointer
//!   8. `POST /api/models/{repo}/tag/main` — optional tag
//!
//! Progress is reported through a `tokio::sync::mpsc::UnboundedSender` so the
//! TUI can drive a progress bar without blocking.

use std::path::PathBuf;

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Everything needed to upload a single file to HuggingFace.
pub struct UploadConfig {
    /// Path to the local `.gguf` file.
    pub file_path: PathBuf,
    /// Full repo identifier, e.g. `ondeinference/qwen2.5-0.5b-finetuned`.
    pub repo_id: String,
    /// Destination filename inside the repo, e.g. `model-finetuned-q8_0.gguf`.
    pub path_in_repo: String,
    /// HuggingFace Bearer token.
    pub hf_token: String,
    /// Commit message shown on HuggingFace.
    pub commit_message: String,
    /// Create the repo as private. Only applies when the repo does not exist yet.
    pub private: bool,
    /// Extra small text files committed together with the model, as
    /// `(path_in_repo, local_path)`, e.g. `README.md` and `LICENSE`.
    pub extra_files: Vec<(String, PathBuf)>,
    /// Git tag to create on `main` after the commit lands.
    pub tag: Option<String>,
}

/// Progress updates emitted during the upload.
pub enum UploadProgress {
    /// About to create (or confirm) the HuggingFace repo.
    CreatingRepo,
    /// Computing SHA-256 hash of the local file.
    Hashing { bytes_done: u64, bytes_total: u64 },
    /// Streaming file bytes to the server.
    Uploading { bytes_sent: u64, bytes_total: u64 },
    /// Creating the commit on HuggingFace.
    Committing,
    /// Upload finished successfully.
    Done { url: String },
    /// Something went wrong.
    Failed(String),
}

/// What an upload put on the Hub.
pub struct Published {
    /// The commit holding the file, if the Hub named it.
    pub revision: Option<String>,
    pub sha256: String,
    pub size_bytes: u64,
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Spawn-friendly wrapper that never returns an error — failures are sent
/// through `tx` as [`UploadProgress::Failed`] instead.
pub async fn start_upload(
    config: UploadConfig,
    tx: tokio::sync::mpsc::UnboundedSender<UploadProgress>,
) {
    if let Err(error) = upload(&config, &tx).await {
        eprintln!("[upload] error: {error:#}");
        let _ = tx.send(UploadProgress::Failed(format!("{error:#}")));
    }
}

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

/// Size of each chunk streamed during upload (1 MiB).
const CHUNK_SIZE: usize = 1_048_576;

/// Size of each chunk read during SHA-256 hashing (4 MiB).
const HASH_CHUNK_SIZE: usize = 4 * 1_048_576;

/// Upload, and say what landed.
pub async fn upload(
    config: &UploadConfig,
    tx: &tokio::sync::mpsc::UnboundedSender<UploadProgress>,
) -> Result<Published> {
    let client = reqwest::Client::builder()
        .user_agent("onde-cli/0.2")
        .redirect(reqwest::redirect::Policy::limited(10))
        .timeout(std::time::Duration::from_secs(7200))
        .build()
        .context("failed to build HTTP client")?;

    let file_size = std::fs::metadata(&config.file_path)
        .with_context(|| format!("failed to stat {}", config.file_path.display()))?
        .len();

    // -- Step 1: Create the repo (or confirm it already exists) ---------------

    let _ = tx.send(UploadProgress::CreatingRepo);
    create_repo(&client, &config.hf_token, &config.repo_id, config.private).await?;

    // -- Step 2: Preupload check ----------------------------------------------

    let upload_mode = preupload_check(
        &client,
        &config.hf_token,
        &config.repo_id,
        &config.path_in_repo,
        file_size,
    )
    .await?;

    eprintln!("[upload] upload mode: {upload_mode}");

    // -- Step 3: Compute SHA-256 of the file ----------------------------------

    let _ = tx.send(UploadProgress::Hashing {
        bytes_done: 0,
        bytes_total: file_size,
    });

    let sha256 = compute_sha256(&config.file_path, file_size, tx).await?;
    eprintln!("[upload] sha256: {sha256}");

    let revision = if upload_mode == "lfs" {
        // -- Step 4: LFS batch — get the S3 upload URL ------------------------

        let lfs_info = lfs_batch(
            &client,
            &config.hf_token,
            &config.repo_id,
            &sha256,
            file_size,
        )
        .await?;

        match lfs_info {
            LfsBatchResult::AlreadyExists => {
                eprintln!("[upload] LFS object already exists, skipping upload");
            }
            LfsBatchResult::NeedsXet(target) => {
                crate::xet_upload::upload(&target, &config.file_path, &sha256, |bytes_sent| {
                    let _ = tx.send(UploadProgress::Uploading {
                        bytes_sent,
                        bytes_total: file_size,
                    });
                })
                .await?;

                // Sent to the Hub only, never to a URL it points elsewhere.
                let token = if crate::hub::owns(&target.verify_url)? {
                    format!("Bearer {}", config.hf_token)
                } else {
                    String::new()
                };
                lfs_verify(&client, &target.verify_url, &token, &sha256, file_size).await?;
            }
            LfsBatchResult::NeedsUpload {
                upload_url,
                verify_url,
                verify_token,
            } => {
                // -- Step 5: PUT to S3 ----------------------------------------

                let _ = tx.send(UploadProgress::Uploading {
                    bytes_sent: 0,
                    bytes_total: file_size,
                });

                upload_to_s3(&client, &upload_url, &config.file_path, file_size, tx).await?;

                // -- Step 6: LFS verify ---------------------------------------

                lfs_verify(&client, &verify_url, &verify_token, &sha256, file_size).await?;
            }
        }

        // -- Step 7: Commit with LFS pointer ----------------------------------

        let _ = tx.send(UploadProgress::Committing);

        commit(
            &client,
            config,
            CommitMainFile::Lfs {
                sha256: &sha256,
                file_size,
            },
        )
        .await?
    } else {
        // Regular (non-LFS) commit for small files.
        let _ = tx.send(UploadProgress::Uploading {
            bytes_sent: 0,
            bytes_total: file_size,
        });

        let content = tokio::fs::read(&config.file_path)
            .await
            .with_context(|| format!("failed to read {}", config.file_path.display()))?;
        let _ = tx.send(UploadProgress::Committing);
        commit(&client, config, CommitMainFile::Inline { content }).await?
    };

    if let Some(tag) = &config.tag {
        create_tag(&client, &config.hf_token, &config.repo_id, tag).await?;
    }

    let model_url = crate::hub::url(&format!("/{}", config.repo_id))?;
    let _ = tx.send(UploadProgress::Done { url: model_url });

    Ok(Published {
        revision,
        sha256,
        size_bytes: file_size,
    })
}

// ---------------------------------------------------------------------------
// Step 1: Create repo
// ---------------------------------------------------------------------------

async fn create_repo(
    client: &reqwest::Client,
    token: &str,
    repo_id: &str,
    private: bool,
) -> Result<()> {
    // The HF API expects "name" (repo only) and "organization" as separate fields.
    let create_body = if let Some((org, name)) = repo_id.split_once('/') {
        serde_json::json!({
            "type": "model",
            "name": name,
            "organization": org,
            "private": private,
            "sdk": "onde-cli"
        })
    } else {
        serde_json::json!({
            "type": "model",
            "name": repo_id,
            "private": private,
            "sdk": "onde-cli"
        })
    };

    let response = client
        .post(crate::hub::url("/api/repos/create")?)
        .bearer_auth(token)
        .json(&create_body)
        .send()
        .await
        .context("failed to reach HuggingFace API")?;

    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    eprintln!("[upload] create repo: {status} {body}");

    // 200 = created, 409 = already exists — both are fine.
    if !status.is_success() && status.as_u16() != 409 {
        anyhow::bail!("failed to create repo {repo_id}: {status} {body}");
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Step 2: Preupload check
// ---------------------------------------------------------------------------

async fn preupload_check(
    client: &reqwest::Client,
    token: &str,
    repo_id: &str,
    path_in_repo: &str,
    file_size: u64,
) -> Result<String> {
    let body = serde_json::json!({
        "files": [{
            "path": path_in_repo,
            "size": file_size,
            "sample": ""
        }]
    });

    let url = crate::hub::url(&format!("/api/models/{repo_id}/preupload/main"))?;

    let response = client
        .post(&url)
        .bearer_auth(token)
        .json(&body)
        .send()
        .await
        .context("preupload check failed")?;

    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    eprintln!("[upload] preupload: {status} {text}");

    if !status.is_success() {
        // Default to LFS for large files if preupload endpoint fails.
        if file_size > 10_000_000 {
            return Ok("lfs".to_string());
        }
        anyhow::bail!("preupload check failed: {status} {text}");
    }

    // Parse: {"files":[{"path":"...","uploadMode":"lfs"|"regular",...}],...}
    let parsed: serde_json::Value =
        serde_json::from_str(&text).context("failed to parse preupload response")?;

    let upload_mode = parsed
        .get("files")
        .and_then(|f| f.as_array())
        .and_then(|arr| arr.first())
        .and_then(|entry| entry.get("uploadMode"))
        .and_then(|v| v.as_str())
        .unwrap_or("lfs")
        .to_string();

    Ok(upload_mode)
}

// ---------------------------------------------------------------------------
// Step 3: Compute SHA-256
// ---------------------------------------------------------------------------

async fn compute_sha256(
    path: &std::path::Path,
    file_size: u64,
    tx: &tokio::sync::mpsc::UnboundedSender<UploadProgress>,
) -> Result<String> {
    use std::io::Read;

    let path = path.to_path_buf();
    let tx = tx.clone();

    tokio::task::spawn_blocking(move || {
        let mut file = std::fs::File::open(&path)
            .with_context(|| format!("failed to open {}", path.display()))?;

        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; HASH_CHUNK_SIZE];
        let mut done: u64 = 0;

        loop {
            let n = file
                .read(&mut buf)
                .with_context(|| format!("failed to read {}", path.display()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            done += n as u64;

            let _ = tx.send(UploadProgress::Hashing {
                bytes_done: done,
                bytes_total: file_size,
            });
        }

        let hash = hasher.finalize();
        let hex: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        Ok(hex)
    })
    .await
    .context("SHA-256 task panicked")?
}

// ---------------------------------------------------------------------------
// Step 4: LFS batch
// ---------------------------------------------------------------------------

enum LfsBatchResult {
    /// The object already exists on the server; no upload needed.
    AlreadyExists,
    /// The object goes to the Hub's Xet storage.
    NeedsXet(crate::xet_upload::XetTarget),
    /// The object must be uploaded to the given URL.
    NeedsUpload {
        upload_url: String,
        verify_url: String,
        verify_token: String,
    },
}

async fn lfs_batch(
    client: &reqwest::Client,
    token: &str,
    repo_id: &str,
    sha256: &str,
    file_size: u64,
) -> Result<LfsBatchResult> {
    let url = crate::hub::url(&format!("/{repo_id}.git/info/lfs/objects/batch"))?;

    // huggingface.co is asked for plain LFS, as before. Another Hub may keep
    // large files in Xet storage and take them no other way.
    let transfers: &[&str] = if crate::hub::is_custom()? {
        &["basic", "xet"]
    } else {
        &["basic"]
    };

    let body = serde_json::json!({
        "operation": "upload",
        "transfers": transfers,
        "objects": [{
            "oid": sha256,
            "size": file_size
        }],
        "hash_algo": "sha256"
    });

    let response = client
        .post(&url)
        .bearer_auth(token)
        .header("Accept", "application/vnd.git-lfs+json")
        .header("Content-Type", "application/vnd.git-lfs+json")
        .json(&body)
        .send()
        .await
        .context("LFS batch request failed")?;

    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    eprintln!(
        "[upload] lfs batch: {status} (response len: {})",
        text.len()
    );

    if !status.is_success() {
        anyhow::bail!("LFS batch failed: {status} {text}");
    }

    let parsed: serde_json::Value =
        serde_json::from_str(&text).context("failed to parse LFS batch response")?;

    let obj = parsed
        .get("objects")
        .and_then(|o| o.as_array())
        .and_then(|a| a.first())
        .context("no objects in LFS batch response")?;

    if let Some(message) = obj
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(|message| message.as_str())
    {
        anyhow::bail!("LFS batch refused the file: {message}");
    }

    // If there are no "actions", the object already exists on the server.
    let actions = match obj.get("actions") {
        Some(a) => a,
        None => return Ok(LfsBatchResult::AlreadyExists),
    };

    if parsed.get("transfer").and_then(|t| t.as_str()) == Some("xet") {
        let target = crate::xet_upload::XetTarget::from_actions(actions, token)?;
        return Ok(LfsBatchResult::NeedsXet(target));
    }

    let upload_url = actions
        .get("upload")
        .and_then(|u| u.get("href"))
        .and_then(|v| v.as_str())
        .context("no upload href in LFS batch response")?
        .to_string();

    let verify_url = actions
        .get("verify")
        .and_then(|v| v.get("href"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let verify_token = actions
        .get("verify")
        .and_then(|v| v.get("header"))
        .and_then(|h| h.get("Authorization"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Ok(LfsBatchResult::NeedsUpload {
        upload_url,
        verify_url,
        verify_token,
    })
}

// ---------------------------------------------------------------------------
// Step 5: Upload to S3
// ---------------------------------------------------------------------------

async fn upload_to_s3(
    client: &reqwest::Client,
    upload_url: &str,
    file_path: &std::path::Path,
    file_size: u64,
    tx: &tokio::sync::mpsc::UnboundedSender<UploadProgress>,
) -> Result<()> {
    let file = tokio::fs::File::open(file_path)
        .await
        .with_context(|| format!("failed to open {}", file_path.display()))?;

    let reader = tokio::io::BufReader::new(file);
    let progress_tx = tx.clone();

    let stream = futures::stream::unfold(
        (reader, 0u64, file_size, progress_tx),
        |(mut reader, mut sent, total, progress)| async move {
            use tokio::io::AsyncReadExt;
            let mut buf = vec![0u8; CHUNK_SIZE];
            match reader.read(&mut buf).await {
                Ok(0) => None,
                Ok(n) => {
                    sent += n as u64;
                    let _ = progress.send(UploadProgress::Uploading {
                        bytes_sent: sent,
                        bytes_total: total,
                    });
                    buf.truncate(n);
                    Some((
                        Ok::<_, std::io::Error>(buf),
                        (reader, sent, total, progress),
                    ))
                }
                Err(error) => Some((Err(error), (reader, sent, total, progress))),
            }
        },
    );

    let body = reqwest::Body::wrap_stream(stream);

    let response = client
        .put(upload_url)
        .header("Content-Length", file_size)
        .header("Content-Type", "application/octet-stream")
        .body(body)
        .send()
        .await
        .context("S3 upload request failed")?;

    let status = response.status();
    if !status.is_success() {
        let resp_body = response.text().await.unwrap_or_default();
        anyhow::bail!("S3 upload failed: {status} {resp_body}");
    }

    eprintln!("[upload] S3 upload complete: {status}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Step 6: LFS verify
// ---------------------------------------------------------------------------

async fn lfs_verify(
    client: &reqwest::Client,
    verify_url: &str,
    verify_token: &str,
    sha256: &str,
    file_size: u64,
) -> Result<()> {
    if verify_url.is_empty() {
        eprintln!("[upload] no verify URL, skipping");
        return Ok(());
    }

    let body = serde_json::json!({
        "oid": sha256,
        "size": file_size
    });

    let mut request = client
        .post(verify_url)
        .header("Accept", "application/vnd.git-lfs+json")
        .header("Content-Type", "application/vnd.git-lfs+json")
        .json(&body);

    if !verify_token.is_empty() {
        request = request.header("Authorization", verify_token);
    }

    let response = request.send().await.context("LFS verify request failed")?;

    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    eprintln!("[upload] lfs verify: {status} {text}");

    if !status.is_success() {
        anyhow::bail!("LFS verify failed: {status} {text}");
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Step 7: Commit
// ---------------------------------------------------------------------------

/// How the main upload file enters the commit.
enum CommitMainFile<'a> {
    /// Already uploaded to LFS storage; the commit carries a pointer.
    Lfs { sha256: &'a str, file_size: u64 },
    /// Small file sent inline.
    Inline { content: Vec<u8> },
}

/// Build the newline-delimited JSON body of `POST /api/models/{repo}/commit/main`.
fn build_commit_payload(
    commit_message: &str,
    path_in_repo: &str,
    main_file: &CommitMainFile<'_>,
    extra_files: &[(String, Vec<u8>)],
) -> Result<String> {
    use base64::Engine;
    let encode = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);

    let mut lines = vec![serde_json::json!({
        "key": "header",
        "value": { "summary": commit_message, "description": "" }
    })];
    lines.push(match main_file {
        CommitMainFile::Lfs { sha256, file_size } => serde_json::json!({
            "key": "lfsFile",
            "value": {
                "path": path_in_repo,
                "algo": "sha256",
                "oid": sha256,
                "size": file_size
            }
        }),
        CommitMainFile::Inline { content } => serde_json::json!({
            "key": "file",
            "value": {
                "path": path_in_repo,
                "content": encode(content),
                "encoding": "base64"
            }
        }),
    });
    for (path, content) in extra_files {
        lines.push(serde_json::json!({
            "key": "file",
            "value": { "path": path, "content": encode(content), "encoding": "base64" }
        }));
    }

    let mut payload = String::new();
    for line in lines {
        payload.push_str(&serde_json::to_string(&line).context("failed to encode commit line")?);
        payload.push('\n');
    }
    Ok(payload)
}

async fn commit(
    client: &reqwest::Client,
    config: &UploadConfig,
    main_file: CommitMainFile<'_>,
) -> Result<Option<String>> {
    let mut extra_files = Vec::new();
    for (path_in_repo, local_path) in &config.extra_files {
        let content = tokio::fs::read(local_path)
            .await
            .with_context(|| format!("failed to read {}", local_path.display()))?;
        extra_files.push((path_in_repo.clone(), content));
    }
    let payload = build_commit_payload(
        &config.commit_message,
        &config.path_in_repo,
        &main_file,
        &extra_files,
    )?;

    let url = crate::hub::url(&format!("/api/models/{}/commit/main", config.repo_id))?;
    let response = client
        .post(&url)
        .bearer_auth(&config.hf_token)
        .header("Content-Type", "application/x-ndjson")
        .body(payload)
        .send()
        .await
        .context("commit request failed")?;

    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    eprintln!("[upload] commit: {status} {text}");

    if !status.is_success() {
        anyhow::bail!("commit failed: {status} {text}");
    }

    Ok(serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|body| body["commitOid"].as_str().map(str::to_string)))
}

// ---------------------------------------------------------------------------
// Step 8: Tag
// ---------------------------------------------------------------------------

/// Checks a tag name against git's ref-name rules, so a bad one is rejected
/// before the upload starts instead of after the whole GGUF has gone up.
pub fn validate_tag(tag: &str) -> std::result::Result<(), String> {
    if let Some(c) = tag
        .chars()
        .find(|c| c.is_whitespace() || c.is_control() || " ~^:?*[\\".contains(*c))
    {
        return Err(format!("Tag cannot contain {c:?}."));
    }
    if tag.starts_with(['-', '/']) || tag.ends_with(['.', '/']) {
        return Err("Tag cannot start with '-' or '/', or end with '.' or '/'.".to_string());
    }
    if tag.contains("..") || tag.contains("//") || tag.contains("@{") {
        return Err("Tag cannot contain '..', '//' or '@{'.".to_string());
    }
    if tag
        .split('/')
        .any(|part| part.starts_with('.') || part.ends_with(".lock"))
    {
        return Err("No part of the tag can start with '.' or end with '.lock'.".to_string());
    }
    if tag == "@" {
        return Err("Tag cannot be '@'.".to_string());
    }
    Ok(())
}

async fn create_tag(client: &reqwest::Client, token: &str, repo_id: &str, tag: &str) -> Result<()> {
    let url = crate::hub::url(&format!("/api/models/{repo_id}/tag/main"))?;
    let response = client
        .post(&url)
        .bearer_auth(token)
        .json(&serde_json::json!({ "tag": tag, "message": format!("Release {tag}") }))
        .send()
        .await
        .context("tag request failed")?;

    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    eprintln!("[upload] tag: {status} {text}");

    if !status.is_success() {
        anyhow::bail!("tagging {tag} failed: {status} {text}");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_lines(payload: &str) -> Vec<serde_json::Value> {
        payload
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn commit_payload_puts_lfs_pointer_and_extras_in_one_commit() {
        let payload = build_commit_payload(
            "Add model",
            "model.gguf",
            &CommitMainFile::Lfs {
                sha256: "abc123",
                file_size: 42,
            },
            &[("README.md".to_string(), b"# Hi\n".to_vec())],
        )
        .unwrap();
        assert!(payload.ends_with('\n'));

        let lines = parse_lines(&payload);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["key"], "header");
        assert_eq!(lines[0]["value"]["summary"], "Add model");
        assert_eq!(lines[1]["key"], "lfsFile");
        assert_eq!(lines[1]["value"]["path"], "model.gguf");
        assert_eq!(lines[1]["value"]["oid"], "abc123");
        assert_eq!(lines[1]["value"]["size"], 42);
        assert_eq!(lines[2]["key"], "file");
        assert_eq!(lines[2]["value"]["path"], "README.md");
        assert_eq!(lines[2]["value"]["encoding"], "base64");
        assert_eq!(lines[2]["value"]["content"], "IyBIaQo=");
    }

    #[test]
    fn tag_validation_follows_git_ref_rules() {
        for ok in ["v1", "v1.0.0", "release/2", "ondeonde-v1", "a.b"] {
            assert!(validate_tag(ok).is_ok(), "{ok} should pass");
        }
        for bad in [
            "v 1",
            "v~1",
            "v^",
            "a:b",
            "a?b",
            "a*b",
            "a[b",
            "a\\b",
            ".hidden",
            "-x",
            "/x",
            "x/",
            "x.",
            "x.lock",
            "a.lock/b",
            "a/.hidden",
            "a..b",
            "a//b",
            "a@{b",
            "@",
            "tab\tx",
        ] {
            assert!(validate_tag(bad).is_err(), "{bad:?} should fail");
        }
    }

    #[test]
    fn commit_payload_inline_main_file() {
        let payload = build_commit_payload(
            "Add",
            "small.txt",
            &CommitMainFile::Inline {
                content: b"x".to_vec(),
            },
            &[],
        )
        .unwrap();
        let lines = parse_lines(&payload);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1]["key"], "file");
        assert_eq!(lines[1]["value"]["content"], "eA==");
    }
}
