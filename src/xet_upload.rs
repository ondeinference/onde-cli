//! Upload to a Hub's Xet storage, as the LFS batch answer describes it.

use std::{path::Path, time::Duration};

use anyhow::{Context, Result};
use xet::xet_session::{HeaderMap, HeaderValue, Sha256Policy, XetSessionBuilder, header};

/// Where the file goes, from the `xet` transfer of an LFS batch answer.
#[derive(Debug)]
pub struct XetTarget {
    cas_url: String,
    token: String,
    expires: u64,
    /// Where a new token comes from, with the headers to ask with.
    refresh: Option<(String, HeaderMap)>,
    pub verify_url: String,
}

impl XetTarget {
    pub fn from_actions(actions: &serde_json::Value, hub_token: &str) -> Result<Self> {
        let upload = &actions["upload"];
        let field = |name: &str| {
            upload["header"][name]
                .as_str()
                .map(str::to_string)
                .with_context(|| format!("the Hub did not send {name}"))
        };
        let refresh = match upload["href"].as_str() {
            // The Hub token goes with the refresh only if the Hub is asked.
            Some(href) if crate::hub::owns(href)? => {
                let mut value = HeaderValue::from_str(&format!("Bearer {hub_token}"))
                    .context("HF_TOKEN is not a header value")?;
                value.set_sensitive(true);
                let mut headers = HeaderMap::new();
                headers.insert(header::AUTHORIZATION, value);
                Some((href.to_string(), headers))
            }
            _ => None,
        };

        Ok(Self {
            cas_url: field("X-Xet-Cas-Url")?,
            token: field("X-Xet-Access-Token")?,
            expires: field("X-Xet-Token-Expiration")?
                .parse()
                .context("the Xet token expiry is not a number")?,
            refresh,
            verify_url: actions["verify"]["href"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
        })
    }
}

/// Sends the file at `path`, whose SHA-256 is `sha256`, reporting the bytes done.
pub async fn upload(
    target: &XetTarget,
    path: &Path,
    sha256: &str,
    progress: impl Fn(u64),
) -> Result<()> {
    let session = XetSessionBuilder::new()
        .build()
        .context("failed to start the Xet client")?;
    let mut builder = session
        .new_upload_commit()
        .context("failed to start the upload")?
        .with_endpoint(&target.cas_url)
        .with_token_info(&target.token, target.expires);
    if let Some((url, headers)) = &target.refresh {
        builder = builder.with_token_refresh_url(url, headers.clone());
    }
    let commit = builder
        .build()
        .await
        .context("failed to start the upload")?;

    progress(0);
    let send = async {
        commit
            .upload_from_path(path.to_path_buf(), Sha256Policy::from_hex(sha256))
            .await?;
        commit.commit().await
    };
    tokio::pin!(send);
    let mut every = tokio::time::interval(Duration::from_millis(500));
    let report = loop {
        tokio::select! {
            report = &mut send => break report.context("the Xet upload failed")?,
            _ = every.tick() => progress(commit.progress().total_bytes_completed),
        }
    };
    progress(report.progress.total_bytes_completed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::XetTarget;

    fn actions(href: &str) -> serde_json::Value {
        serde_json::json!({
            "upload": { "href": href, "header": {
                "X-Xet-Cas-Url": "https://cas.example.com",
                "X-Xet-Access-Token": "cas-token",
                "X-Xet-Token-Expiration": "2000000000"
            } },
            "verify": { "href": "https://huggingface.co/a/b.git/info/lfs/objects/verify" }
        })
    }

    #[test]
    fn the_target_is_read_from_the_upload_action() {
        let target =
            XetTarget::from_actions(&actions("https://huggingface.co/refresh"), "hf").unwrap();
        assert_eq!(target.cas_url, "https://cas.example.com");
        assert_eq!(target.expires, 2_000_000_000);
        assert!(target.refresh.is_some());
    }

    #[test]
    fn the_hub_token_is_not_sent_to_another_host() {
        let target =
            XetTarget::from_actions(&actions("https://huggingface.co.example.com/refresh"), "hf")
                .unwrap();
        assert!(target.refresh.is_none());
    }

    #[test]
    fn a_missing_token_is_an_error() {
        let actions = serde_json::json!({ "upload": { "href": "", "header": {} } });
        assert!(XetTarget::from_actions(&actions, "hf").is_err());
    }
}
