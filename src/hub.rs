//! Which Hub holds the huge files (the `HF_` prefix): `HF_ENDPOINT`, or
//! huggingface.co.
//!
//! `HF_TOKEN` is sent to whatever this names, so it must be https (http only on
//! this machine). A value that doesn't qualify is an error, never a fallback:
//! falling back would publish to Hugging Face a model meant for somewhere else.

use anyhow::{Result, bail};

const DEFAULT: &str = "https://huggingface.co";
const URL_VAR: &str = "HF_ENDPOINT";

/// The full URL of `path` (starting with `/`) on the configured Hub.
pub fn url(path: &str) -> Result<String> {
    let value = std::env::var(URL_VAR).unwrap_or_default();
    Ok(format!("{}{path}", base(&value)?))
}

/// Whether `HF_ENDPOINT` names a Hub other than huggingface.co.
pub fn is_custom() -> Result<bool> {
    Ok(url("")? != DEFAULT)
}

/// Whether `href` is on the configured Hub, so `HF_TOKEN` may go to it.
pub fn owns(href: &str) -> Result<bool> {
    Ok(href.starts_with(&url("/")?))
}

fn base(value: &str) -> Result<String> {
    let value = value.trim().trim_end_matches('/');
    if value.is_empty() {
        return Ok(DEFAULT.to_string());
    }
    let usable = reqwest::Url::parse(value).is_ok_and(|url| {
        let loopback = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
        (url.scheme() == "https" || (url.scheme() == "http" && loopback))
            && url.query().is_none()
            && url.fragment().is_none()
    });
    if !usable {
        bail!("{URL_VAR} must be an https URL with no query or fragment.");
    }
    Ok(value.to_string())
}

#[cfg(test)]
mod tests {
    use super::base;

    #[test]
    fn unset_is_hugging_face() {
        assert_eq!(base("").unwrap(), "https://huggingface.co");
        assert_eq!(base("  ").unwrap(), "https://huggingface.co");
    }

    #[test]
    fn another_hub_is_used_without_its_trailing_slash() {
        assert_eq!(
            base("https://hub.example.com/").unwrap(),
            "https://hub.example.com"
        );
        assert_eq!(
            base("http://127.0.0.1:3000").unwrap(),
            "http://127.0.0.1:3000"
        );
    }

    #[test]
    fn a_hub_that_would_expose_the_token_is_refused() {
        for value in [
            "http://hub.example.com",
            "http://localhost.example.com",
            "hub.example.com",
            "https://hub.example.com/?a=1",
        ] {
            assert!(base(value).is_err(), "{value}");
        }
    }
}
