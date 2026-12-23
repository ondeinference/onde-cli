//! Settings read when the program runs. Nothing secret is built into it.

/// The Hugging Face token used to create repos and upload, from `HF_TOKEN`.
/// Empty when it isn't set.
pub fn hf_token() -> String {
    std::env::var("HF_TOKEN")
        .map(|token| token.trim().to_string())
        .unwrap_or_default()
}
