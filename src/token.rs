use std::{fs, path::PathBuf};

fn path() -> Option<PathBuf> {
    match crate::paths::root_override() {
        Some(root) => Some(root.join("token")),
        None => dirs::config_dir().map(|p| p.join("onde").join("token")),
    }
}

/// The token without any `Bearer ` prefix. Older versions saved the whole
/// header value, and every client here adds its own prefix.
pub fn bare(token: &str) -> &str {
    let mut token = token.trim();
    while token
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("bearer "))
    {
        token = token[7..].trim_start();
    }
    token
}

pub fn load() -> Option<String> {
    let content = fs::read_to_string(path()?).ok()?;
    let token = bare(&content);
    (!token.is_empty()).then(|| token.to_string())
}

pub fn save(token: &str) -> std::io::Result<()> {
    let path = path()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "no config directory"))?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bare(token))
}

pub fn clear() {
    if let Some(path) = path() {
        let _ = fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::bare;

    #[test]
    fn strips_every_bearer_prefix() {
        assert_eq!(bare("abc"), "abc");
        assert_eq!(bare(" Bearer abc\n"), "abc");
        assert_eq!(bare("bearer Bearer abc"), "abc");
        assert_eq!(bare("åäöåäöåäö"), "åäöåäöåäö");
    }
}
