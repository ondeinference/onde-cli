use crate::error::CommandError;
use onde_cli::{account, token};
use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Profile {
    pub email: String,
}

/// The signed-in user, if a saved token is still valid. A rejected token is
/// cleared so the next launch starts signed out. An offline launch or a timeout
/// leaves it in place for the next one.
pub async fn restore() -> Option<Profile> {
    let saved = token::load()?;
    match account::check(&saved).await {
        account::Session::Valid(user) => Some(Profile { email: user.email }),
        account::Session::Rejected => {
            token::clear();
            None
        }
        account::Session::Unknown(_) => None,
    }
}

/// Saves a fresh session token and looks up who it belongs to. Shared by the
/// password and browser sign-ins. `fallback_email` covers a failed lookup.
pub async fn finish_sign_in(
    access_token: &str,
    fallback_email: Option<String>,
) -> Result<Profile, CommandError> {
    token::save(access_token)?;
    match account::me(access_token).await {
        Ok(user) => Ok(Profile { email: user.email }),
        Err(e) => match fallback_email {
            Some(email) => Ok(Profile { email }),
            None => {
                token::clear();
                Err(CommandError::Auth(e.to_string()))
            }
        },
    }
}

/// The token from a password sign-in, or why there isn't one.
fn session(status: account::SignIn) -> Result<String, CommandError> {
    match status {
        account::SignIn::Ready { access_token } => Ok(access_token),
        account::SignIn::Unconfirmed => Err(CommandError::EmailNotConfirmed(
            "Check your email first. We sent a confirmation link when you signed up.".into(),
        )),
        account::SignIn::NotFound => Err(CommandError::UnknownEmail(
            "That email isn't in our system.".into(),
        )),
    }
}

pub async fn sign_in(email: String, password: String) -> Result<Profile, CommandError> {
    let status = account::sign_in(&email, &password)
        .await
        .map_err(|e| CommandError::Auth(e.to_string()))?;
    finish_sign_in(&session(status)?, Some(email)).await
}

pub async fn sign_up(email: String, password: String) -> Result<String, CommandError> {
    account::sign_up(&email, &password)
        .await
        .map_err(|e| CommandError::Auth(e.to_string()))
}

pub async fn sign_out() {
    if let Some(t) = token::load() {
        let _ = account::sign_out(&t).await;
    }
    token::clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_sign_in_answer_keeps_its_own_error() {
        let ready = account::SignIn::Ready {
            access_token: "t".into(),
        };
        assert_eq!(session(ready).ok().as_deref(), Some("t"));
        assert!(matches!(
            session(account::SignIn::Unconfirmed),
            Err(CommandError::EmailNotConfirmed(_))
        ));
        assert!(matches!(
            session(account::SignIn::NotFound),
            Err(CommandError::UnknownEmail(_))
        ));
    }
}
