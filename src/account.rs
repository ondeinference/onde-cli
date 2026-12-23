//! The Onde account, through the Onde console.
//!
//! The console adds Onde's own credentials on its side, so none are built into
//! this program. All it sends is the email and password at sign-in, and the
//! user's session token afterwards.

use {
    crate::token,
    reqwest::{Method, RequestBuilder, StatusCode, Url, redirect::Policy},
    serde_json::{Value, json},
    std::{fmt, time::Duration},
};

pub use smbcloud_model::account::User;

const ACCOUNT_URL: &str = "https://console.ondeinference.com";
/// Points tests and local development at another console.
const URL_VAR: &str = "ONDE_ACCOUNT_URL";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The console refused the session token.
    Unauthorized,
    /// No answer: offline, timed out, or the connection failed.
    Unreachable,
    /// The console answered and said no.
    Refused { status: u16, message: String },
    /// `ONDE_ACCOUNT_URL` is not usable.
    BadUrl,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unauthorized => f.write_str("Your session has expired. Sign in again."),
            Self::Unreachable => {
                f.write_str("Couldn't reach Onde. Check your connection and try again.")
            }
            Self::Refused { message, .. } => f.write_str(message),
            Self::BadUrl => write!(f, "{URL_VAR} must be an https URL."),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignIn {
    Ready { access_token: String },
    Unconfirmed,
    NotFound,
}

/// What a saved session token turned out to be.
#[derive(Debug)]
pub enum Session {
    Valid(User),
    /// The token no longer works, so it should be forgotten.
    Rejected,
    /// Nothing was learned about the token, so it should be kept.
    Unknown(Error),
}

/// A connection to the console.
pub struct Api {
    base: Url,
    http: reqwest::Client,
}

impl Api {
    pub fn from_env() -> Result<Self, Error> {
        match std::env::var(URL_VAR) {
            Ok(url) if !url.is_empty() => Self::new(&url),
            _ => Self::new(ACCOUNT_URL),
        }
    }

    /// `base` has to be https, except on this machine.
    pub fn new(base: &str) -> Result<Self, Error> {
        let base = Url::parse(base).map_err(|_| Error::BadUrl)?;
        let loopback = matches!(base.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
        if !(base.scheme() == "https" || (base.scheme() == "http" && loopback)) {
            return Err(Error::BadUrl);
        }
        // No redirects: one would send the password or token somewhere else.
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .redirect(Policy::none())
            .build()
            .map_err(|_| Error::Unreachable)?;
        Ok(Self { base, http })
    }

    /// A request for `/api/<segments>`. Each segment is escaped, so an id
    /// cannot change the path.
    pub(crate) fn request(&self, method: Method, segments: &[&str]) -> RequestBuilder {
        let mut url = self.base.clone();
        if let Ok(mut path) = url.path_segments_mut() {
            path.pop_if_empty().push("api").extend(segments);
        }
        self.http.request(method, url)
    }

    /// Like [`Api::request`], signed with the user's session.
    pub(crate) fn authed(
        &self,
        method: Method,
        segments: &[&str],
        session: &str,
    ) -> RequestBuilder {
        self.request(method, segments)
            .bearer_auth(token::bare(session))
    }

    pub async fn sign_in(&self, email: &str, password: &str) -> Result<SignIn, Error> {
        let request = self
            .request(Method::POST, &["auth", "sign-in"])
            .json(&json!({ "email": email, "password": password }));
        // A 401 here is a wrong password, not an expired session, so the
        // console's own message is shown.
        let (status, body) = send(request).await?;
        let body = accept(status, body)?;
        match body["status"].as_str() {
            Some("ready") => match body["accessToken"].as_str() {
                Some(access) if !access.is_empty() => Ok(SignIn::Ready {
                    access_token: token::bare(access).to_string(),
                }),
                _ => Err(unexpected(status)),
            },
            Some("incomplete") => Ok(SignIn::Unconfirmed),
            Some("notFound") => Ok(SignIn::NotFound),
            _ => Err(unexpected(status)),
        }
    }

    /// Returns the message to show the new user.
    pub async fn sign_up(&self, email: &str, password: &str) -> Result<String, Error> {
        let request = self
            .request(Method::POST, &["auth", "sign-up"])
            .json(&json!({ "email": email, "password": password }));
        let (status, body) = send(request).await?;
        let body = accept(status, body)?;
        match body["message"].as_str() {
            Some(message) => Ok(message.to_string()),
            None => Err(unexpected(status)),
        }
    }

    pub async fn sign_out(&self, session: &str) -> Result<(), Error> {
        let request = self.authed(Method::POST, &["auth", "sign-out"], session);
        accept_session(send(request).await?).map(|_| ())
    }

    pub async fn me(&self, session: &str) -> Result<User, Error> {
        let request = self.authed(Method::GET, &["auth", "me"], session);
        let (status, body) = send(request).await?;
        let body = accept_session((status, body))?;
        serde_json::from_value(body).map_err(|_| unexpected(status))
    }

    pub async fn check(&self, session: &str) -> Session {
        match self.me(session).await {
            Ok(user) => Session::Valid(user),
            Err(Error::Unauthorized) => Session::Rejected,
            Err(error) => Session::Unknown(error),
        }
    }
}

/// Sends a request. A body that isn't JSON comes back as a string.
pub(crate) async fn send(request: RequestBuilder) -> Result<(StatusCode, Value), Error> {
    let response = request.send().await.map_err(|_| Error::Unreachable)?;
    let status = response.status();
    let text = response.text().await.map_err(|_| Error::Unreachable)?;
    let body = serde_json::from_str(&text).unwrap_or(Value::String(text));
    Ok((status, body))
}

/// The body of a successful answer, or the console's reason for refusing.
fn accept(status: StatusCode, body: Value) -> Result<Value, Error> {
    if status.is_success() {
        return Ok(body);
    }
    let message = ["message", "error"]
        .iter()
        .find_map(|key| body[key].as_str())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Onde answered with status {}.", status.as_u16()));
    Err(Error::Refused {
        status: status.as_u16(),
        message,
    })
}

/// [`accept`] for calls made with a session, where 401 means it has ended.
pub(crate) fn accept_session((status, body): (StatusCode, Value)) -> Result<Value, Error> {
    if status == StatusCode::UNAUTHORIZED {
        return Err(Error::Unauthorized);
    }
    accept(status, body)
}

pub(crate) fn unexpected(status: StatusCode) -> Error {
    Error::Refused {
        status: status.as_u16(),
        message: "Onde sent an answer this version doesn't understand.".to_string(),
    }
}

pub async fn sign_in(email: &str, password: &str) -> Result<SignIn, Error> {
    Api::from_env()?.sign_in(email, password).await
}

pub async fn sign_up(email: &str, password: &str) -> Result<String, Error> {
    Api::from_env()?.sign_up(email, password).await
}

pub async fn sign_out(session: &str) -> Result<(), Error> {
    Api::from_env()?.sign_out(session).await
}

pub async fn me(session: &str) -> Result<User, Error> {
    Api::from_env()?.me(session).await
}

pub async fn check(session: &str) -> Session {
    match Api::from_env() {
        Ok(api) => api.check(session).await,
        Err(error) => Session::Unknown(error),
    }
}

#[cfg(test)]
pub(crate) mod mock {
    //! A console that answers one request and reports what it was sent.

    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        sync::mpsc,
        thread,
    };

    pub(crate) struct Sent {
        /// `GET /api/auth/me`
        pub line: String,
        /// Lowercased header lines.
        pub headers: Vec<String>,
        pub body: String,
    }

    pub(crate) fn serve(status: u16, reply: &str) -> (super::Api, mpsc::Receiver<Sent>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let reply = reply.to_string();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let line = line.trim_end().trim_end_matches(" HTTP/1.1").to_string();
            let mut headers = Vec::new();
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header.trim().is_empty() {
                    break;
                }
                headers.push(header.trim().to_lowercase());
            }
            let length = headers
                .iter()
                .find_map(|h| h.strip_prefix("content-length:"))
                .map_or(0, |v| v.trim().parse().unwrap());
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            write!(
                stream,
                "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();
            let _ = tx.send(Sent {
                line,
                headers,
                body: String::from_utf8(body).unwrap(),
            });
        });
        (super::Api::new(&base).unwrap(), rx)
    }

    /// An address nothing listens on.
    pub(crate) fn offline() -> super::Api {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        super::Api::new(&base).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::{mock, *};

    const USER: &str = r#"{"id":1,"email":"a@b.se","created_at":"2026-01-01T00:00:00Z","updated_at":"2026-01-01T00:00:00Z","extra":true}"#;

    fn refused(status: u16, message: &str) -> Error {
        Error::Refused {
            status,
            message: message.to_string(),
        }
    }

    #[tokio::test]
    async fn sign_in_posts_the_credentials_and_keeps_a_bare_token() {
        let (api, sent) = mock::serve(200, r#"{"status":"ready","accessToken":"Bearer abc"}"#);
        assert_eq!(
            api.sign_in("a@b.se", "pw").await.unwrap(),
            SignIn::Ready {
                access_token: "abc".into()
            }
        );
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "POST /api/auth/sign-in");
        assert_eq!(
            serde_json::from_str::<Value>(&sent.body).unwrap(),
            json!({"email": "a@b.se", "password": "pw"})
        );
    }

    #[tokio::test]
    async fn sign_in_tells_unconfirmed_from_unknown() {
        let (api, _) = mock::serve(200, r#"{"status":"incomplete","errorCode":1}"#);
        assert_eq!(api.sign_in("a", "b").await.unwrap(), SignIn::Unconfirmed);
        let (api, _) = mock::serve(200, r#"{"status":"notFound"}"#);
        assert_eq!(api.sign_in("a", "b").await.unwrap(), SignIn::NotFound);
    }

    #[tokio::test]
    async fn a_wrong_password_shows_the_console_message() {
        let (api, _) = mock::serve(401, r#"{"message":"Invalid email or password."}"#);
        assert_eq!(
            api.sign_in("a", "b").await.unwrap_err(),
            refused(401, "Invalid email or password.")
        );
    }

    #[tokio::test]
    async fn sign_up_returns_the_message_or_the_reason() {
        let (api, sent) = mock::serve(200, r#"{"message":"Check your email."}"#);
        assert_eq!(api.sign_up("a", "b").await.unwrap(), "Check your email.");
        assert_eq!(sent.recv().unwrap().line, "POST /api/auth/sign-up");
        let (api, _) = mock::serve(422, r#"{"message":"Email has already been taken"}"#);
        assert_eq!(
            api.sign_up("a", "b").await.unwrap_err(),
            refused(422, "Email has already been taken")
        );
    }

    #[tokio::test]
    async fn me_sends_one_bearer_prefix() {
        let (api, sent) = mock::serve(200, USER);
        assert_eq!(api.me("Bearer abc").await.unwrap().email, "a@b.se");
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "GET /api/auth/me");
        assert!(
            sent.headers
                .contains(&"authorization: bearer abc".to_string())
        );
    }

    #[tokio::test]
    async fn only_a_401_rejects_a_saved_session() {
        let (api, _) = mock::serve(401, r#"{"error":"Unauthorized"}"#);
        assert!(matches!(api.check("t").await, Session::Rejected));
        for status in [404, 422, 500, 503] {
            let (api, _) = mock::serve(status, "<html>nope</html>");
            assert!(matches!(api.check("t").await, Session::Unknown(_)));
        }
        assert!(matches!(
            mock::offline().check("t").await,
            Session::Unknown(Error::Unreachable)
        ));
    }

    #[tokio::test]
    async fn sign_out_posts_the_session() {
        let (api, sent) = mock::serve(200, "{}");
        api.sign_out("abc").await.unwrap();
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "POST /api/auth/sign-out");
        assert!(
            sent.headers
                .contains(&"authorization: bearer abc".to_string())
        );
    }

    #[test]
    fn plain_http_is_only_allowed_on_this_machine() {
        assert!(Api::new("https://console.example.com").is_ok());
        assert!(Api::new("http://127.0.0.1:3000").is_ok());
        assert!(Api::new("http://localhost:3000").is_ok());
        assert!(Api::new("http://[::1]:3000").is_ok());
        assert!(Api::new("http://console.example.com").is_err());
        assert!(Api::new("http://localhost.example.com").is_err());
        assert!(Api::new("ftp://localhost").is_err());
        assert!(Api::new("not a url").is_err());
    }
}
