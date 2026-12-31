//! MCP (Model Context Protocol) server interface.
//!
//! When `onde` is started with `--mcp`, it runs as an MCP server over stdio
//! (see <https://modelcontextprotocol.io/specification/draft/basic/transports/stdio>)
//! instead of launching the TUI. The server exposes the same Onde account and
//! model-catalog operations the TUI drives — listing/creating apps, browsing the
//! model catalog, registering a fine-tuned model, and assigning a model to an
//! app — as MCP tools built on the official `rmcp` SDK.
//!
//! Tools call the same library functions the TUI uses (`crate::gresiq`,
//! `crate::account`) but return structured JSON rather than rendering the
//! ratatui screens. stdout is the JSON-RPC channel and must stay free of console
//! output, so — unlike the TUI path — `main` deliberately does **not** redirect
//! the process's stdout/stderr when `--mcp` is active.
//!
//! No tool result carries a secret: an agent's transcript is stored and sent to
//! a model provider. [`json_result`] is the only way a value leaves, and it
//! drops every field with `secret` in its name. Secrets are read in the TUI or
//! on ondeinference.com.
//!
//! Authentication reuses the token persisted by a TUI sign-in (or the `login`
//! tool below), stored at the same path `crate::token` reads, so an MCP session
//! and a terminal session share credentials.

use {
    crate::{account, console, gresiq, token},
    anyhow::{Result, anyhow},
    rmcp::{
        ErrorData, ServiceExt,
        handler::server::{ServerHandler, wrapper::Parameters},
        model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerInfo},
        tool, tool_handler, tool_router,
        transport::stdio,
    },
    schemars::JsonSchema,
    serde::Deserialize,
    serde_json::{Value, json},
};

/// How many apps `apps_list` returns when the caller doesn't say.
const APPS_PAGE: usize = 50;
/// The most apps `apps_list` returns at once.
const APPS_PAGE_MAX: usize = 200;

/// The Onde MCP server. Onde only talks to the Production API, so there is no
/// per-session state to hold; the `rmcp` `#[tool_router]`/`#[tool_handler]`
/// macros carry the tool routing.
pub struct OndeMcpServer;

impl OndeMcpServer {
    pub fn new() -> Self {
        Self
    }

    /// Resolve the stored auth token, mapping "not logged in" to an MCP error.
    /// Every tool that hits the account API goes through this.
    fn access_token(&self) -> Result<String, ErrorData> {
        token::load().ok_or_else(|| {
            ErrorData::invalid_request(
                "Not logged in. Sign in with the `login` tool or run `onde` and sign in.",
                None,
            )
        })
    }
}

impl Default for OndeMcpServer {
    fn default() -> Self {
        Self::new()
    }
}

/// Serialize any JSON-able value into a single-content successful tool result,
/// without its secrets.
fn json_result<T: serde::Serialize>(value: &T) -> Result<CallToolResult, ErrorData> {
    let mut value = serde_json::to_value(value).map_err(to_error_data)?;
    drop_secrets(&mut value);
    Ok(CallToolResult::success(vec![ContentBlock::json(value)?]))
}

/// Remove every object field with `secret` in its name, at any depth.
fn drop_secrets(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            fields.retain(|name, _| !name.to_ascii_lowercase().contains("secret"));
            fields.values_mut().for_each(drop_secrets);
        }
        Value::Array(items) => items.iter_mut().for_each(drop_secrets),
        _ => {}
    }
}

/// One page of the apps whose name contains `query`, ignoring case. `total`
/// counts every match, so the caller knows whether to ask for more.
fn apps_page(apps: Vec<smbcloud_gresiq_sdk::OndeApp>, args: &AppsListArgs) -> Value {
    let query = args.query.as_deref().unwrap_or_default().to_lowercase();
    let matches: Vec<_> = apps
        .into_iter()
        .filter(|app| app.name.to_lowercase().contains(&query))
        .collect();
    let total = matches.len();
    let offset = args.offset.unwrap_or(0);
    let limit = args.limit.unwrap_or(APPS_PAGE).clamp(1, APPS_PAGE_MAX);
    let page: Vec<_> = matches.into_iter().skip(offset).take(limit).collect();
    json!({ "total": total, "offset": offset, "apps": page })
}

fn text_result(message: impl Into<String>) -> Result<CallToolResult, ErrorData> {
    Ok(CallToolResult::success(vec![ContentBlock::text(
        message.into(),
    )]))
}

fn to_error_data(error: impl std::fmt::Display) -> ErrorData {
    ErrorData::internal_error(error.to_string(), None)
}

// ── Tool argument schemas ────────────────────────────────────────────────────

#[derive(Debug, Deserialize, JsonSchema)]
struct LoginArgs {
    /// Account email address.
    email: String,
    /// Account password.
    password: String,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
struct AppsListArgs {
    /// Only apps whose name contains this, ignoring case.
    #[serde(default)]
    query: Option<String>,
    /// How many matches to skip.
    #[serde(default)]
    offset: Option<usize>,
    /// How many apps to return: 50 by default, 200 at most.
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct AppCreateArgs {
    /// Name for the new Onde app.
    name: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct AppRenameArgs {
    /// The Onde app ID to rename.
    app_id: String,
    /// The new name for the app.
    name: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct OrgAppsArgs {
    /// The organization ID, from `orgs_list`.
    org_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct AppMoveArgs {
    /// The Onde app ID to move.
    app_id: String,
    /// The organization the app is in now.
    from_org_id: String,
    /// The organization to move it to.
    to_org_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ModelRegisterArgs {
    /// Hugging Face repo ID the GGUF was uploaded to (e.g. `user/model-gguf`).
    hf_repo_id: String,
    /// Display name for the catalog entry.
    name: String,
    /// Model family (e.g. `qwen3`, `qwen2.5`).
    family: String,
    /// Parameter class label (e.g. `0.6B`, `3B`).
    parameter_class: String,
    /// Specific GGUF filename within the repo, if the repo has several.
    #[serde(default)]
    gguf_file: Option<String>,
    /// Approximate on-disk size of the GGUF in bytes, if known.
    #[serde(default)]
    approx_size_bytes: Option<i64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ModelAssignArgs {
    /// The Onde app ID to assign the model to.
    app_id: String,
    /// The catalog model ID to assign.
    model_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct HfSearchArgs {
    /// Search query for the Hugging Face Hub (up to 20 results).
    query: String,
}

// ── Tools ────────────────────────────────────────────────────────────────────

#[tool_router]
impl OndeMcpServer {
    #[tool(
        description = "Sign in to Onde with email and password and persist the access token \
                       to the same location the TUI uses. Returns the signed-in user as JSON."
    )]
    async fn login(
        &self,
        Parameters(args): Parameters<LoginArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let status = account::sign_in(&args.email, &args.password)
            .await
            .map_err(|e| ErrorData::invalid_request(e.to_string(), None))?;

        match status {
            account::SignIn::Ready { access_token } => {
                token::save(&access_token).map_err(to_error_data)?;
                let user = account::me(&access_token).await.map_err(to_error_data)?;
                json_result(&user)
            }
            account::SignIn::Unconfirmed => Err(ErrorData::invalid_request(
                "Check your email first — confirm your account before signing in.",
                None,
            )),
            account::SignIn::NotFound => Err(ErrorData::invalid_request(
                "That email isn't in our system.",
                None,
            )),
        }
    }

    #[tool(description = "Sign out: revoke and clear the stored Onde access token.")]
    async fn logout(&self) -> Result<CallToolResult, ErrorData> {
        if let Some(t) = token::load() {
            let _ = account::sign_out(&t).await;
        }
        token::clear();
        text_result("Signed out.")
    }

    #[tool(
        description = "Get the authenticated Onde user's account info. Requires a prior \
                       `login`; returns the user as JSON."
    )]
    async fn me(&self) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let user = account::me(&token).await.map_err(to_error_data)?;
        json_result(&user)
    }

    #[tool(
        description = "List the authenticated user's Onde apps, a page at a time, as \
                       `{total, offset, apps}`. Filter by name with `query`. App secrets are \
                       never returned."
    )]
    async fn apps_list(
        &self,
        Parameters(args): Parameters<AppsListArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let apps = gresiq::load_apps(&token).await.map_err(to_error_data)?;
        json_result(&apps_page(apps, &args))
    }

    #[tool(
        description = "Create a new Onde app with the given name. Returns the created app as \
                       JSON, without its secret: copy that from ondeinference.com or \
                       `onde --tui`."
    )]
    async fn app_create(
        &self,
        Parameters(args): Parameters<AppCreateArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let app = gresiq::create_app(&token, &args.name)
            .await
            .map_err(to_error_data)?;
        json_result(&app)
    }

    #[tool(description = "Rename an Onde app by ID. Returns the updated app as JSON.")]
    async fn app_rename(
        &self,
        Parameters(args): Parameters<AppRenameArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let app = gresiq::rename_app(&token, &args.app_id, &args.name)
            .await
            .map_err(to_error_data)?;
        json_result(&app)
    }

    #[tool(
        description = "List the organizations this account belongs to, with its role in each, \
                       as a JSON array."
    )]
    async fn orgs_list(&self) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let orgs = console::list_orgs(&token).await.map_err(to_error_data)?;
        json_result(&orgs)
    }

    #[tool(description = "List the apps in one organization as a JSON array. No app secrets.")]
    async fn org_apps_list(
        &self,
        Parameters(args): Parameters<OrgAppsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let apps = console::list_org_apps(&token, &args.org_id)
            .await
            .map_err(to_error_data)?;
        json_result(&apps)
    }

    #[tool(
        description = "Move an app from one organization to another. You must be an owner or \
                       admin of both. The app keeps its ID, secret and limits; new usage is \
                       billed to the destination."
    )]
    async fn app_move(
        &self,
        Parameters(args): Parameters<AppMoveArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        console::move_app(&token, &args.app_id, &args.from_org_id, &args.to_org_id)
            .await
            .map_err(to_error_data)?;
        text_result("App moved.")
    }

    #[tool(
        description = "List the Onde model catalog (including this user's custom models) as a JSON array."
    )]
    async fn models_list(&self) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let models = gresiq::load_models(&token).await.map_err(to_error_data)?;
        json_result(&models)
    }

    #[tool(
        description = "Register a fine-tuned GGUF model (already uploaded to Hugging Face) into \
                       the catalog, private to this account, so it can be assigned to an app. \
                       Returns the created catalog model as JSON."
    )]
    async fn model_register(
        &self,
        Parameters(args): Parameters<ModelRegisterArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let model = gresiq::create_model(
            &token,
            &args.hf_repo_id,
            &args.name,
            &args.family,
            &args.parameter_class,
            args.gguf_file.as_deref(),
            args.approx_size_bytes,
        )
        .await
        .map_err(to_error_data)?;
        json_result(&model)
    }

    #[tool(
        description = "Assign a catalog model to an Onde app by their IDs. The end app then \
                       loads this model through the Onde SDK."
    )]
    async fn model_assign(
        &self,
        Parameters(args): Parameters<ModelAssignArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        gresiq::assign_model(&token, &args.app_id, &args.model_id)
            .await
            .map_err(to_error_data)?;
        text_result("Model assigned.")
    }

    #[tool(
        description = "Search the public Hugging Face Hub for models matching a query \
                       (up to 20 results). Returns compact model info as a JSON array. \
                       No Onde login required."
    )]
    async fn hf_search(
        &self,
        Parameters(args): Parameters<HfSearchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let results = crate::hf_search::search_hf(&args.query)
            .await
            .map_err(to_error_data)?;
        json_result(&results)
    }
}

#[tool_handler]
impl ServerHandler for OndeMcpServer {
    fn get_info(&self) -> ServerInfo {
        // `Implementation` is `#[non_exhaustive]`, so start from the build-env
        // default and override the identity fields to report `onde`, not `rmcp`.
        let mut server_info = Implementation::from_build_env();
        server_info.name = "onde".to_string();
        server_info.version = env!("CARGO_PKG_VERSION").to_string();

        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(server_info)
            .with_instructions(
                "Onde CLI exposed as MCP tools. Authentication uses the token stored by the TUI \
                 sign-in or the `login` tool; tools run non-interactively and return JSON. Typical \
                 flow: `login` → `apps_list` / `models_list` → `model_register` (after uploading a \
                 GGUF to Hugging Face) → `model_assign`.",
            )
    }
}

/// Run the MCP server over stdio until the client disconnects.
pub async fn serve() -> Result<()> {
    let running = OndeMcpServer::new()
        .serve(stdio())
        .await
        .map_err(|e| anyhow!("Failed to start MCP server: {e}"))?;
    running
        .waiting()
        .await
        .map_err(|e| anyhow!("MCP server stopped unexpectedly: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app(name: &str) -> smbcloud_gresiq_sdk::OndeApp {
        serde_json::from_value(json!({
            "id": name, "name": name, "status": "active", "app_secret": "s3cr3t",
            "current_model_id": null, "active_model": null,
            "created_at": null, "updated_at": null
        }))
        .unwrap()
    }

    fn sent<T: serde::Serialize>(value: &T) -> String {
        serde_json::to_string(&json_result(value).unwrap()).unwrap()
    }

    #[test]
    fn a_tool_result_never_carries_a_secret() {
        for result in [
            sent(&app("Demo")),
            sent(&apps_page(vec![app("Demo")], &AppsListArgs::default())),
            sent(&json!({"a": [{"clientSecret": "s3cr3t"}], "SECRET": "s3cr3t"})),
        ] {
            assert!(!result.contains("s3cr3t"), "{result}");
            assert!(!result.to_lowercase().contains("secret"), "{result}");
        }
        assert!(sent(&app("Demo")).contains("Demo"));
    }

    #[test]
    fn apps_come_a_page_at_a_time() {
        let apps: Vec<_> = (0..60).map(|i| app(&format!("App {i}"))).collect();
        let page = apps_page(apps.clone(), &AppsListArgs::default());
        assert_eq!(page["total"], 60);
        assert_eq!(page["apps"].as_array().unwrap().len(), APPS_PAGE);

        let args = AppsListArgs {
            query: Some("app 5".into()),
            offset: Some(10),
            limit: Some(5),
        };
        // "App 5" and "App 50" to "App 59".
        let page = apps_page(apps, &args);
        assert_eq!(page["total"], 11);
        assert_eq!(page["offset"], 10);
        assert_eq!(page["apps"][0]["name"], "App 59");
    }
}
