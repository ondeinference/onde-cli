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
    crate::{
        account, console, gresiq,
        jobs::Jobs,
        model_jobs::{self, EvalRequest, TrainRequest},
        publish::{self, PublishRequest},
        token,
    },
    anyhow::{Result, anyhow},
    rmcp::{
        ErrorData, ServiceExt,
        handler::server::{ServerHandler, router::tool::ToolRouter, wrapper::Parameters},
        model::{
            CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerInfo,
            ToolAnnotations,
        },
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

/// The groups `--toolsets` chooses from.
const TOOLSETS: [&str; 4] = ["account", "apps", "models", "training"];

/// What a tool can do to the world.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Read,
    Write,
    /// Hard to take back: it publishes files, or changes what people's apps run.
    Destructive,
}

/// Every tool's toolset and access. A tool missing here is not served.
const TOOLS: &[(&str, &str, Access)] = &[
    ("login", "account", Access::Write),
    ("logout", "account", Access::Write),
    ("me", "account", Access::Read),
    ("orgs_list", "account", Access::Read),
    ("apps_list", "apps", Access::Read),
    ("org_apps_list", "apps", Access::Read),
    ("app_create", "apps", Access::Write),
    ("app_rename", "apps", Access::Write),
    ("app_move", "apps", Access::Destructive),
    ("models_list", "models", Access::Read),
    ("model_versions_list", "models", Access::Read),
    ("hf_search", "models", Access::Read),
    ("model_register", "models", Access::Write),
    ("model_version_add", "models", Access::Write),
    ("model_assign", "models", Access::Destructive),
    ("job_list", "training", Access::Read),
    ("job_status", "training", Access::Read),
    ("job_cancel", "training", Access::Write),
    ("train", "training", Access::Write),
    ("eval", "training", Access::Write),
    ("publish", "training", Access::Destructive),
];

/// What `onde --mcp` was asked to serve.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ServeOptions {
    read_only: bool,
    /// Every toolset when empty.
    toolsets: Vec<String>,
}

impl ServeOptions {
    /// Read what follows `--mcp`. Anything unknown is an error: a misspelt
    /// `--read-only` must not serve the tools that write.
    pub fn parse(words: &[String]) -> Result<Self> {
        let mut options = Self::default();
        let mut words = words.iter().filter(|word| *word != "--mcp");
        while let Some(word) = words.next() {
            let list = match word.split_once('=') {
                Some(("--toolsets", list)) => list,
                None if word == "--toolsets" => words
                    .next()
                    .ok_or_else(|| anyhow!("`--toolsets` needs a value."))?,
                None if word == "--read-only" => {
                    options.read_only = true;
                    continue;
                }
                _ => return Err(anyhow!("Unexpected `{word}` after `--mcp`.")),
            };
            for name in list.split(',') {
                if !TOOLSETS.contains(&name) {
                    return Err(anyhow!(
                        "No toolset `{name}`. There are: {}",
                        TOOLSETS.join(", ")
                    ));
                }
                options.toolsets.push(name.to_string());
            }
        }
        Ok(options)
    }

    fn serves(&self, toolset: &str, access: Access) -> bool {
        (self.toolsets.is_empty() || self.toolsets.iter().any(|t| t == toolset))
            && (!self.read_only || access == Access::Read)
    }
}

/// The Onde MCP server. Onde only talks to the Production API, so there is no
/// per-session state to hold beyond which tools are served.
pub struct OndeMcpServer {
    tools: ToolRouter<Self>,
}

impl OndeMcpServer {
    pub fn new() -> Self {
        Self::with(&ServeOptions::default())
    }

    /// The server with the tools `options` asks for, each marked with what it
    /// can do, so a client can ask before a risky one.
    fn with(options: &ServeOptions) -> Self {
        let all = Self::tool_router();
        let mut tools = all.clone();
        for listed in all.list_all() {
            let known = TOOLS.iter().find(|(name, _, _)| *name == listed.name);
            match known {
                Some((_, toolset, access)) if options.serves(toolset, *access) => {
                    if let Some(route) = tools.map.get_mut(&listed.name) {
                        route.attr.annotations = Some(
                            ToolAnnotations::default()
                                .read_only(*access == Access::Read)
                                .destructive(*access == Access::Destructive),
                        );
                    }
                }
                _ => tools.remove_route(&listed.name),
            }
        }
        Self { tools }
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
    /// Repo ID the GGUF was uploaded to (e.g. `user/model-gguf`).
    hf_repo_id: String,
    /// The Hub that serves the files, as an https URL. Leave out for Hugging Face.
    #[serde(default)]
    hub: Option<String>,
    /// True if anyone can download the files, so an app needs no secret for them.
    #[serde(default)]
    public: Option<bool>,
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
    /// Pin the app to this version of the model, from `model_versions_list`.
    /// Required for a model on a Hub other than Hugging Face.
    #[serde(default)]
    version_id: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ModelVersionsArgs {
    /// The catalog model ID.
    model_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ModelVersionAddArgs {
    /// The catalog model ID, of a model you registered.
    model_id: String,
    /// The 40-character commit that holds the file.
    revision: String,
    /// The GGUF file name in the repo.
    gguf_file: String,
    /// The file's SHA-256, 64 hex characters.
    sha256: String,
    /// The file's size in bytes.
    size_bytes: i64,
    /// A short summary of how this version scored.
    #[serde(default)]
    evaluation: Option<serde_json::Map<String, Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct PublishArgs {
    /// Full path of the .gguf file to publish.
    file: String,
    /// Where to put it, as `owner/name`.
    repo_id: String,
    /// The file's name in the repo; its own name by default.
    #[serde(default)]
    path_in_repo: Option<String>,
    /// Let anyone download it. Leave out to publish privately.
    #[serde(default)]
    public: Option<bool>,
    /// The Hub you expect to publish to. It must be the one `onde` is set up
    /// for (`HF_ENDPOINT`, or Hugging Face).
    #[serde(default)]
    hub: Option<String>,
    /// The commit message.
    #[serde(default)]
    message: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct TrainArgs {
    /// A local project, as `owner/name`.
    project: String,
    /// A new name for this run.
    name: String,
    /// Full path of a JSONL of `{"text": …}`; the project's training data by default.
    #[serde(default)]
    data: Option<String>,
    /// 3 by default.
    #[serde(default)]
    epochs: Option<usize>,
    /// 0.0001 by default.
    #[serde(default)]
    learning_rate: Option<f64>,
    /// 8 by default.
    #[serde(default)]
    lora_rank: Option<usize>,
    /// The GGUF type: `q4_k_m` (default), `q8_0` or `f16`.
    #[serde(default)]
    dtype: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct EvalArgs {
    /// The local project whose questions to use, as `owner/name`.
    project: String,
    /// Full path of the .gguf file to evaluate.
    gguf: String,
    /// A name for the saved replies; the file's name by default.
    #[serde(default)]
    label: Option<String>,
    /// Replies per question, 3 by default.
    #[serde(default)]
    samples: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct JobArgs {
    /// The job ID, from the tool that started it or `job_list`.
    job_id: String,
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
        description = "List the Onde model catalog (including this user's custom models) as a \
                       JSON array, with the Hub each model's files come from."
    )]
    async fn models_list(&self) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let models = gresiq::load_catalog(&token).await.map_err(to_error_data)?;
        json_result(&models)
    }

    #[tool(
        description = "Register a fine-tuned GGUF model (already uploaded to a Hub) into the \
                       catalog, visible to this account only, so it can be assigned to an app. \
                       Returns the created catalog model as JSON."
    )]
    async fn model_register(
        &self,
        Parameters(args): Parameters<ModelRegisterArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let model = gresiq::NewModel {
            hf_repo_id: &args.hf_repo_id,
            name: &args.name,
            org: "Custom",
            family: &args.family,
            parameter_class: &args.parameter_class,
            format: "gguf",
            gguf_file: args.gguf_file.as_deref(),
            approx_size_bytes: args.approx_size_bytes,
            hub: args.hub.as_deref(),
            public: args.public,
        };
        let model = gresiq::register_model(&token, &model)
            .await
            .map_err(to_error_data)?;
        json_result(&model)
    }

    #[tool(description = "List the versions of a model you registered, oldest first.")]
    async fn model_versions_list(
        &self,
        Parameters(args): Parameters<ModelVersionsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let versions = gresiq::list_versions(&token, &args.model_id)
            .await
            .map_err(to_error_data)?;
        json_result(&versions)
    }

    #[tool(
        description = "Record one exact file of a model you registered (commit, file name, \
                       SHA-256, size), so apps can be pinned to it. A version is never edited."
    )]
    async fn model_version_add(
        &self,
        Parameters(args): Parameters<ModelVersionAddArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let evaluation = args.evaluation.map(Value::Object);
        let version = gresiq::ModelVersion {
            revision: &args.revision,
            gguf_file: &args.gguf_file,
            sha256: &args.sha256,
            size_bytes: args.size_bytes,
            evaluation: evaluation.as_ref(),
        };
        let version = gresiq::add_version(&token, &args.model_id, &version)
            .await
            .map_err(to_error_data)?;
        json_result(&version)
    }

    #[tool(
        description = "Assign a catalog model to an Onde app by their IDs, optionally at one \
                       version. The end app then loads it through the Onde SDK. The result's \
                       `previous` is what the app ran before: assign that to undo."
    )]
    async fn model_assign(
        &self,
        Parameters(args): Parameters<ModelAssignArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let token = self.access_token()?;
        let assigned = gresiq::assign_version(
            &token,
            &args.app_id,
            &args.model_id,
            args.version_id.as_deref(),
        )
        .await
        .map_err(to_error_data)?;
        json_result(&assigned)
    }

    #[tool(
        description = "Publish a GGUF to the Hub, privately unless `public` is set. Returns a \
                       job at once; poll `job_status`. The finished job's result has the hub, \
                       repo_id, revision, gguf_file, sha256 and size_bytes that \
                       `model_register` and `model_version_add` take."
    )]
    async fn publish(
        &self,
        Parameters(args): Parameters<PublishArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let request = PublishRequest {
            file: args.file.into(),
            repo_id: args.repo_id,
            path_in_repo: args.path_in_repo,
            public: args.public.unwrap_or(false),
            hub: args.hub,
            message: args.message,
        };
        publish::check(&request).map_err(|e| ErrorData::invalid_request(e.to_string(), None))?;
        let request = serde_json::to_value(&request).map_err(to_error_data)?;
        let job = Jobs::default()
            .start("publish", request)
            .map_err(to_error_data)?;
        json_result(&job)
    }

    #[tool(
        description = "Fine-tune the project's base model on its data and export a GGUF. \
                       Returns a job at once; poll `job_status`. The finished job's result \
                       names the GGUF."
    )]
    async fn train(
        &self,
        Parameters(args): Parameters<TrainArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let request = TrainRequest {
            project: args.project,
            name: args.name,
            data: args.data.map(Into::into),
            epochs: args.epochs,
            learning_rate: args.learning_rate,
            lora_rank: args.lora_rank,
            dtype: args.dtype,
        };
        let jobs = Jobs::default();
        model_jobs::check_train(&request, &jobs)
            .map_err(|e| ErrorData::invalid_request(format!("{e:#}"), None))?;
        let request = serde_json::to_value(&request).map_err(to_error_data)?;
        json_result(&jobs.start("train", request).map_err(to_error_data)?)
    }

    #[tool(
        description = "Run a GGUF over the project's questions and score the replies. Returns \
                       a job at once; poll `job_status`. The finished job's result has the \
                       scorecard and the replies file."
    )]
    async fn eval(
        &self,
        Parameters(args): Parameters<EvalArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let request = EvalRequest {
            project: args.project,
            gguf: args.gguf.into(),
            label: args.label,
            samples: args.samples,
        };
        let jobs = Jobs::default();
        model_jobs::check_eval(&request, &jobs)
            .map_err(|e| ErrorData::invalid_request(format!("{e:#}"), None))?;
        let request = serde_json::to_value(&request).map_err(to_error_data)?;
        json_result(&jobs.start("eval", request).map_err(to_error_data)?)
    }

    #[tool(description = "List long-running jobs, newest first.")]
    async fn job_list(&self) -> Result<CallToolResult, ErrorData> {
        json_result(&Jobs::default().list())
    }

    #[tool(description = "Show one job: its state, what it is doing, and its result or error.")]
    async fn job_status(
        &self,
        Parameters(args): Parameters<JobArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let job = Jobs::default().get(&args.job_id).map_err(to_error_data)?;
        json_result(&job)
    }

    #[tool(description = "Ask a running job to stop. Poll `job_status` until it says cancelled.")]
    async fn job_cancel(
        &self,
        Parameters(args): Parameters<JobArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let job = Jobs::default()
            .cancel(&args.job_id)
            .map_err(to_error_data)?;
        json_result(&job)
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

#[tool_handler(router = self.tools)]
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
                 GGUF to a Hub) → `model_version_add` → `model_assign`.",
            )
    }
}

/// Terminal commands and the tool each one runs.
const COMMANDS: &[(&str, &str, &str)] = &[
    ("apps", "list", "apps_list"),
    ("models", "list", "models_list"),
    ("models", "add", "model_register"),
    ("models", "versions", "model_versions_list"),
    ("models", "add-version", "model_version_add"),
    ("models", "assign", "model_assign"),
    ("train", "", "train"),
    ("eval", "", "eval"),
    ("publish", "", "publish"),
    ("jobs", "list", "job_list"),
    ("jobs", "status", "job_status"),
    ("jobs", "cancel", "job_cancel"),
];

/// Whether `word` starts a terminal command.
pub fn is_command(word: &str) -> bool {
    COMMANDS.iter().any(|(noun, _, _)| *noun == word)
}

/// The command lines `onde --help` lists.
pub fn command_usage() -> String {
    COMMANDS
        .iter()
        .map(|(noun, verb, _)| format!("onde {noun} {verb}").trim_end().to_string())
        .collect::<Vec<_>>()
        .join("\n  ")
}

/// The names of the arguments a tool takes.
fn flags_of(tool: &str) -> Vec<String> {
    OndeMcpServer::tool_router()
        .list_all()
        .iter()
        .find(|listed| listed.name == tool)
        .and_then(|listed| listed.input_schema.get("properties")?.as_object().cloned())
        .map(|properties| properties.keys().cloned().collect())
        .unwrap_or_default()
}

/// Turn `--app-id x --public` into the tool's arguments. Only the few that are
/// not text are converted.
fn arguments(tool: &str, words: &[String]) -> Result<Value> {
    let known = flags_of(tool);
    let mut arguments = serde_json::Map::new();
    let mut words = words.iter().peekable();
    while let Some(word) = words.next() {
        let name = word
            .strip_prefix("--")
            .map(|flag| flag.replace('-', "_"))
            .filter(|name| known.contains(name))
            .ok_or_else(|| {
                let flags: Vec<_> = known
                    .iter()
                    .map(|k| format!("--{}", k.replace('_', "-")))
                    .collect();
                anyhow!(
                    "Unexpected `{word}`. This command takes: {}",
                    flags.join(" ")
                )
            })?;
        let value = words.next_if(|next| !next.starts_with("--"));
        let value = match (name.as_str(), value) {
            ("public", None) => Value::Bool(true),
            (_, None) => return Err(anyhow!("`{word}` needs a value.")),
            (
                "public" | "size_bytes" | "approx_size_bytes" | "offset" | "limit" | "epochs"
                | "learning_rate" | "lora_rank" | "samples",
                Some(v),
            ) => serde_json::from_str(v).map_err(|_| anyhow!("`{word}` can't be `{v}`."))?,
            ("evaluation", Some(v)) => {
                serde_json::from_str(v).map_err(|e| anyhow!("`{word}` is not JSON: {e}"))?
            }
            (_, Some(v)) => Value::String(v.clone()),
        };
        arguments.insert(name, value);
    }
    Ok(Value::Object(arguments))
}

/// Run one terminal command: the same tool an agent calls, printed as JSON.
pub async fn command(words: &[String]) -> Result<()> {
    let (tool, rest) = COMMANDS
        .iter()
        .find_map(|(noun, verb, tool)| {
            let name: &[&str] = if verb.is_empty() {
                &[noun]
            } else {
                &[noun, verb]
            };
            let rest = words.get(name.len()..)?;
            let named = words.iter().zip(name).all(|(word, part)| word == part);
            named.then_some((tool, rest))
        })
        .ok_or_else(|| anyhow!("Usage:\n  {}", command_usage()))?;
    // Every command prints JSON, so `--json` is accepted and changes nothing.
    let rest: Vec<String> = rest.iter().filter(|w| *w != "--json").cloned().collect();
    let arguments = arguments(tool, &rest)?;
    let server = OndeMcpServer::new();
    let result = match *tool {
        "apps_list" => server.apps_list(parameters(arguments)?).await,
        "models_list" => server.models_list().await,
        "model_register" => server.model_register(parameters(arguments)?).await,
        "model_versions_list" => server.model_versions_list(parameters(arguments)?).await,
        "model_version_add" => server.model_version_add(parameters(arguments)?).await,
        "model_assign" => server.model_assign(parameters(arguments)?).await,
        "train" => server.train(parameters(arguments)?).await,
        "eval" => server.eval(parameters(arguments)?).await,
        "publish" => server.publish(parameters(arguments)?).await,
        "job_list" => server.job_list().await,
        "job_status" => server.job_status(parameters(arguments)?).await,
        "job_cancel" => server.job_cancel(parameters(arguments)?).await,
        other => return Err(anyhow!("No command runs `{other}`.")),
    }
    .map_err(|error| anyhow!("{}", error.message))?;
    for content in &result.content {
        if let Some(text) = content.as_text() {
            println!("{}", text.text);
        }
    }
    Ok(())
}

fn parameters<T: serde::de::DeserializeOwned>(arguments: Value) -> Result<Parameters<T>> {
    Ok(Parameters(serde_json::from_value(arguments)?))
}

/// The body of a job's process: see [`crate::jobs`].
pub async fn run_job(id: &str) -> Result<()> {
    Jobs::default()
        .run(id, |kind, args, reporter| async move {
            match kind.as_str() {
                "publish" => publish::run(serde_json::from_value(args)?, reporter).await,
                "train" => model_jobs::train(serde_json::from_value(args)?, reporter).await,
                "eval" => model_jobs::evaluate(serde_json::from_value(args)?, reporter).await,
                other => Err(anyhow!("Unknown kind of job: {other}")),
            }
        })
        .await
}

/// Run the MCP server over stdio until the client disconnects.
pub async fn serve(options: ServeOptions) -> Result<()> {
    let running = OndeMcpServer::with(&options)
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

    fn words(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn flags_become_the_tools_arguments() {
        let args = arguments(
            "model_register",
            &words("--hf-repo-id me/m --name 12 --public --approx-size-bytes 7"),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({"hf_repo_id": "me/m", "name": "12", "public": true, "approx_size_bytes": 7})
        );
        for line in [
            "--hf-repo me/m",
            "--name",
            "stray",
            "--approx-size-bytes big",
        ] {
            assert!(arguments("model_register", &words(line)).is_err(), "{line}");
        }
    }

    fn served(line: &str) -> Vec<String> {
        let server = OndeMcpServer::with(&ServeOptions::parse(&words(line)).unwrap());
        let mut names: Vec<_> = server
            .tools
            .list_all()
            .into_iter()
            .map(|tool| tool.name.to_string())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn every_tool_has_a_toolset_and_access() {
        let mut listed: Vec<_> = TOOLS.iter().map(|(name, _, _)| name.to_string()).collect();
        listed.sort();
        assert_eq!(served("--mcp"), listed);
        assert!(TOOLS.iter().all(|(_, set, _)| TOOLSETS.contains(set)));
    }

    #[test]
    fn read_only_and_toolsets_leave_tools_out() {
        let reads = served("--mcp --read-only");
        assert!(reads.contains(&"job_status".to_string()));
        for write in ["login", "model_assign", "publish", "train"] {
            assert!(!reads.contains(&write.to_string()), "{write}");
        }
        assert_eq!(
            served("--mcp --toolsets=account,apps --read-only"),
            ["apps_list", "me", "org_apps_list", "orgs_list"]
        );
        assert_eq!(served("--mcp --toolsets account").len(), 4);
        for bad in ["--mcp --readonly", "--mcp --toolsets", "--mcp --toolsets=x"] {
            assert!(ServeOptions::parse(&words(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn every_command_names_a_tool() {
        let tools: Vec<_> = OndeMcpServer::tool_router()
            .list_all()
            .into_iter()
            .map(|tool| tool.name.to_string())
            .collect();
        for (_, _, tool) in COMMANDS {
            assert!(tools.iter().any(|name| name == tool), "{tool}");
        }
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
