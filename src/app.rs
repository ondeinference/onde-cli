use {
    crate::token,
    anyhow::Result,
    crossterm::event::{Event, EventStream, KeyCode, KeyEventKind, KeyModifiers},
    futures::StreamExt,
    smbcloud_auth_sdk::{
        login::login_with_client, logout::logout_with_client, me::me_with_client,
        signup::signup_with_client,
    },
    smbcloud_model::{error_codes::ErrorResponse, login::AccountStatus},
    smbcloud_network::environment::Environment,
    tokio::sync::mpsc,
};

// ui.rs pulls OndeApp and OndeModel from here so it does not have to depend on the SDK directly.
pub use smbcloud_gresiq_sdk::{OndeApp, OndeModel};

use crate::console::MoveOptions;

/// The organization picker on the app detail screen.
#[derive(Debug, Clone)]
pub struct MovePicker {
    pub app_id: String,
    pub options: MoveOptions,
    pub cursor: usize,
    pub confirming: bool,
}

use crate::config::{HF_TOKEN, credentials};

#[derive(Debug, Clone, PartialEq)]
pub enum Screen {
    Auth,
    Apps,
    AppDetail,
    #[allow(dead_code)]
    Models,
    InferenceModels,
    Downloads,
    ModelDetail,
    FineTune,
    GgufDetail,
    CloneRepo,
    Chat,
    /// Pick which app to assign a just-registered fine-tuned model to.
    PublishModel,
}

/// An entry in the Onde inference model picker.
#[derive(Clone)]
pub struct InferenceModelEntry {
    /// HuggingFace model ID (e.g. "bartowski/Qwen2.5-3B-Instruct-GGUF")
    pub model_id: String,
    /// Human-readable name (e.g. "Qwen 2.5 3B (GGUF)")
    pub display_name: String,
    /// Organisation / publisher
    #[allow(dead_code)]
    pub org: String,
    /// Short description
    #[allow(dead_code)]
    pub description: String,
    /// Expected size in bytes
    pub expected_size_bytes: u64,
    /// Whether the model is already downloaded locally
    pub downloaded: bool,
    /// Which cache it lives in (if downloaded)
    #[allow(dead_code)]
    pub cache_source: Option<crate::hf::CacheSource>,
}

/// What kind of artifact was found on disk.
#[derive(Clone, PartialEq)]
pub enum ArtifactKind {
    /// A LoRA adapter (lora_adapter.safetensors).
    LoraAdapter,
    /// An exported GGUF model (.gguf file).
    Gguf,
}

/// A discovered artifact (adapter or exported model) on disk.
#[derive(Clone)]
pub struct AdapterEntry {
    /// Full path to the file.
    pub path: std::path::PathBuf,
    /// Directory name (snapshot hash or "lora-adapter").
    pub dir_name: String,
    /// File name for GGUF files, or "lora_adapter.safetensors" for adapters.
    pub file_name: String,
    /// Human-readable file size.
    pub size: String,
    /// Relative timestamp ("just now", "3h ago", etc.).
    pub modified: String,
    /// Whether this is a LoRA adapter or a GGUF export.
    pub kind: ArtifactKind,
}

/// Classify a filesystem path into a short, human-friendly location label.
///
/// Long absolute paths (e.g. the App Group container) get truncated to
/// gibberish in narrow TUI fields, so anywhere we'd otherwise print a raw
/// path we show this label instead.
///
/// - `"Onde Inference"`: inside the shared App Group container
/// - `"HF Cache"`: inside `~/.cache/huggingface/hub` or `$HF_HOME`
/// - the parent directory string: anything else, usually a custom or local export
pub fn location_label_for_path(path: &std::path::Path) -> String {
    let path_str = path.to_string_lossy();

    // App Group container (macOS)
    if path_str.contains("group.com.ondeinference.apps") {
        return "Onde Inference".to_string();
    }

    // Standard HF cache locations
    if path_str.contains(".cache/huggingface/hub") {
        return "HF Cache".to_string();
    }
    if let Ok(hf_home) = std::env::var("HF_HOME")
        && path_str.starts_with(&hf_home)
    {
        return "HF Cache".to_string();
    }

    // For custom or local paths, just show the directory.
    path.parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| path_str.to_string())
}

impl AdapterEntry {
    /// Classify the location of this artifact for display purposes.
    /// See [`location_label_for_path`].
    pub fn location_label(&self) -> String {
        location_label_for_path(&self.path)
    }

    /// Whether this GGUF should show the upload-to-HuggingFace UI.
    ///
    /// Only local fine-tune outputs should get the upload UI.
    /// If the model already came from a known HF cache, skip it.
    pub fn is_uploadable(&self) -> bool {
        let path_str = self.path.to_string_lossy();
        // App Group files were downloaded from HF, so skip them.
        if path_str.contains("group.com.ondeinference.apps") {
            return false;
        }
        // Not in the standard HF cache
        if path_str.contains(".cache/huggingface/hub") {
            return false;
        }
        if let Ok(hf_home) = std::env::var("HF_HOME")
            && path_str.starts_with(&hf_home)
        {
            return false;
        }
        true
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Mode {
    Signup,
    Signin,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Focus {
    Email,
    Password,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FineTuneFocus {
    ModelDir,
    DataPath,
    Rank,
    Epochs,
    Lr,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StatusTone {
    Neutral,
    Success,
    Error,
}

#[derive(Debug, Clone)]
pub struct Status {
    pub tone: StatusTone,
    pub message: String,
}

impl Status {
    pub fn neutral(msg: impl Into<String>) -> Self {
        Self {
            tone: StatusTone::Neutral,
            message: msg.into(),
        }
    }
    pub fn success(msg: impl Into<String>) -> Self {
        Self {
            tone: StatusTone::Success,
            message: msg.into(),
        }
    }
    pub fn error(msg: impl Into<String>) -> Self {
        Self {
            tone: StatusTone::Error,
            message: msg.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Profile {
    pub email: String,
}

pub enum AuthEvent {
    // auth
    SignupOk(String),
    SigninOk(Profile),
    ProfileOk(Profile),
    SignedOut,
    Failed(String),
    // apps
    AppsLoaded(Vec<OndeApp>),
    AppsLoadFailed(String),
    AppCreated(OndeApp),
    AppCreateFailed(String),
    AppRenamedOk {
        app_index: usize,
        new_name: String,
    },
    AppRenameFailed(String),
    MoveOptionsLoaded {
        app_id: String,
        options: MoveOptions,
    },
    AppMovedOk {
        org_name: String,
    },
    AppMoveFailed(String),
    // models (remote catalog for assignment)
    #[allow(dead_code)]
    ModelsLoaded(Vec<OndeModel>),
    #[allow(dead_code)]
    ModelsLoadFailed(String),
    ModelAssigned {
        app_index: usize,
        model_id: String,
    },
    ModelAssignFailed(String),
    // publish: register a freshly HF-uploaded fine-tune into the catalog
    ModelRegistered(OndeModel),
    ModelRegisterFailed(String),
    // downloads (catalog merged with local HF cache)
    DownloadsLoaded(Vec<crate::hf::MergedModel>),
    #[allow(dead_code)] // reserved for future explicit error reporting
    DownloadsLoadFailed(String),
    // HF Hub search
    HfSearchResults(Vec<crate::hf_search::HfModelInfo>),
    HfSearchFailed(String),
    // Model download
    ModelDownloadProgress(crate::hf_search::DownloadProgress),
    ModelDownloadComplete(String), // model_id
    ModelDownloadFailed(String),
    // inference model picker
    InferenceModelDownloadComplete(String), // model_id
    // fine-tune
    FineTuneProgress(crate::finetune::FineTuneProgress),
    // merge + GGUF export
    MergeProgress(crate::merge::MergeProgress),
    GgufProgress(crate::gguf::GgufProgress),
    // HF upload
    UploadProgress(crate::hf_upload::UploadProgress),
    CloneProgress(crate::hf_clone::CloneProgress),
    // chat
    ChatProgress(crate::chat::ChatProgress),
}

pub struct App {
    // auth
    pub mode: Mode,
    pub email: String,
    pub password: String,
    pub focus: Focus,
    pub status: Status,
    pub busy: bool,
    pub profile: Option<Profile>,
    pub should_quit: bool,
    // navigation
    pub screen: Screen,
    // apps list
    pub apps: Vec<OndeApp>,
    pub apps_cursor: usize,
    pub apps_offset: usize,
    pub apps_loaded: bool,
    // models list (remote catalog for assignment)
    pub models: Vec<OndeModel>,
    pub models_cursor: usize,
    pub models_offset: usize,
    pub models_loaded: bool,
    // inline create form
    pub creating_app: bool,
    pub new_app_name: String,
    // rename form (used on AppDetail screen)
    pub renaming_app: bool,
    pub rename_input: String,
    // organization picker for moving the app (used on AppDetail screen)
    pub move_picker: Option<MovePicker>,
    // which app we're picking a model for
    pub assigning_for_app_index: Option<usize>,
    // the model just registered from GgufDetail, pending assignment on the
    // PublishModel screen. Held by id/name directly (not a models_cursor
    // index) so a later models reload can never shift it onto a different row.
    pub publish_model_id: Option<String>,
    pub publish_model_name: Option<String>,
    // local HF cache downloads merged with remote catalog
    pub downloads: Vec<crate::hf::MergedModel>,
    pub downloads_cursor: usize,
    pub downloads_offset: usize,
    pub downloads_loaded: bool,
    // HF Hub search
    pub hf_search_active: bool,
    pub hf_search_query: String,
    pub hf_search_results: Vec<crate::hf_search::HfModelInfo>,
    pub hf_search_cursor: usize,
    pub hf_search_loading: bool,
    // Model download (runs in background, does not set app.busy)
    pub downloading: bool,
    pub download_progress: Option<crate::hf_search::DownloadProgress>,
    // fine-tune
    pub finetune_model_id: String,
    pub finetune_model_dir: String,
    pub finetune_data_path: String,
    pub finetune_rank: String,
    pub finetune_epochs: String,
    pub finetune_lr: String,
    pub finetune_focus: FineTuneFocus,
    pub finetune_running: bool,
    pub finetune_progress: Option<crate::finetune::FineTuneProgress>,
    // merge + GGUF export
    pub merge_running: bool,
    pub merge_progress: Option<crate::merge::MergeProgress>,
    pub gguf_running: bool,
    pub gguf_progress: Option<crate::gguf::GgufProgress>,
    pub merged_model_dir: Option<std::path::PathBuf>,
    // adapters discovered on the model detail screen
    pub adapter_list: Vec<AdapterEntry>,
    pub adapter_cursor: usize,
    /// `true` when the model on the detail screen has `config.json` (safetensors)
    /// and can therefore be fine-tuned.  GGUF-only models set this to `false`.
    pub model_detail_can_finetune: bool,
    // GGUF detail + upload
    pub selected_gguf: Option<AdapterEntry>,
    pub upload_running: bool,
    pub upload_progress: Option<crate::hf_upload::UploadProgress>,
    pub upload_repo_name: String,
    /// Create the repo as private (default). Toggled with Ctrl+P on the upload screen.
    pub upload_private: bool,
    /// Optional git tag created after the upload, e.g. `v1`.
    pub upload_tag: String,
    /// `true` when typing edits the tag instead of the repo name (Tab switches).
    pub upload_tag_focused: bool,
    // active project (set when entering fine-tune from CloneRepo)
    pub current_project: Option<crate::project::OndeProject>,
    // clone repo (check + base model selection)
    pub clone_repo_id: String,
    pub clone_repo_checking: bool,
    pub clone_repo_status: Option<crate::hf_clone::RepoStatus>,
    pub clone_base_cursor: usize,
    pub clone_progress: Option<crate::hf_clone::CloneProgress>,
    // chat (test a local GGUF before publishing)
    pub chat_messages: Vec<crate::chat::ChatMessage>,
    pub chat_input: String,
    pub chat_loading: bool,
    pub chat_thinking: bool,
    pub chat_progress: Option<crate::chat::ChatProgress>,
    pub chat_command_tx: Option<tokio::sync::mpsc::UnboundedSender<crate::chat::ChatCommand>>,
    pub chat_scroll_offset: usize,
    // inference model picker (Onde local GGUF models)
    pub inference_models: Vec<InferenceModelEntry>,
    pub inference_cursor: usize,
    pub inference_offset: usize,
    // deferred navigation: open ModelDetail after downloads finish loading
    pub pending_model_detail: bool,
}

impl App {
    pub fn new() -> Self {
        Self {
            mode: Mode::Signup,
            email: String::new(),
            password: String::new(),
            focus: Focus::Email,
            status: Status::neutral("Type your email and password."),
            busy: false,
            profile: None,
            should_quit: false,
            screen: Screen::Auth,
            apps: Vec::new(),
            apps_cursor: 0,
            apps_offset: 0,
            apps_loaded: false,
            models: Vec::new(),
            models_cursor: 0,
            models_offset: 0,
            models_loaded: false,
            creating_app: false,
            new_app_name: String::new(),
            renaming_app: false,
            rename_input: String::new(),
            move_picker: None,
            assigning_for_app_index: None,
            publish_model_id: None,
            publish_model_name: None,
            downloads: Vec::new(),
            downloads_cursor: 0,
            downloads_offset: 0,
            downloads_loaded: false,
            hf_search_active: false,
            hf_search_query: String::new(),
            hf_search_results: Vec::new(),
            hf_search_cursor: 0,
            hf_search_loading: false,
            downloading: false,
            download_progress: None,
            finetune_model_id: String::new(),
            finetune_model_dir: String::new(),
            finetune_data_path: String::new(),
            finetune_rank: "8".to_string(),
            finetune_epochs: "3".to_string(),
            finetune_lr: "0.00001".to_string(),
            finetune_focus: FineTuneFocus::ModelDir,
            finetune_running: false,
            finetune_progress: None,
            merge_running: false,
            merge_progress: None,
            gguf_running: false,
            gguf_progress: None,
            merged_model_dir: None,
            adapter_list: Vec::new(),
            adapter_cursor: 0,
            model_detail_can_finetune: false,
            selected_gguf: None,
            upload_running: false,
            upload_progress: None,
            upload_repo_name: String::new(),
            upload_private: true,
            upload_tag: String::new(),
            upload_tag_focused: false,
            current_project: None,
            clone_repo_id: String::new(),
            clone_repo_checking: false,
            clone_repo_status: None,
            clone_base_cursor: 0,
            clone_progress: None,
            chat_messages: Vec::new(),
            chat_input: String::new(),
            chat_loading: false,
            chat_thinking: false,
            chat_progress: None,
            chat_command_tx: None,
            chat_scroll_offset: 0,
            inference_models: Vec::new(),
            inference_cursor: 0,
            inference_offset: 0,
            pending_model_detail: false,
        }
    }

    fn idle_status(&self) -> Status {
        match self.mode {
            Mode::Signup => Status::neutral("Type your email and password."),
            Mode::Signin => Status::neutral("Sign in to your existing account."),
        }
    }

    pub fn switch_mode(&mut self, mode: Mode) {
        if self.busy {
            return;
        }
        self.mode = mode;
        if self.profile.is_none() {
            self.status = self.idle_status();
        }
    }

    pub fn apply(&mut self, event: AuthEvent) {
        // Download, search, merge, and gguf events run in the background without the busy flag.
        match &event {
            AuthEvent::ModelDownloadProgress(_)
            | AuthEvent::ModelDownloadComplete(_)
            | AuthEvent::ModelDownloadFailed(_)
            | AuthEvent::InferenceModelDownloadComplete(_)
            | AuthEvent::HfSearchResults(_)
            | AuthEvent::HfSearchFailed(_)
            | AuthEvent::MergeProgress(_)
            | AuthEvent::GgufProgress(_)
            | AuthEvent::UploadProgress(_)
            | AuthEvent::CloneProgress(_)
            | AuthEvent::ChatProgress(_) => {}
            _ => {
                self.busy = false;
            }
        }
        match event {
            // auth
            AuthEvent::SignupOk(message) => {
                self.password.clear();
                self.status = Status::success(message);
            }
            AuthEvent::SigninOk(profile) => {
                self.password.clear();
                self.profile = Some(profile);
                self.screen = Screen::Apps;
                self.status = Status::success("You're in.");
            }
            AuthEvent::ProfileOk(profile) => {
                self.profile = Some(profile);
                self.screen = Screen::Apps;
                self.status = Status::success("Still signed in.");
            }
            AuthEvent::SignedOut => {
                token::clear();
                self.profile = None;
                self.screen = Screen::Auth;
                self.apps.clear();
                self.apps_loaded = false;
                self.apps_cursor = 0;
                self.apps_offset = 0;
                self.models.clear();
                self.models_loaded = false;
                self.models_cursor = 0;
                self.models_offset = 0;
                self.creating_app = false;
                self.new_app_name.clear();
                self.renaming_app = false;
                self.rename_input.clear();
                self.move_picker = None;
                self.assigning_for_app_index = None;
                self.downloads.clear();
                self.downloads_loaded = false;
                self.downloads_cursor = 0;
                self.downloads_offset = 0;
                self.status = Status::neutral("Signed out.");
            }
            AuthEvent::Failed(message) => {
                self.status = Status::error(message);
            }
            // apps
            AuthEvent::AppsLoaded(apps) => {
                self.busy = false;
                self.apps = apps;
                self.apps_loaded = true;
                self.status = Status::success("Apps loaded.");
            }
            AuthEvent::AppsLoadFailed(msg) => {
                self.busy = false;
                self.status = Status::error(msg);
            }
            AuthEvent::AppCreated(app) => {
                self.busy = false;
                self.apps.insert(0, app);
                self.creating_app = false;
                self.new_app_name.clear();
                self.status = Status::success("App created.");
            }
            AuthEvent::AppCreateFailed(msg) => {
                self.busy = false;
                self.status = Status::error(msg);
            }
            AuthEvent::AppRenamedOk {
                app_index,
                new_name,
            } => {
                self.busy = false;
                self.renaming_app = false;
                self.rename_input.clear();
                if let Some(onde_app) = self.apps.get_mut(app_index) {
                    onde_app.name = new_name;
                }
                self.status = Status::success("App renamed.");
            }
            AuthEvent::AppRenameFailed(msg) => {
                self.busy = false;
                self.status = Status::error(msg);
            }
            AuthEvent::MoveOptionsLoaded { app_id, options } => {
                self.busy = false;
                // The answer is only good for the app it was asked about.
                let shown = self.apps.get(self.apps_cursor).map(|a| a.id.as_str());
                if matches!(self.screen, Screen::AppDetail) && shown == Some(app_id.as_str()) {
                    self.status = Status::neutral(format!(
                        "In {}. Choose where to move it.",
                        options.from.name
                    ));
                    self.move_picker = Some(MovePicker {
                        app_id,
                        options,
                        cursor: 0,
                        confirming: false,
                    });
                }
            }
            AuthEvent::AppMovedOk { org_name } => {
                self.busy = false;
                self.move_picker = None;
                self.status = Status::success(format!("App moved to {org_name}."));
            }
            AuthEvent::AppMoveFailed(msg) => {
                self.busy = false;
                self.move_picker = None;
                self.status = Status::error(msg);
            }
            // models
            AuthEvent::ModelsLoaded(models) => {
                self.busy = false;
                self.models = models;
                self.models_loaded = true;
                self.status = Status::neutral("Choose a model.");
            }
            AuthEvent::ModelsLoadFailed(msg) => {
                self.busy = false;
                self.status = Status::error(msg);
            }
            AuthEvent::ModelAssigned {
                app_index,
                model_id,
            } => {
                self.busy = false;
                self.screen = Screen::AppDetail;
                self.assigning_for_app_index = None;
                if let Some(onde_app) = self.apps.get_mut(app_index) {
                    // Resolve the display name from the loaded models list so
                    // the apps list and detail view update immediately without
                    // a round-trip. Falls back to the raw ID if not found.
                    let resolved_name = self
                        .models
                        .iter()
                        .find(|m| m.id == model_id)
                        .and_then(|m| m.name.clone())
                        .unwrap_or_else(|| model_id.clone());
                    onde_app.current_model_id = Some(model_id);
                    onde_app.active_model = Some(resolved_name);
                }
                self.status = Status::success("Model assigned.");
            }
            AuthEvent::ModelAssignFailed(msg) => {
                self.busy = false;
                self.status = Status::error(msg);
            }
            // publish
            AuthEvent::ModelRegistered(model) => {
                self.busy = false;
                let model_name = model
                    .name
                    .clone()
                    .or_else(|| model.hf_repo_id.clone())
                    .unwrap_or_else(|| "Model".to_string());
                // Held by id/name directly rather than a models_cursor index,
                // so this can't drift onto a different row if app.models is
                // ever reloaded/reordered while this screen is open.
                self.publish_model_id = Some(model.id.clone());
                self.publish_model_name = Some(model_name.clone());
                self.models.push(model);
                self.screen = Screen::PublishModel;
                self.apps_cursor = 0;
                self.apps_offset = 0;
                self.status = Status::success(format!(
                    "{model_name} registered. Pick an app to assign it to."
                ));
            }
            AuthEvent::ModelRegisterFailed(msg) => {
                self.busy = false;
                self.status = Status::error(format!("Registration failed: {msg}"));
            }
            // downloads
            AuthEvent::DownloadsLoaded(models) => {
                self.busy = false;
                self.downloads = models;
                self.downloads_loaded = true;
                if self.pending_model_detail {
                    self.pending_model_detail = false;
                    let active_model = self
                        .apps
                        .get(self.apps_cursor)
                        .and_then(|a| a.active_model.clone());
                    let current_model_id = self
                        .apps
                        .get(self.apps_cursor)
                        .and_then(|a| a.current_model_id.clone());
                    navigate_to_model_detail(
                        self,
                        active_model.as_deref(),
                        current_model_id.as_deref(),
                    );
                } else if self.downloads.is_empty() {
                    self.status = Status::neutral("No models downloaded yet.");
                } else {
                    self.status = Status::success(format!(
                        "{} model{} found.",
                        self.downloads.len(),
                        if self.downloads.len() == 1 { "" } else { "s" }
                    ));
                }
            }
            AuthEvent::DownloadsLoadFailed(msg) => {
                self.busy = false;
                self.downloads_loaded = true;
                self.status = Status::error(msg);
            }
            AuthEvent::FineTuneProgress(progress) => {
                match &progress {
                    crate::finetune::FineTuneProgress::Done { .. }
                    | crate::finetune::FineTuneProgress::Failed(_)
                    | crate::finetune::FineTuneProgress::Cancelled => {
                        self.finetune_running = false;
                    }
                    _ => {}
                }
                // The screen draws the phase and the Training line. The richer
                // events are for hosts that chart them.
                if !matches!(
                    progress,
                    crate::finetune::FineTuneProgress::Started { .. }
                        | crate::finetune::FineTuneProgress::Step { .. }
                ) {
                    self.finetune_progress = Some(progress);
                }
            }
            AuthEvent::HfSearchResults(results) => {
                self.hf_search_loading = false;
                self.hf_search_cursor = 0;
                self.hf_search_results = results;
                self.status = if self.hf_search_results.is_empty() {
                    Status::neutral("No models found.")
                } else {
                    Status::neutral(format!("{} models found.", self.hf_search_results.len()))
                };
            }
            AuthEvent::HfSearchFailed(msg) => {
                self.hf_search_loading = false;
                self.status = Status::error(msg);
            }
            AuthEvent::ModelDownloadProgress(progress) => {
                self.download_progress = Some(progress);
            }
            AuthEvent::ModelDownloadComplete(model_id) => {
                self.downloading = false;
                self.download_progress = None;
                self.hf_search_active = false;
                self.hf_search_query.clear();
                self.hf_search_results.clear();
                self.hf_search_cursor = 0;
                self.downloads_loaded = false; // triggers list reload
                self.status = Status::success(format!("{model_id} downloaded."));
            }
            AuthEvent::ModelDownloadFailed(msg) => {
                self.downloading = false;
                self.download_progress = None;
                self.status = Status::error(msg);
            }
            AuthEvent::InferenceModelDownloadComplete(model_id) => {
                self.downloading = false;
                self.download_progress = None;
                // Refresh the inference model list so the downloaded badge updates
                self.inference_models = build_inference_entries();
                self.status = Status::success(format!("{model_id} downloaded and ready."));
            }
            AuthEvent::MergeProgress(progress) => {
                match &progress {
                    crate::merge::MergeProgress::Done { output_path } => {
                        self.merge_running = false;
                        // Store the merged model directory for GGUF export
                        if let Some(parent) = output_path.parent() {
                            self.merged_model_dir = Some(parent.to_path_buf());
                        }
                    }
                    crate::merge::MergeProgress::Failed(_) => {
                        self.merge_running = false;
                    }
                    _ => {}
                }
                self.merge_progress = Some(progress);
            }
            AuthEvent::GgufProgress(progress) => {
                match &progress {
                    crate::gguf::GgufProgress::Done { .. }
                    | crate::gguf::GgufProgress::Failed(_) => {
                        self.gguf_running = false;
                    }
                    _ => {}
                }
                self.gguf_progress = Some(progress);
            }
            AuthEvent::UploadProgress(progress) => {
                match &progress {
                    crate::hf_upload::UploadProgress::Done { .. }
                    | crate::hf_upload::UploadProgress::Failed(_) => {
                        self.upload_running = false;
                    }
                    _ => {}
                }
                self.upload_progress = Some(progress);
            }
            AuthEvent::CloneProgress(progress) => {
                match &progress {
                    crate::hf_clone::CloneProgress::RepoChecked(status) => {
                        self.clone_repo_checking = false;
                        self.clone_repo_status = Some(status.clone());
                        match status {
                            crate::hf_clone::RepoStatus::NotFound => {
                                self.status =
                                    Status::neutral("Repo not found. Press Enter to create it.");
                            }
                            crate::hf_clone::RepoStatus::Empty { .. } => {
                                self.status = Status::neutral(
                                    "Repo is empty — pick a base model to fine-tune.",
                                );
                            }
                            crate::hf_clone::RepoStatus::HasModel { .. } => {
                                self.status = Status::success("Repo already has model files.");
                            }
                        }
                    }
                    crate::hf_clone::CloneProgress::RepoReady => {
                        self.clone_repo_checking = false;
                        self.status =
                            Status::success("Repo created. Pick a base model to fine-tune.");
                        // After creating, set status to Empty so the UI shows base model picker
                        self.clone_repo_status = Some(crate::hf_clone::RepoStatus::Empty {
                            repo_id: self.clone_repo_id.clone(),
                            files: vec![],
                        });
                    }
                    crate::hf_clone::CloneProgress::Failed(msg) => {
                        self.clone_repo_checking = false;
                        self.status = Status::error(msg.clone());
                    }
                    _ => {}
                }
                self.clone_progress = Some(progress);
            }
            AuthEvent::ChatProgress(progress) => {
                match &progress {
                    crate::chat::ChatProgress::LoadingModel => {
                        self.chat_loading = true;
                        self.chat_thinking = false;
                        self.status = Status::neutral("Loading model…");
                    }
                    crate::chat::ChatProgress::Ready { model_name } => {
                        self.chat_loading = false;
                        self.status =
                            Status::success(format!("{model_name} ready. Start chatting!"));
                    }
                    crate::chat::ChatProgress::Thinking => {
                        self.chat_thinking = true;
                        self.status = Status::neutral("Thinking…");
                    }
                    crate::chat::ChatProgress::StreamDelta(delta) => {
                        // Append the token to the current streaming assistant message.
                        if let Some(last) = self.chat_messages.last_mut() {
                            if last.role == crate::chat::ChatRole::Assistant {
                                last.content.push_str(delta);
                            } else {
                                self.chat_messages
                                    .push(crate::chat::ChatMessage::assistant(delta.clone()));
                            }
                        } else {
                            self.chat_messages
                                .push(crate::chat::ChatMessage::assistant(delta.clone()));
                        }
                        self.chat_scroll_offset = self.chat_messages.len().saturating_sub(1);
                    }
                    crate::chat::ChatProgress::Reply {
                        _text: _,
                        duration_display,
                    } => {
                        self.chat_thinking = false;
                        self.chat_scroll_offset = self.chat_messages.len().saturating_sub(1);
                        self.status = Status::success(format!(
                            "Reply in {duration_display}. Enter · send    Esc · back"
                        ));
                    }
                    crate::chat::ChatProgress::Error(msg) => {
                        self.chat_loading = false;
                        self.chat_thinking = false;
                        self.status = Status::error(msg.clone());
                    }
                }
                self.chat_progress = Some(progress);
            }
        }
    }
}

pub async fn run<B: ratatui::backend::Backend>(terminal: &mut ratatui::Terminal<B>) -> Result<()> {
    let mut app = App::new();
    let (tx, mut rx) = mpsc::unbounded_channel::<AuthEvent>();
    let mut events = EventStream::new();

    // pick up where we left off if there is a saved token
    if crate::config::is_connected()
        && let Some(saved_token) = token::load()
    {
        app.busy = true;
        app.status = Status::neutral("Restoring session…");
        let tx2 = tx.clone();
        tokio::spawn(async move {
            match me_with_client(Environment::Production, credentials(), &saved_token).await {
                Ok(user) => {
                    let _ = tx2.send(AuthEvent::ProfileOk(Profile { email: user.email }));
                }
                Err(_) => {
                    token::clear();
                    let _ = tx2.send(AuthEvent::Failed("Session expired. Sign in again.".into()));
                }
            }
        });
    }

    loop {
        terminal.draw(|frame| crate::ui::render(frame, &app))?;

        tokio::select! {
            maybe = events.next() => {
                match maybe {
                    Some(Ok(Event::Key(key))) if key.kind == KeyEventKind::Press => {
                        handle_key(&mut app, key, tx.clone());
                    }
                    None => break,
                    _ => {}
                }
            }
            maybe = rx.recv() => {
                if let Some(event) = maybe {
                    app.apply(event);
                    // kick off apps loading whenever we land on the Apps screen fresh
                    if app.profile.is_some()
                        && app.screen == Screen::Apps
                        && !app.apps_loaded
                        && !app.busy
                    {
                        trigger_load_apps(&mut app, tx.clone());
                    }
                    // Reload downloads list after a successful download.
                    if app.profile.is_some()
                        && app.screen == Screen::Downloads
                        && !app.downloads_loaded
                        && !app.busy
                        && !app.downloading
                    {
                        trigger_load_downloads(&mut app, tx.clone());
                    }
                }
            }
        }

        if app.should_quit {
            break;
        }
    }

    Ok(())
}

fn trigger_load_apps(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    if app.busy {
        return;
    }
    let token = token::load().unwrap_or_default();
    app.busy = true;
    app.status = Status::neutral("Loading apps…");
    tokio::spawn(async move {
        match crate::gresiq::load_apps(&token).await {
            Ok(apps) => {
                let _ = tx.send(AuthEvent::AppsLoaded(apps));
            }
            Err(e) => {
                let _ = tx.send(AuthEvent::AppsLoadFailed(e.to_string()));
            }
        }
    });
}

const MAX_VISIBLE: usize = 8;

fn handle_key(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    // while a request is in flight only Ctrl+C is allowed
    if app.busy {
        if matches!(
            (key.code, key.modifiers),
            (Char('c'), KeyModifiers::CONTROL)
        ) {
            app.should_quit = true;
        }
        return;
    }

    match app.screen {
        Screen::Auth => handle_key_auth(app, key, tx),
        Screen::Apps => handle_key_apps(app, key, tx),
        Screen::AppDetail => handle_key_app_detail(app, key, tx),
        Screen::InferenceModels => handle_key_inference_models(app, key, tx),
        Screen::Models => handle_key_models(app, key, tx),
        Screen::Downloads => handle_key_downloads(app, key, tx),
        Screen::ModelDetail => handle_key_model_detail(app, key, tx),
        Screen::GgufDetail => handle_key_gguf_detail(app, key, tx),
        Screen::FineTune => handle_key_finetune(app, key, tx),
        Screen::CloneRepo => handle_key_clone_repo(app, key, tx),
        Screen::Chat => handle_key_chat(app, key, tx),
        Screen::PublishModel => handle_key_publish_model(app, key, tx),
    }
}

fn handle_key_auth(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    match (key.code, key.modifiers) {
        (Char('c'), KeyModifiers::CONTROL) | (Esc, _) => {
            app.should_quit = true;
        }
        (Tab, _) => {
            app.focus = match app.focus {
                Focus::Email => Focus::Password,
                Focus::Password => Focus::Email,
            };
        }
        (Char('l'), KeyModifiers::CONTROL) => {
            app.switch_mode(Mode::Signin);
        }
        (Char('n'), KeyModifiers::CONTROL) => {
            app.switch_mode(Mode::Signup);
        }
        (Enter, _) => {
            submit(app, tx);
        }
        (Backspace, _) => match app.focus {
            Focus::Email => {
                app.email.pop();
            }
            Focus::Password => {
                app.password.pop();
            }
        },
        (Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => match app.focus {
            Focus::Email => app.email.push(c),
            Focus::Password => app.password.push(c),
        },
        _ => {}
    }
}

fn handle_key_apps(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    if app.creating_app {
        match (key.code, key.modifiers) {
            (Esc, _) => {
                app.creating_app = false;
                app.new_app_name.clear();
                app.status = app.idle_status();
            }
            (Enter, _) => {
                submit_create_app(app, tx);
            }
            (Backspace, _) => {
                app.new_app_name.pop();
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            (Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                app.new_app_name.push(c);
            }
            _ => {}
        }
    } else {
        match (key.code, key.modifiers) {
            (Up, _) | (Char('k'), KeyModifiers::NONE) => {
                app.apps_cursor = app.apps_cursor.saturating_sub(1);
                clamp_apps_scroll(app, MAX_VISIBLE);
            }
            (Down, _) | (Char('j'), KeyModifiers::NONE) => {
                if app.apps_cursor + 1 < app.apps.len() {
                    app.apps_cursor += 1;
                }
                clamp_apps_scroll(app, MAX_VISIBLE);
            }
            (Enter, _) if !app.apps.is_empty() => {
                app.screen = Screen::AppDetail;
                app.renaming_app = false;
                app.rename_input.clear();
                let app_name = app
                    .apps
                    .get(app.apps_cursor)
                    .map(|a| a.name.as_str())
                    .unwrap_or("app");
                app.status = Status::neutral(format!(
                    "{app_name} — m · model   r · rename   o · move   Esc · back"
                ));
            }
            (Char('n'), KeyModifiers::NONE) => {
                app.creating_app = true;
                app.status = Status::neutral("Type a name and press Enter.");
            }
            (Tab, _) => {
                app.screen = Screen::Downloads;
                app.downloads_cursor = 0;
                app.downloads_offset = 0;
                app.downloads_loaded = false;
                app.downloads.clear();
                trigger_load_downloads(app, tx);
            }
            (Char('s'), KeyModifiers::NONE) | (Char('s'), KeyModifiers::CONTROL) => {
                sign_out(app, tx);
            }
            (Esc, _) | (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            _ => {}
        }
    }
}

fn handle_key_app_detail(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    if app.move_picker.is_some() {
        handle_key_move_picker(app, key, tx);
    } else if app.renaming_app {
        match (key.code, key.modifiers) {
            (Esc, _) => {
                app.renaming_app = false;
                app.rename_input.clear();
                app.status = Status::neutral("Rename cancelled.");
            }
            (Enter, _) => {
                submit_rename_app(app, tx);
            }
            (Backspace, _) => {
                app.rename_input.pop();
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            (Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                app.rename_input.push(c);
            }
            _ => {}
        }
    } else {
        match (key.code, key.modifiers) {
            (Esc, _) => {
                app.screen = Screen::Apps;
                app.status = Status::neutral("Back to apps.");
            }
            (Enter, _) => {
                open_current_model_detail(app, tx.clone());
            }
            (Char('m'), KeyModifiers::NONE) => {
                open_inference_picker(app);
            }
            (Char('r'), KeyModifiers::NONE) => {
                let current_name = app
                    .apps
                    .get(app.apps_cursor)
                    .map(|a| a.name.clone())
                    .unwrap_or_default();
                app.rename_input = current_name;
                app.renaming_app = true;
                app.status = Status::neutral("Edit the name and press Enter.");
            }
            (Char('o'), KeyModifiers::NONE) if !app.busy => {
                load_move_options(app, tx);
            }
            (Char('s'), KeyModifiers::NONE) => {
                sign_out(app, tx);
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            _ => {}
        }
    }
}

fn load_move_options(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let Some(onde_app) = app.apps.get(app.apps_cursor) else {
        return;
    };
    let token = token::load().unwrap_or_default();
    let app_id = onde_app.id.clone();
    app.busy = true;
    app.status = Status::neutral("Loading organizations\u{2026}");
    tokio::spawn(async move {
        let event = match crate::console::move_options(&token, &app_id).await {
            Ok(options) => AuthEvent::MoveOptionsLoaded { app_id, options },
            Err(e) => AuthEvent::AppMoveFailed(e.to_string()),
        };
        let _ = tx.send(event);
    });
}

/// Up and down choose an organization, Enter asks to confirm, a second Enter
/// moves the app. Esc steps back.
fn handle_key_move_picker(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    if matches!(
        (key.code, key.modifiers),
        (Char('c'), KeyModifiers::CONTROL)
    ) {
        app.should_quit = true;
        return;
    }
    // A move in flight cannot be called back.
    if app.busy {
        return;
    }
    let Some(picker) = app.move_picker.as_mut() else {
        return;
    };
    match key.code {
        Esc if picker.confirming => {
            picker.confirming = false;
            app.status = Status::neutral("Choose where to move it.");
        }
        Esc => {
            app.move_picker = None;
            app.status = Status::neutral("Move cancelled.");
        }
        Up | Char('k') if !picker.confirming => {
            picker.cursor = picker.cursor.saturating_sub(1);
        }
        Down | Char('j') if !picker.confirming => {
            if picker.cursor + 1 < picker.options.targets.len() {
                picker.cursor += 1;
            }
        }
        Enter => {
            let Some(target) = picker.options.targets.get(picker.cursor).cloned() else {
                return;
            };
            if !picker.confirming {
                picker.confirming = true;
                app.status = Status::neutral(format!(
                    "Move to {}? New usage is billed there.",
                    target.name
                ));
                return;
            }
            let token = token::load().unwrap_or_default();
            let app_id = picker.app_id.clone();
            let from = picker.options.from.id.clone();
            app.busy = true;
            app.status = Status::neutral(format!("Moving to {}\u{2026}", target.name));
            tokio::spawn(async move {
                let moved = crate::console::move_app(&token, &app_id, &from, &target.id).await;
                let event = match moved {
                    Ok(()) => AuthEvent::AppMovedOk {
                        org_name: target.name,
                    },
                    Err(e) => AuthEvent::AppMoveFailed(e.to_string()),
                };
                let _ = tx.send(event);
            });
        }
        _ => {}
    }
}

fn submit_rename_app(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let name = app.rename_input.trim().to_string();
    if name.is_empty() {
        app.status = Status::error("Name cannot be empty.");
        return;
    }
    let Some(onde_app) = app.apps.get(app.apps_cursor) else {
        return;
    };
    let token = token::load().unwrap_or_default();
    let onde_app_id = onde_app.id.clone();
    let app_index = app.apps_cursor;
    app.busy = true;
    app.status = Status::neutral(format!("Renaming to \"{name}\"\u{2026}"));
    tokio::spawn(async move {
        match crate::gresiq::rename_app(&token, &onde_app_id, &name).await {
            Ok(_) => {
                let _ = tx.send(AuthEvent::AppRenamedOk {
                    app_index,
                    new_name: name,
                });
            }
            Err(e) => {
                let _ = tx.send(AuthEvent::AppRenameFailed(e.to_string()));
            }
        }
    });
}

fn handle_key_models(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    match (key.code, key.modifiers) {
        (Up, _) | (Char('k'), KeyModifiers::NONE) => {
            app.models_cursor = app.models_cursor.saturating_sub(1);
            clamp_models_scroll(app, MAX_VISIBLE);
        }
        (Down, _) | (Char('j'), KeyModifiers::NONE) => {
            if app.models_cursor + 1 < app.models.len() {
                app.models_cursor += 1;
            }
            clamp_models_scroll(app, MAX_VISIBLE);
        }
        (Enter, _) => {
            submit_assign_model(app, tx);
        }
        (Esc, _) => {
            app.screen = Screen::AppDetail;
            app.assigning_for_app_index = None;
            app.status = Status::neutral("Back to app.");
        }
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        _ => {}
    }
}

fn clamp_apps_scroll(app: &mut App, max_visible: usize) {
    if app.apps_cursor < app.apps_offset {
        app.apps_offset = app.apps_cursor;
    } else if app.apps_cursor >= app.apps_offset + max_visible {
        app.apps_offset = app.apps_cursor + 1 - max_visible;
    }
}

fn handle_key_downloads(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    // While a download is running, only allow quit.
    if app.downloading {
        if matches!(
            (key.code, key.modifiers),
            (Char('c'), KeyModifiers::CONTROL)
        ) {
            app.should_quit = true;
        }
        return;
    }

    if app.hf_search_active {
        match (key.code, key.modifiers) {
            (Esc, _) => {
                app.hf_search_active = false;
                app.hf_search_query.clear();
                app.hf_search_results.clear();
                app.hf_search_cursor = 0;
                app.hf_search_loading = false;
                app.status = Status::neutral("Search cancelled.");
            }
            (Enter, _) => {
                if !app.hf_search_results.is_empty() {
                    trigger_download(app, tx);
                } else if !app.hf_search_query.trim().is_empty() && !app.hf_search_loading {
                    trigger_hf_search(app, tx);
                }
            }
            (Up, _) | (Char('k'), KeyModifiers::NONE) => {
                app.hf_search_cursor = app.hf_search_cursor.saturating_sub(1);
            }
            (Down, _) | (Char('j'), KeyModifiers::NONE)
                if app.hf_search_cursor + 1 < app.hf_search_results.len() =>
            {
                app.hf_search_cursor += 1;
            }
            (Backspace, _) => {
                if !app.hf_search_results.is_empty() {
                    // Editing query clears old results.
                    app.hf_search_results.clear();
                    app.hf_search_cursor = 0;
                }
                if app.hf_search_query.pop().is_none() {
                    app.hf_search_active = false;
                }
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            (Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                // Editing query clears old results.
                if !app.hf_search_results.is_empty() {
                    app.hf_search_results.clear();
                    app.hf_search_cursor = 0;
                }
                app.hf_search_query.push(c);
            }
            _ => {}
        }
        return;
    }

    // Normal Downloads screen navigation.
    match (key.code, key.modifiers) {
        (Up, _) | (Char('k'), KeyModifiers::NONE) => {
            app.downloads_cursor = app.downloads_cursor.saturating_sub(1);
            clamp_downloads_scroll(app, MAX_VISIBLE);
        }
        (Down, _) | (Char('j'), KeyModifiers::NONE) => {
            if app.downloads_cursor + 1 < app.downloads.len() {
                app.downloads_cursor += 1;
            }
            clamp_downloads_scroll(app, MAX_VISIBLE);
        }
        (Enter, _) if !app.downloads.is_empty() => {
            // Scan for existing adapters before entering the detail screen
            let can_finetune;
            if let Some(model) = app.downloads.get(app.downloads_cursor) {
                let resolved = resolve_hf_cache_path(&model.model_id);
                can_finetune = !resolved.is_empty()
                    && std::path::Path::new(&resolved).join("config.json").exists();
                app.adapter_list = scan_adapters(&resolved);
                app.adapter_cursor = 0;
            } else {
                can_finetune = false;
            }
            app.model_detail_can_finetune = can_finetune;
            app.screen = Screen::ModelDetail;
            if app.adapter_list.is_empty() {
                app.status = Status::neutral("Model details.");
            } else {
                let ft_hint = if can_finetune {
                    "   f · fine-tune new"
                } else {
                    ""
                };
                app.status = Status::success(format!(
                    "{} adapter{} found. Enter · merge & export{ft_hint}",
                    app.adapter_list.len(),
                    if app.adapter_list.len() == 1 { "" } else { "s" }
                ));
            }
        }
        (Char('c'), KeyModifiers::NONE) => {
            app.clone_repo_id.clear();
            app.clone_repo_status = None;
            app.clone_base_cursor = 0;
            app.clone_repo_checking = false;
            app.clone_progress = None;
            app.screen = Screen::CloneRepo;
            app.status = Status::neutral("Enter a HuggingFace repo ID to check.");
        }
        (Char('/'), KeyModifiers::NONE) => {
            app.hf_search_active = true;
            app.hf_search_query.clear();
            app.hf_search_results.clear();
            app.hf_search_cursor = 0;
            app.hf_search_loading = false;
            app.status = Status::neutral("Search HuggingFace Hub.");
        }
        (Esc, _) | (Tab, _) => {
            app.screen = Screen::Apps;
            app.status = app.idle_status();
        }
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        _ => {}
    }
}

fn handle_key_model_detail(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    _tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    match (key.code, key.modifiers) {
        (Esc, _) => {
            app.screen = Screen::Downloads;
            app.adapter_list.clear();
            app.adapter_cursor = 0;
            app.status = Status::neutral("Back to models.");
        }
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        // Navigate adapter list
        (Up, _) | (Char('k'), KeyModifiers::NONE) => {
            app.adapter_cursor = app.adapter_cursor.saturating_sub(1);
        }
        (Down, _) | (Char('j'), KeyModifiers::NONE)
            if !app.adapter_list.is_empty() && app.adapter_cursor + 1 < app.adapter_list.len() =>
        {
            app.adapter_cursor += 1;
        }
        // Enter on a GGUF artifact — open GGUF detail screen
        (Enter, _)
            if app
                .adapter_list
                .get(app.adapter_cursor)
                .is_some_and(|a| a.kind == ArtifactKind::Gguf) =>
        {
            if let Some(entry) = app.adapter_list.get(app.adapter_cursor) {
                // Use the project repo ID when available (e.g. "ondeinference/rumi"),
                // otherwise derive from the base model name.
                app.upload_repo_name = if let Some(ref project) = app.current_project {
                    project.repo_id.clone()
                } else {
                    let base_name = app
                        .downloads
                        .get(app.downloads_cursor)
                        .map(|m| m.model_id.replace('/', "-"))
                        .unwrap_or_else(|| "finetuned-model".to_string());
                    let stem = entry
                        .file_name
                        .strip_suffix(".gguf")
                        .unwrap_or(&entry.file_name);
                    format!("ondeinference/{base_name}-{stem}")
                };
                app.selected_gguf = Some(entry.clone());
                app.upload_progress = None;
                app.upload_running = false;
                app.screen = Screen::GgufDetail;
                // Upload only applies to local fine-tune outputs; GGUFs that
                // came from HF (App Group / HF cache) have nowhere to go.
                app.status = if entry.is_uploadable() {
                    Status::neutral("GGUF model details. Enter · upload to HuggingFace")
                } else {
                    Status::neutral("GGUF model details. c · test in chat")
                };
            }
        }
        // Enter or 'm' — merge the selected LoRA adapter (skip fine-tuning)
        (Enter, _) | (Char('m'), KeyModifiers::NONE)
            if app
                .adapter_list
                .get(app.adapter_cursor)
                .is_some_and(|a| a.kind == ArtifactKind::LoraAdapter) =>
        {
            if let Some(adapter) = app.adapter_list.get(app.adapter_cursor) {
                if let Some(model) = app.downloads.get(app.downloads_cursor) {
                    let resolved = resolve_hf_cache_path(&model.model_id);
                    if resolved.is_empty() {
                        app.status = Status::error("Model not downloaded locally.");
                        return;
                    }

                    let adapter_path = adapter.path.clone();
                    app.finetune_model_id = model.model_id.clone();
                    app.finetune_model_dir = resolved.clone();

                    // Set finetune_progress to Done so the FineTune screen
                    // shows the post-training view with merge/export actions.
                    app.finetune_progress = Some(crate::finetune::FineTuneProgress::Done {
                        adapter_path: adapter_path.clone(),
                    });
                    app.finetune_running = false;
                    app.merge_progress = None;
                    app.gguf_progress = None;
                    app.merged_model_dir = None;
                    app.screen = Screen::FineTune;
                    app.status =
                        Status::neutral("Adapter selected. Press m to merge, Esc to go back.");
                }
            } else {
                app.status = Status::error("No adapter selected.");
            }
        }
        (Char('f'), KeyModifiers::NONE) if app.model_detail_can_finetune => {
            if let Some(model) = app.downloads.get(app.downloads_cursor) {
                let resolved = resolve_hf_cache_path(&model.model_id);
                if resolved.is_empty() {
                    app.status = Status::error("Model not downloaded locally.");
                } else {
                    app.finetune_model_id = model.model_id.clone();
                    app.finetune_model_dir = resolved;
                    app.finetune_data_path = finetune_data_path_for_model(&model.model_id);
                    app.current_project = None; // no project context from model detail
                    app.finetune_focus = FineTuneFocus::DataPath;
                    app.finetune_running = false;
                    app.finetune_progress = None;
                    app.screen = Screen::FineTune;
                    app.status = Status::neutral("Configure fine-tuning.");
                }
            }
        }
        _ => {}
    }
}

/// Resolve a HuggingFace model ID to its local cache snapshot directory, or an
/// empty string if it is not downloaded. See [`crate::models::resolve_snapshot`].
fn resolve_hf_cache_path(model_id: &str) -> String {
    crate::models::resolve_snapshot(model_id)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Scan for existing `lora_adapter.safetensors` files and `.gguf` exports under
/// the model's snapshots directory. Returns entries sorted by modification time
/// (newest first).
fn scan_adapters(model_dir: &str) -> Vec<AdapterEntry> {
    if model_dir.is_empty() {
        return Vec::new();
    }
    let snapshots_dir = std::path::Path::new(model_dir)
        .parent()
        .unwrap_or_else(|| std::path::Path::new(""));

    let mut artifacts: Vec<AdapterEntry> = Vec::new();

    let Ok(entries) = std::fs::read_dir(snapshots_dir) else {
        return artifacts;
    };

    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let dir_name = entry.file_name().to_string_lossy().to_string();

        // Check for LoRA adapter
        let adapter_file = dir.join("lora_adapter.safetensors");
        if adapter_file.exists()
            && let Some(ae) = make_artifact_entry(
                &adapter_file,
                &dir_name,
                "lora_adapter.safetensors",
                ArtifactKind::LoraAdapter,
            )
        {
            artifacts.push(ae);
        }

        // Check for any .gguf files in this subdirectory
        if let Ok(sub_entries) = std::fs::read_dir(&dir) {
            for sub in sub_entries.flatten() {
                let fname = sub.file_name().to_string_lossy().to_string();
                if fname.ends_with(".gguf")
                    && let Some(ae) =
                        make_artifact_entry(&sub.path(), &dir_name, &fname, ArtifactKind::Gguf)
                {
                    artifacts.push(ae);
                }
            }
        }
    }

    // Also check the snapshots parent directory itself for .gguf files
    // (GGUF export writes to e.g. .../snapshots/model-finetuned-q8_0.gguf)
    if let Ok(parent_entries) = std::fs::read_dir(snapshots_dir) {
        for entry in parent_entries.flatten() {
            let path = entry.path();
            if path.is_file() {
                let fname = entry.file_name().to_string_lossy().to_string();
                if fname.ends_with(".gguf")
                    && let Some(ae) =
                        make_artifact_entry(&path, "snapshots", &fname, ArtifactKind::Gguf)
                {
                    artifacts.push(ae);
                }
            }
        }
    }

    // Sort newest first
    artifacts.sort_by(|a, b| {
        let ma = std::fs::metadata(&a.path)
            .ok()
            .and_then(|m| m.modified().ok());
        let mb = std::fs::metadata(&b.path)
            .ok()
            .and_then(|m| m.modified().ok());
        mb.cmp(&ma)
    });

    artifacts
}

fn make_artifact_entry(
    path: &std::path::Path,
    dir_name: &str,
    file_name: &str,
    kind: ArtifactKind,
) -> Option<AdapterEntry> {
    let meta = std::fs::metadata(path).ok()?;
    let size = format_adapter_size(meta.len());
    let modified = meta
        .modified()
        .ok()
        .map(|t| {
            let elapsed = t.elapsed().unwrap_or_default();
            let secs = elapsed.as_secs();
            if secs < 60 {
                "just now".to_string()
            } else if secs < 3600 {
                format!("{}m ago", secs / 60)
            } else if secs < 86400 {
                format!("{}h ago", secs / 3600)
            } else {
                format!("{}d ago", secs / 86400)
            }
        })
        .unwrap_or_else(|| "–".to_string());
    Some(AdapterEntry {
        path: path.to_path_buf(),
        dir_name: dir_name.to_string(),
        file_name: file_name.to_string(),
        size,
        modified,
        kind,
    })
}

fn handle_key_gguf_detail(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    // While uploading, only allow Ctrl+C
    if app.upload_running {
        if matches!(
            (key.code, key.modifiers),
            (Char('c'), KeyModifiers::CONTROL)
        ) {
            app.should_quit = true;
        }
        return;
    }

    // If upload is done or failed, Esc goes back; otherwise show result
    if let Some(crate::hf_upload::UploadProgress::Done { ref url }) = app.upload_progress {
        let url_owned = url.clone();
        match (key.code, key.modifiers) {
            (Esc, _) => {
                app.screen = Screen::ModelDetail;
                app.selected_gguf = None;
                app.upload_progress = None;
                app.status = Status::success(format!("Uploaded: {url_owned}"));
            }
            (Char('a'), KeyModifiers::NONE) => {
                trigger_publish_model(app, tx);
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            _ => {}
        }
        return;
    }

    match (key.code, key.modifiers) {
        (Esc, _) => {
            app.screen = Screen::ModelDetail;
            app.selected_gguf = None;
            app.upload_progress = None;
            app.status = Status::neutral("Back to model.");
        }
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        // 'c' — open the chat screen to test this GGUF
        (Char('c'), KeyModifiers::NONE) => {
            if let Some(ref gguf) = app.selected_gguf {
                trigger_chat(app, gguf.path.clone(), tx);
            }
        }
        // Upload-only keys — guarded behind is_uploadable()
        (Backspace, _)
            if app
                .selected_gguf
                .as_ref()
                .is_some_and(|g| g.is_uploadable()) =>
        {
            if app.upload_tag_focused {
                app.upload_tag.pop();
            } else {
                app.upload_repo_name.pop();
            }
        }
        (Tab, _)
            if app
                .selected_gguf
                .as_ref()
                .is_some_and(|g| g.is_uploadable()) =>
        {
            app.upload_tag_focused = !app.upload_tag_focused;
        }
        (Char('p'), KeyModifiers::CONTROL)
            if app
                .selected_gguf
                .as_ref()
                .is_some_and(|g| g.is_uploadable()) =>
        {
            app.upload_private = !app.upload_private;
        }
        (Enter, _)
            if app
                .selected_gguf
                .as_ref()
                .is_some_and(|g| g.is_uploadable()) =>
        {
            if app.upload_repo_name.is_empty() {
                app.status = Status::error("Repo name cannot be empty.");
                return;
            }
            let token = HF_TOKEN.to_string();
            if token.is_empty() {
                app.status = Status::error("No HF_TOKEN set. Add it to .env and rebuild.");
                return;
            }
            let Some(ref gguf) = app.selected_gguf else {
                app.status = Status::error("No GGUF file selected.");
                return;
            };

            // README.md and LICENSE in the project dir ride along in the same commit.
            let extra_files: Vec<(String, std::path::PathBuf)> = app
                .current_project
                .as_ref()
                .map(|project| {
                    ["README.md", "LICENSE"]
                        .into_iter()
                        .map(|name| (name.to_string(), project.project_dir.join(name)))
                        .filter(|(_, path)| path.is_file())
                        .collect()
                })
                .unwrap_or_default();
            let tag = Some(app.upload_tag.trim().to_string()).filter(|tag| !tag.is_empty());
            if let Some(Err(message)) = tag.as_deref().map(crate::hf_upload::validate_tag) {
                app.status = Status::error(message);
                return;
            }

            let config = crate::hf_upload::UploadConfig {
                file_path: gguf.path.clone(),
                repo_id: app.upload_repo_name.clone(),
                path_in_repo: gguf.file_name.clone(),
                hf_token: token,
                commit_message: format!("Upload fine-tuned GGUF: {}", gguf.file_name),
                private: app.upload_private,
                extra_files,
                tag,
            };

            app.upload_running = true;
            app.upload_progress = None;
            app.status = Status::neutral("Uploading to HuggingFace…");

            let (upload_tx, mut upload_rx) = mpsc::unbounded_channel();
            let auth_tx = tx.clone();
            tokio::spawn(async move {
                crate::hf_upload::start_upload(config, upload_tx).await;
            });
            tokio::spawn(async move {
                while let Some(progress) = upload_rx.recv().await {
                    let _ = auth_tx.send(AuthEvent::UploadProgress(progress));
                }
            });
        }
        // Printable chars edit the repo name — only when uploadable
        (Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT)
            if app
                .selected_gguf
                .as_ref()
                .is_some_and(|g| g.is_uploadable()) =>
        {
            if app.upload_tag_focused {
                app.upload_tag.push(c);
            } else {
                app.upload_repo_name.push(c);
            }
        }
        _ => {}
    }
}

/// Registers the just-uploaded GGUF into the GresIQ catalog, private to this
/// account, then moves to the app picker so it can be assigned right away.
fn trigger_publish_model(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    if app.busy {
        return;
    }
    let Some(ref gguf) = app.selected_gguf else {
        return;
    };
    let hf_repo_id = app.upload_repo_name.clone();
    if hf_repo_id.is_empty() {
        app.status = Status::error("No uploaded repo to register.");
        return;
    }
    let gguf_file = gguf.file_name.clone();
    let approx_size_bytes = std::fs::metadata(&gguf.path).ok().map(|m| m.len() as i64);
    let base_model_id = app
        .current_project
        .as_ref()
        .map(|p| p.base_model_id.clone());
    let (base_name, family, parameter_class) = derive_base_model_meta(base_model_id.as_deref());
    let display_name = format!("{base_name} (Fine-tuned)");
    let token = token::load().unwrap_or_default();

    // Make sure the apps list is ready by the time the picker shows up. This
    // must run before `app.busy` is set below -- trigger_load_apps early-
    // returns if busy is already true, so reordering these two would make
    // the apps fetch silently no-op.
    if !app.apps_loaded {
        trigger_load_apps(app, tx.clone());
    }

    app.busy = true;
    app.status = Status::neutral("Registering model…");

    tokio::spawn(async move {
        match crate::gresiq::create_model(
            &token,
            &hf_repo_id,
            &display_name,
            &family,
            &parameter_class,
            Some(&gguf_file),
            approx_size_bytes,
        )
        .await
        {
            Ok(model) => {
                let _ = tx.send(AuthEvent::ModelRegistered(model));
            }
            Err(e) => {
                let _ = tx.send(AuthEvent::ModelRegisterFailed(e.to_string()));
            }
        }
    });
}

/// True if `size` (e.g. "3B") appears in `haystack` as its own token, bounded
/// on both sides by a non-alphanumeric character (or the string edge). "3B"
/// is a plain substring of "13B"/"43B" (digit before) and of "3BETA"/"3B2"
/// (alphanumeric after), so a naive `.contains()` would misdetect those.
/// A preceding "." also disqualifies a match: "7B" inside "1.7B" is the tail
/// of a decimal size, not a 7B model.
fn contains_size_token(haystack: &str, size: &str) -> bool {
    let mut start = 0;
    while let Some(idx) = haystack[start..].find(size) {
        let abs_idx = start + idx;
        let end_idx = abs_idx + size.len();
        let preceded_by_digit_or_dot = haystack.as_bytes()[..abs_idx]
            .last()
            .is_some_and(|b| b.is_ascii_digit() || *b == b'.');
        let followed_by_alnum = haystack.as_bytes()[end_idx..]
            .first()
            .is_some_and(u8::is_ascii_alphanumeric);
        if !preceded_by_digit_or_dot && !followed_by_alnum {
            return true;
        }
        start = abs_idx + 1;
    }
    false
}

/// Best-effort display name / family / parameter class for a fine-tune,
/// derived from the base model it was trained from. Falls back to generic
/// values when the base model isn't one of the officially supported ones.
fn derive_base_model_meta(base_model_id: Option<&str>) -> (String, String, String) {
    let base_model_id = base_model_id.unwrap_or("");
    let info = onde::inference::models::SUPPORTED_MODEL_INFO
        .iter()
        .find(|i| i.id == base_model_id);

    let base_name = info.map(|i| i.name.to_string()).unwrap_or_else(|| {
        base_model_id
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("Custom model")
            .to_string()
    });

    let haystack = format!("{base_model_id} {base_name}").to_lowercase();
    // Checked in this order (most-specific first) because "qwen2.5-coder"
    // also contains the substring "qwen2.5" — reordering these would make
    // coder models misclassified as plain qwen2.5.
    let family = if haystack.contains("qwen3") {
        "qwen3"
    } else if haystack.contains("qwen2.5-coder") || haystack.contains("qwen2_5-coder") {
        "qwen2.5-coder"
    } else if haystack.contains("qwen2.5") || haystack.contains("qwen2_5") {
        "qwen2.5"
    } else {
        "custom"
    }
    .to_string();

    // Covers the Qwen2.5 (0.5B–72B) and Qwen3 (0.6B–235B) lineups plus other
    // common parameter counts. `contains_size_token` enforces token boundaries
    // (no digit or "." before, no alphanumeric after), so no entry here can
    // match inside another — ordering is not load-bearing.
    const SIZES: &[&str] = &[
        "0.5B", "0.6B", "1.5B", "1.7B", "1.8B", "2B", "3B", "4B", "7B", "8B", "9B", "13B", "14B",
        "30B", "32B", "70B", "72B", "235B",
    ];
    let haystack_upper = haystack.to_uppercase();
    let parameter_class = SIZES
        .iter()
        .find(|s| contains_size_token(&haystack_upper, s))
        .map(|s| s.to_string())
        .unwrap_or_else(|| "unknown".to_string());

    (base_name, family, parameter_class)
}

fn handle_key_publish_model(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    match (key.code, key.modifiers) {
        (Up, _) | (Char('k'), KeyModifiers::NONE) => {
            app.apps_cursor = app.apps_cursor.saturating_sub(1);
            clamp_apps_scroll(app, MAX_VISIBLE);
        }
        (Down, _) | (Char('j'), KeyModifiers::NONE) => {
            if app.apps_cursor + 1 < app.apps.len() {
                app.apps_cursor += 1;
            }
            clamp_apps_scroll(app, MAX_VISIBLE);
        }
        (Enter, _) if !app.apps.is_empty() => {
            submit_assign_published_model(app, tx);
        }
        (Esc, _) => {
            app.publish_model_id = None;
            app.publish_model_name = None;
            app.screen = Screen::GgufDetail;
            app.status = Status::neutral("Model registered — assign it later from Apps.");
        }
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        _ => {}
    }
}

/// Assigns the model held in `app.publish_model_id` to the app currently
/// selected in the picker. Reads the target model by id, not by indexing
/// into `app.models` with a cursor, so it can't silently assign the wrong
/// row if the models list is ever reloaded or reordered while this screen
/// is open.
fn submit_assign_published_model(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    if app.busy {
        return;
    }
    let Some(model_id) = app.publish_model_id.clone() else {
        return;
    };
    let Some(onde_app) = app.apps.get(app.apps_cursor) else {
        return;
    };
    let token = token::load().unwrap_or_default();
    let onde_app_id = onde_app.id.clone();
    let app_index = app.apps_cursor;
    let model_name = app
        .publish_model_name
        .clone()
        .unwrap_or_else(|| model_id.clone());
    app.busy = true;
    app.publish_model_id = None;
    app.publish_model_name = None;
    app.status = Status::neutral(format!("Assigning {model_name}…"));
    tokio::spawn(async move {
        match crate::gresiq::assign_model(&token, &onde_app_id, &model_id).await {
            Ok(()) => {
                let _ = tx.send(AuthEvent::ModelAssigned {
                    app_index,
                    model_id,
                });
            }
            Err(e) => {
                let _ = tx.send(AuthEvent::ModelAssignFailed(e.to_string()));
            }
        }
    });
}

fn format_adapter_size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1}GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.0}MB", bytes as f64 / 1e6)
    } else {
        format!("{:.0}KB", bytes as f64 / 1e3)
    }
}

fn trigger_chat(
    app: &mut App,
    gguf_path: std::path::PathBuf,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    // Reset chat state for a fresh session.
    app.chat_messages.clear();
    app.chat_input.clear();
    app.chat_loading = false;
    app.chat_thinking = false;
    app.chat_progress = None;
    app.chat_scroll_offset = 0;
    app.chat_command_tx = None;

    let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<crate::chat::ChatProgress>();
    let (command_tx, command_rx) = mpsc::unbounded_channel::<crate::chat::ChatCommand>();

    app.chat_command_tx = Some(command_tx);
    app.screen = Screen::Chat;
    app.status = Status::neutral("Loading model from disk…");

    // Spawn the background chat worker.
    tokio::spawn(async move {
        crate::chat::start_chat(gguf_path, progress_tx, command_rx).await;
    });

    // Forward progress events to the main event loop.
    tokio::spawn(async move {
        while let Some(progress) = progress_rx.recv().await {
            let _ = tx.send(AuthEvent::ChatProgress(progress));
        }
    });
}

fn handle_key_chat(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    _tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    // While model is loading or inference is running, only allow Ctrl+C.
    if app.chat_loading || app.chat_thinking {
        if matches!(
            (key.code, key.modifiers),
            (Char('c'), KeyModifiers::CONTROL)
        ) {
            app.should_quit = true;
        }
        return;
    }

    match (key.code, key.modifiers) {
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        (Esc, _) => {
            // Send Quit to the background worker so it can clean up.
            if let Some(ref tx) = app.chat_command_tx {
                let _ = tx.send(crate::chat::ChatCommand::Quit);
            }
            app.chat_command_tx = None;
            app.screen = Screen::GgufDetail;
            app.status = Status::neutral("Back to GGUF detail.");
        }
        // Scroll up through message history.
        (Up, _) | (Char('k'), KeyModifiers::NONE) => {
            app.chat_scroll_offset = app.chat_scroll_offset.saturating_sub(1);
        }
        // Scroll down through message history.
        (Down, _) | (Char('j'), KeyModifiers::NONE) => {
            let max = app.chat_messages.len().saturating_sub(1);
            if app.chat_scroll_offset < max {
                app.chat_scroll_offset += 1;
            }
        }
        // Delete last character from input.
        (Backspace, _) => {
            app.chat_input.pop();
        }
        // Send the message.
        (Enter, _) => {
            let text = app.chat_input.trim().to_string();
            if text.is_empty() {
                return;
            }
            if let Some(ref tx) = app.chat_command_tx {
                app.chat_messages
                    .push(crate::chat::ChatMessage::user(text.clone()));
                app.chat_scroll_offset = app.chat_messages.len().saturating_sub(1);
                app.chat_input.clear();
                app.chat_thinking = true;
                app.status = Status::neutral("Thinking…");
                let _ = tx.send(crate::chat::ChatCommand::SendMessage(text));
            } else {
                app.status = Status::error("Chat engine not ready.");
            }
        }
        // Append printable characters to the input buffer.
        (Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            app.chat_input.push(c);
        }
        _ => {}
    }
}

fn handle_key_finetune(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    // While any background task is running, only allow Ctrl+C
    if app.finetune_running || app.merge_running || app.gguf_running {
        if matches!(
            (key.code, key.modifiers),
            (Char('c'), KeyModifiers::CONTROL)
        ) {
            app.should_quit = true;
        }
        return;
    }

    // After fine-tune is done: handle merge (m) and GGUF export (g)
    if let Some(crate::finetune::FineTuneProgress::Done { adapter_path }) = &app.finetune_progress {
        match (key.code, key.modifiers) {
            (Char('m'), KeyModifiers::NONE) => {
                // Start merge: adapter into base model
                let base_dir = std::path::PathBuf::from({
                    let raw = &app.finetune_model_dir;
                    dirs::home_dir()
                        .and_then(|home| {
                            raw.strip_prefix("~/")
                                .map(|rest| home.join(rest).to_string_lossy().to_string())
                        })
                        .unwrap_or_else(|| raw.to_string())
                });
                // Derive a timestamped merge dir from the adapter dir name.
                // Put the merged model in a `merged/` subdir next to the adapter
                let output_dir = adapter_path
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."))
                    .join("merged");

                let merge_config = crate::merge::MergeConfig {
                    base_dir,
                    adapter_path: adapter_path.clone(),
                    output_dir,
                };

                app.merge_running = true;
                app.merge_progress = None;
                app.status = Status::neutral("Merging adapter…");

                let (merge_tx, mut merge_rx) = mpsc::unbounded_channel();
                crate::merge::start_merge(merge_config, merge_tx);

                let auth_tx = tx.clone();
                tokio::spawn(async move {
                    while let Some(progress) = merge_rx.recv().await {
                        let _ = auth_tx.send(AuthEvent::MergeProgress(progress));
                    }
                });
                return;
            }
            (Char(key @ ('g' | 'G')), KeyModifiers::NONE | KeyModifiers::SHIFT)
                if app.merged_model_dir.is_some() =>
            {
                // Start GGUF export from merged model
                let model_dir = app.merged_model_dir.clone().unwrap_or_default();
                // Derive GGUF filename from the merged dir name for traceability.
                // Place the GGUF in the run dir (parent of merged/).
                let run_dir = model_dir.parent().unwrap_or(&model_dir);
                let gguf_name = app
                    .current_project
                    .as_ref()
                    .map(|p| {
                        p.repo_id
                            .split('/')
                            .next_back()
                            .unwrap_or("model")
                            .to_string()
                    })
                    .unwrap_or_else(|| {
                        // Use the base model short name for traceability
                        app.finetune_model_id
                            .split('/')
                            .next_back()
                            .unwrap_or("model-finetuned")
                            .to_string()
                    });
                // `g` exports Q8_0, `G` (Shift+g) exports Q4_K_M.
                let (dtype, dtype_suffix) = if key == 'G' {
                    (crate::gguf::GgufDtype::Q4KM, "q4_k_m")
                } else {
                    (crate::gguf::GgufDtype::Q8_0, "q8_0")
                };
                let output_path = run_dir.join(format!("{gguf_name}-{dtype_suffix}.gguf"));
                let base_model_repo = app
                    .current_project
                    .as_ref()
                    .map(|p| p.base_model_id.clone())
                    .filter(|id| !id.is_empty());

                let gguf_config = crate::gguf::GgufConfig {
                    model_dir,
                    output_path,
                    dtype,
                    name: gguf_name.clone(),
                    description: None,
                    license: None,
                    base_model_repo: base_model_repo.clone(),
                    base_model_name: base_model_repo
                        .as_deref()
                        .and_then(|repo| repo.split('/').next_back())
                        .map(str::to_string),
                };

                app.gguf_running = true;
                app.gguf_progress = None;
                app.status = Status::neutral("Exporting GGUF…");

                let (gguf_tx, mut gguf_rx) = mpsc::unbounded_channel();
                crate::gguf::start_gguf_export(gguf_config, gguf_tx);

                let auth_tx = tx.clone();
                tokio::spawn(async move {
                    while let Some(progress) = gguf_rx.recv().await {
                        let _ = auth_tx.send(AuthEvent::GgufProgress(progress));
                    }
                });
                return;
            }
            (Esc, _) => {
                app.screen = Screen::ModelDetail;
                app.finetune_progress = None;
                app.merge_progress = None;
                app.gguf_progress = None;
                app.merged_model_dir = None;
                app.status = Status::neutral("Back to model.");
                return;
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
                return;
            }
            _ => return,
        }
    }

    match (key.code, key.modifiers) {
        (Tab, _) => {
            app.finetune_focus = match app.finetune_focus {
                FineTuneFocus::ModelDir => FineTuneFocus::DataPath,
                FineTuneFocus::DataPath => FineTuneFocus::Rank,
                FineTuneFocus::Rank => FineTuneFocus::Epochs,
                FineTuneFocus::Epochs => FineTuneFocus::Lr,
                FineTuneFocus::Lr => FineTuneFocus::ModelDir,
            };
        }
        (Backspace, _) => match app.finetune_focus {
            FineTuneFocus::ModelDir => {
                app.finetune_model_dir.pop();
            }
            FineTuneFocus::DataPath => {
                app.finetune_data_path.pop();
            }
            FineTuneFocus::Rank => {
                app.finetune_rank.pop();
            }
            FineTuneFocus::Epochs => {
                app.finetune_epochs.pop();
            }
            FineTuneFocus::Lr => {
                app.finetune_lr.pop();
            }
        },
        (Enter, _) => {
            let rank: usize = app.finetune_rank.parse().unwrap_or(8);
            let epochs: usize = app.finetune_epochs.parse().unwrap_or(3);
            let lr: f64 = app.finetune_lr.parse().unwrap_or(0.00001);

            // Expand ~ in paths
            let expand = |s: &str| -> String {
                dirs::home_dir()
                    .and_then(|home| {
                        s.strip_prefix("~/")
                            .map(|rest| home.join(rest).to_string_lossy().to_string())
                    })
                    .unwrap_or_else(|| s.to_string())
            };

            let model_dir = std::path::PathBuf::from(expand(&app.finetune_model_dir));
            let data_path = std::path::PathBuf::from(expand(&app.finetune_data_path));
            // Use the project's run directory if available, otherwise fall back
            // to a timestamped dir next to the model.
            let output_dir = if let Some(ref project) = app.current_project {
                match crate::project::new_run_dir(project) {
                    Ok(run_dir) => run_dir,
                    Err(e) => {
                        app.status = Status::error(format!("Failed to create run dir: {e}"));
                        return;
                    }
                }
            } else {
                let ts = run_timestamp();
                model_dir
                    .parent()
                    .unwrap_or(&model_dir)
                    .join(format!("lora-{ts}"))
            };

            let config = crate::finetune::FineTuneConfig {
                model_dir,
                data_path,
                output_dir,
                lora_rank: rank,
                lora_alpha: (rank as f32) * 2.0,
                learning_rate: lr,
                epochs,
                max_seq_len: 512,
                cancel: None,
            };

            app.finetune_running = true;
            app.finetune_progress = None;
            app.status = Status::neutral("Fine-tuning started…");

            let (ft_tx, mut ft_rx) = mpsc::unbounded_channel();
            crate::finetune::start_finetune(config, ft_tx);

            let auth_tx = tx.clone();
            tokio::spawn(async move {
                while let Some(progress) = ft_rx.recv().await {
                    let _ = auth_tx.send(AuthEvent::FineTuneProgress(progress));
                }
            });
        }
        (Esc, _) => {
            app.screen = Screen::ModelDetail;
            app.status = Status::neutral("Back to model.");
        }
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        (Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => match app.finetune_focus {
            FineTuneFocus::ModelDir => {
                app.finetune_model_dir.push(c);
            }
            FineTuneFocus::DataPath => {
                app.finetune_data_path.push(c);
            }
            FineTuneFocus::Rank => {
                app.finetune_rank.push(c);
            }
            FineTuneFocus::Epochs => {
                app.finetune_epochs.push(c);
            }
            FineTuneFocus::Lr => {
                app.finetune_lr.push(c);
            }
        },
        _ => {}
    }
}

fn handle_key_clone_repo(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use KeyCode::*;

    // While checking, only allow quit.
    if app.clone_repo_checking {
        if matches!(
            (key.code, key.modifiers),
            (Char('c'), KeyModifiers::CONTROL)
        ) {
            app.should_quit = true;
        }
        return;
    }

    // If repo is empty or not found + created → show base model picker
    let is_picking_base = matches!(
        &app.clone_repo_status,
        Some(crate::hf_clone::RepoStatus::Empty { .. })
    );

    if is_picking_base {
        match (key.code, key.modifiers) {
            (Up, _) | (Char('k'), KeyModifiers::NONE) => {
                app.clone_base_cursor = app.clone_base_cursor.saturating_sub(1);
            }
            (Down, _) | (Char('j'), KeyModifiers::NONE)
                if app.clone_base_cursor + 1 < crate::hf_clone::BASE_MODELS.len() =>
            {
                app.clone_base_cursor += 1;
            }
            (Enter, _) => {
                // User selected a base model — download it then go to fine-tune
                let base = &crate::hf_clone::BASE_MODELS[app.clone_base_cursor];
                let base_repo_id = base.repo_id.to_string();

                // Check if the base model is already downloaded locally
                let resolved = resolve_hf_cache_path(&base_repo_id);
                if !resolved.is_empty()
                    && std::path::Path::new(&resolved).join("config.json").exists()
                {
                    // Create (or load) the project workspace for this repo
                    let target_repo = app.clone_repo_id.clone();
                    match crate::project::create_project(&target_repo, &base_repo_id) {
                        Ok(mut project) => {
                            project.base_model_dir = resolved.clone();
                            let dataset_display =
                                project.dataset_path.to_string_lossy().to_string();
                            // Try to shorten the display path with ~/
                            let dataset_display = if let Some(home) = dirs::home_dir() {
                                let home_str = home.to_string_lossy();
                                if dataset_display.starts_with(home_str.as_ref()) {
                                    format!("~{}", &dataset_display[home_str.len()..])
                                } else {
                                    dataset_display
                                }
                            } else {
                                dataset_display
                            };
                            app.finetune_data_path = dataset_display;
                            app.finetune_model_id = base_repo_id;
                            app.finetune_model_dir = resolved;
                            app.current_project = Some(project);
                            app.finetune_focus = FineTuneFocus::DataPath;
                            app.finetune_running = false;
                            app.finetune_progress = None;
                            app.screen = Screen::FineTune;
                            app.status = Status::neutral("Project ready. Configure fine-tuning.");
                        }
                        Err(e) => {
                            app.status = Status::error(format!("Failed to create project: {e}"));
                        }
                    }
                    return;
                }

                // Not downloaded — trigger download via the existing HF search download flow
                let hub = crate::hf::preferred_download_hub();
                app.downloading = true;
                app.download_progress = None;
                app.status =
                    Status::neutral(format!("Downloading base model {}…", base.display_name));

                // Switch to Downloads screen to show progress
                app.screen = Screen::Downloads;

                let (dl_tx, mut dl_rx) =
                    mpsc::unbounded_channel::<crate::hf_search::DownloadEvent>();

                let model_id_for_download = base_repo_id.clone();
                tokio::spawn(async move {
                    crate::hf_search::download_model(model_id_for_download, hub, dl_tx).await;
                });

                let auth_tx = tx.clone();
                let model_id_for_event = base_repo_id;
                tokio::spawn(async move {
                    while let Some(event) = dl_rx.recv().await {
                        match event {
                            crate::hf_search::DownloadEvent::Progress(p) => {
                                let _ = auth_tx.send(AuthEvent::ModelDownloadProgress(p));
                            }
                            crate::hf_search::DownloadEvent::Complete => {
                                let _ = auth_tx.send(AuthEvent::ModelDownloadComplete(
                                    model_id_for_event.clone(),
                                ));
                                break;
                            }
                            crate::hf_search::DownloadEvent::Failed(e) => {
                                let _ = auth_tx.send(AuthEvent::ModelDownloadFailed(e));
                                break;
                            }
                        }
                    }
                });
            }
            (Esc, _) => {
                // Go back to repo name input
                app.clone_repo_status = None;
                app.clone_base_cursor = 0;
                app.status = Status::neutral("Enter a HuggingFace repo ID.");
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            _ => {}
        }
        return;
    }

    // If repo has model files, show a note and allow going back
    if matches!(
        &app.clone_repo_status,
        Some(crate::hf_clone::RepoStatus::HasModel { .. })
    ) {
        match (key.code, key.modifiers) {
            (Esc, _) => {
                app.clone_repo_status = None;
                app.status = Status::neutral("Enter a HuggingFace repo ID.");
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            _ => {}
        }
        return;
    }

    // Repo status is NotFound — allow creating it with Enter
    if matches!(
        &app.clone_repo_status,
        Some(crate::hf_clone::RepoStatus::NotFound)
    ) {
        match (key.code, key.modifiers) {
            (Enter, _) => {
                let token = HF_TOKEN.to_string();
                if token.is_empty() {
                    app.status = Status::error("No HF_TOKEN set. Add it to .env and rebuild.");
                    return;
                }
                let repo_id = app.clone_repo_id.clone();
                app.clone_repo_checking = true;
                app.status = Status::neutral("Creating repo…");

                let (clone_tx, mut clone_rx) = mpsc::unbounded_channel();
                let auth_tx = tx.clone();
                tokio::spawn(async move {
                    crate::hf_clone::start_create_repo(repo_id, token, clone_tx).await;
                });
                tokio::spawn(async move {
                    while let Some(progress) = clone_rx.recv().await {
                        let _ = auth_tx.send(AuthEvent::CloneProgress(progress));
                    }
                });
            }
            (Esc, _) => {
                app.clone_repo_status = None;
                app.status = Status::neutral("Enter a HuggingFace repo ID.");
            }
            (Char('c'), KeyModifiers::CONTROL) => {
                app.should_quit = true;
            }
            _ => {}
        }
        return;
    }

    // Default: repo name input mode
    match (key.code, key.modifiers) {
        (Enter, _) => {
            if app.clone_repo_id.trim().is_empty() {
                app.status = Status::error("Repo ID cannot be empty.");
                return;
            }
            let token = HF_TOKEN.to_string();
            let repo_id = app.clone_repo_id.clone();
            app.clone_repo_checking = true;
            app.clone_repo_status = None;
            app.status = Status::neutral(format!("Checking {}…", repo_id));

            let (clone_tx, mut clone_rx) = mpsc::unbounded_channel();
            let auth_tx = tx.clone();
            tokio::spawn(async move {
                crate::hf_clone::start_check_repo(repo_id, token, clone_tx).await;
            });
            tokio::spawn(async move {
                while let Some(progress) = clone_rx.recv().await {
                    let _ = auth_tx.send(AuthEvent::CloneProgress(progress));
                }
            });
        }
        (Backspace, _) => {
            app.clone_repo_id.pop();
        }
        (Esc, _) => {
            app.screen = Screen::Downloads;
            app.clone_repo_id.clear();
            app.clone_repo_status = None;
            app.clone_base_cursor = 0;
            app.status = Status::neutral("Back to models.");
        }
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        (Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
            // Typing clears any previous check result
            if app.clone_repo_status.is_some() {
                app.clone_repo_status = None;
            }
            app.clone_repo_id.push(c);
        }
        _ => {}
    }
}

/// Generate a compact timestamp for unique artifact naming.
///
/// Uses Unix epoch seconds for simplicity — produces values like `1750012345`
/// which are unique, monotonic, and filesystem-safe.
fn run_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!("{secs}")
}

/// Derive a per-project dataset path from a model ID.
///
/// Converts `org/model-name` → `~/.onde/datasets/org/model-name/train.jsonl`
/// so each fine-tuning project has its own dataset folder.
fn finetune_data_path_for_model(model_id: &str) -> String {
    format!("~/.onde/datasets/{}/train.jsonl", model_id)
}

fn trigger_hf_search(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let query = app.hf_search_query.trim().to_string();
    if query.is_empty() {
        return;
    }
    app.hf_search_loading = true;
    app.hf_search_results.clear();
    app.hf_search_cursor = 0;
    app.status = Status::neutral(format!("Searching for \"{query}\"…"));
    tokio::spawn(async move {
        match crate::hf_search::search_hf(&query).await {
            Ok(results) => {
                let _ = tx.send(AuthEvent::HfSearchResults(results));
            }
            Err(e) => {
                let _ = tx.send(AuthEvent::HfSearchFailed(e.to_string()));
            }
        }
    });
}

fn trigger_download(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let Some(model) = app.hf_search_results.get(app.hf_search_cursor) else {
        return;
    };
    let model_id = model.model_id.clone();
    let hub = crate::hf::preferred_download_hub();

    app.downloading = true;
    app.download_progress = None;
    app.status = Status::neutral(format!("Downloading {model_id}…"));

    let (dl_tx, mut dl_rx) = mpsc::unbounded_channel::<crate::hf_search::DownloadEvent>();

    // Task 1: run the download and send DownloadEvents.
    let model_id_clone = model_id.clone();
    tokio::spawn(async move {
        crate::hf_search::download_model(model_id_clone, hub, dl_tx).await;
    });

    // Task 2: forward DownloadEvents → AuthEvents.
    let auth_tx = tx.clone();
    tokio::spawn(async move {
        while let Some(event) = dl_rx.recv().await {
            match event {
                crate::hf_search::DownloadEvent::Progress(p) => {
                    let _ = auth_tx.send(AuthEvent::ModelDownloadProgress(p));
                }
                crate::hf_search::DownloadEvent::Complete => {
                    let _ = auth_tx.send(AuthEvent::ModelDownloadComplete(model_id.clone()));
                    break;
                }
                crate::hf_search::DownloadEvent::Failed(e) => {
                    let _ = auth_tx.send(AuthEvent::ModelDownloadFailed(e));
                    break;
                }
            }
        }
    });
}

fn trigger_load_downloads(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    if app.busy {
        return;
    }
    let token = token::load().unwrap_or_default();
    app.busy = true;
    app.status = Status::neutral("Scanning models…");
    tokio::spawn(async move {
        // Fetch the remote catalog and scan the local cache concurrently.
        let (catalog_result, local_result) = tokio::join!(
            crate::gresiq::load_models(&token),
            tokio::task::spawn_blocking(crate::hf::list_local_models),
        );

        let catalog = catalog_result.unwrap_or_default();
        let local = local_result.unwrap_or_default();
        let merged = crate::hf::merge_models(&catalog, local);

        let _ = tx.send(AuthEvent::DownloadsLoaded(merged));
    });
}

fn clamp_downloads_scroll(app: &mut App, max_visible: usize) {
    if app.downloads_cursor < app.downloads_offset {
        app.downloads_offset = app.downloads_cursor;
    } else if app.downloads_cursor >= app.downloads_offset + max_visible {
        app.downloads_offset = app.downloads_cursor + 1 - max_visible;
    }
}

fn clamp_models_scroll(app: &mut App, max_visible: usize) {
    if app.models_cursor < app.models_offset {
        app.models_offset = app.models_cursor;
    } else if app.models_cursor >= app.models_offset + max_visible {
        app.models_offset = app.models_cursor + 1 - max_visible;
    }
}

#[allow(dead_code)]
fn open_model_picker(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    if app.apps.is_empty() || app.busy {
        return;
    }
    app.assigning_for_app_index = Some(app.apps_cursor);
    app.screen = Screen::Models;
    app.models_cursor = 0;
    app.models_offset = 0;
    if !app.models_loaded {
        let token = token::load().unwrap_or_default();
        app.busy = true;
        app.status = Status::neutral("Loading models…");
        tokio::spawn(async move {
            match crate::gresiq::load_models(&token).await {
                Ok(models) => {
                    let _ = tx.send(AuthEvent::ModelsLoaded(models));
                }
                Err(e) => {
                    let _ = tx.send(AuthEvent::ModelsLoadFailed(e.to_string()));
                }
            }
        });
    } else {
        app.status = Status::neutral("Choose a model.");
    }
}

fn submit_create_app(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let name = app.new_app_name.trim().to_string();
    if name.is_empty() {
        return;
    }
    let token = token::load().unwrap_or_default();
    app.busy = true;
    app.status = Status::neutral(format!("Creating “{name}”…"));
    tokio::spawn(async move {
        match crate::gresiq::create_app(&token, &name).await {
            Ok(created) => {
                let _ = tx.send(AuthEvent::AppCreated(created));
            }
            Err(e) => {
                let _ = tx.send(AuthEvent::AppCreateFailed(e.to_string()));
            }
        }
    });
}

fn submit_assign_model(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    if app.busy {
        return;
    }
    let Some(app_index) = app.assigning_for_app_index else {
        return;
    };
    let Some(onde_app) = app.apps.get(app_index) else {
        return;
    };
    let Some(model) = app.models.get(app.models_cursor) else {
        return;
    };
    let token = token::load().unwrap_or_default();
    let onde_app_id = onde_app.id.clone();
    let model_id = model.id.clone();
    let model_name = model.name.clone().unwrap_or_else(|| model_id.clone());
    app.busy = true;
    app.status = Status::neutral(format!("Assigning {model_name}…"));
    tokio::spawn(async move {
        match crate::gresiq::assign_model(&token, &onde_app_id, &model_id).await {
            Ok(()) => {
                let _ = tx.send(AuthEvent::ModelAssigned {
                    app_index,
                    model_id,
                });
            }
            Err(e) => {
                let _ = tx.send(AuthEvent::ModelAssignFailed(e.to_string()));
            }
        }
    });
}

fn submit(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let email = app.email.trim().to_string();
    let password = app.password.clone();

    if !crate::config::is_connected() {
        app.status = Status::error(crate::config::NOT_CONNECTED);
        return;
    }

    if email.is_empty() || password.is_empty() {
        app.status = Status::error("Email and password are required.");
        return;
    }

    app.busy = true;
    app.status = match app.mode {
        Mode::Signup => Status::neutral("Creating account…"),
        Mode::Signin => Status::neutral("Signing in…"),
    };

    let mode = app.mode.clone();

    tokio::spawn(async move {
        let event = match mode {
            Mode::Signup => {
                match signup_with_client(Environment::Production, credentials(), email, password)
                    .await
                {
                    Ok(result) => AuthEvent::SignupOk(result.message),
                    Err(e) => AuthEvent::Failed(extract_error(&e)),
                }
            }
            Mode::Signin => {
                match login_with_client(
                    Environment::Production,
                    credentials(),
                    email.clone(),
                    password,
                )
                .await
                {
                    Ok(AccountStatus::Ready { access_token }) => {
                        if let Err(e) = token::save(&access_token) {
                            log::warn!("Could not persist token: {e}");
                        }
                        let profile_email = match me_with_client(
                            Environment::Production,
                            credentials(),
                            &access_token,
                        )
                        .await
                        {
                            Ok(user) => user.email,
                            Err(_) => email,
                        };
                        AuthEvent::SigninOk(Profile {
                            email: profile_email,
                        })
                    }
                    Ok(AccountStatus::Incomplete { .. }) => AuthEvent::Failed(
                        "Check your email first — we sent a confirmation link when you signed up."
                            .into(),
                    ),
                    Ok(AccountStatus::NotFound) => {
                        AuthEvent::Failed("That email isn’t in our system.".into())
                    }
                    Err(e) => AuthEvent::Failed(extract_error(&e)),
                }
            }
        };
        let _ = tx.send(event);
    });
}

fn sign_out(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let saved_token = token::load();
    app.busy = true;
    app.status = Status::neutral("Signing out…");

    tokio::spawn(async move {
        if let Some(t) = saved_token {
            let _ = logout_with_client(Environment::Production, credentials(), t).await;
        }
        let _ = tx.send(AuthEvent::SignedOut);
    });
}

fn extract_error(e: &ErrorResponse) -> String {
    match e {
        ErrorResponse::Error { message, .. } => message.clone(),
    }
}

// ---------------------------------------------------------------------------
// Inference model picker
// ---------------------------------------------------------------------------

fn build_inference_entries() -> Vec<InferenceModelEntry> {
    let local = crate::hf::list_local_models();

    onde::inference::models::SUPPORTED_MODEL_INFO
        .iter()
        .map(|info| {
            let local_match = local.iter().find(|m| m.model_id == info.id);
            InferenceModelEntry {
                model_id: info.id.to_string(),
                display_name: info.name.to_string(),
                org: info.org.to_string(),
                description: info.description.to_string(),
                expected_size_bytes: info.expected_size_bytes,
                downloaded: local_match.is_some(),
                cache_source: local_match.map(|m| m.source.clone()),
            }
        })
        .collect()
}

fn open_inference_picker(app: &mut App) {
    if app.busy {
        return;
    }
    app.assigning_for_app_index = Some(app.apps_cursor);
    app.inference_models = build_inference_entries();
    app.inference_cursor = 0;
    app.inference_offset = 0;
    app.screen = Screen::InferenceModels;
    app.status = Status::neutral("Pick an Onde inference model.");
}

fn open_current_model_detail(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let Some(onde_app) = app.apps.get(app.apps_cursor) else {
        return;
    };

    let active_model = onde_app.active_model.clone();
    let current_model_id = onde_app.current_model_id.clone();

    // If downloads aren't loaded yet, load them first and defer navigation
    if !app.downloads_loaded {
        app.pending_model_detail = true;
        trigger_load_downloads(app, tx);
        return;
    }

    navigate_to_model_detail(app, active_model.as_deref(), current_model_id.as_deref());
}

fn navigate_to_model_detail(
    app: &mut App,
    active_model: Option<&str>,
    current_model_id: Option<&str>,
) {
    // Try to find the model in downloads
    let found_index = app.downloads.iter().position(|d| {
        // Match by catalog model ID
        if let Some(mid) = current_model_id
            && let Some(ref cm) = d.catalog_model
            && cm.id == mid
        {
            return true;
        }
        // Match by display name
        if let Some(name) = active_model
            && d.display_name == name
        {
            return true;
        }
        false
    });

    if let Some(idx) = found_index {
        app.downloads_cursor = idx;
        // Scan adapters
        if let Some(model) = app.downloads.get(idx) {
            let resolved = resolve_hf_cache_path(&model.model_id);
            app.adapter_list = scan_adapters(&resolved);
            app.adapter_cursor = 0;
        }
        app.screen = Screen::ModelDetail;
        if app.adapter_list.is_empty() {
            app.status = Status::neutral("Model details.");
        } else {
            app.status = Status::success(format!(
                "{} adapter{} found.",
                app.adapter_list.len(),
                if app.adapter_list.len() == 1 { "" } else { "s" }
            ));
        }
    } else {
        app.status = Status::error("Model not found locally. Press m to pick a model.");
    }
}

fn handle_key_inference_models(
    app: &mut App,
    key: crossterm::event::KeyEvent,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    use crossterm::event::KeyCode::*;
    match (key.code, key.modifiers) {
        (Up, _) | (Char('k'), KeyModifiers::NONE) => {
            app.inference_cursor = app.inference_cursor.saturating_sub(1);
            clamp_inference_scroll(app, MAX_VISIBLE);
        }
        (Down, _) | (Char('j'), KeyModifiers::NONE) => {
            if app.inference_cursor + 1 < app.inference_models.len() {
                app.inference_cursor += 1;
            }
            clamp_inference_scroll(app, MAX_VISIBLE);
        }
        (Enter, _) => {
            if let Some(entry) = app.inference_models.get(app.inference_cursor).cloned() {
                if entry.downloaded {
                    assign_inference_model(app, &entry, tx.clone());
                } else {
                    trigger_inference_download(app, tx);
                }
            }
        }
        (Esc, _) => {
            app.screen = Screen::AppDetail;
            app.assigning_for_app_index = None;
            app.status = Status::neutral("Back to app.");
        }
        (Char('c'), KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        _ => {}
    }
}

fn assign_inference_model(
    app: &mut App,
    entry: &InferenceModelEntry,
    tx: mpsc::UnboundedSender<AuthEvent>,
) {
    let Some(app_index) = app.assigning_for_app_index else {
        // No app selected — just go back
        app.screen = Screen::AppDetail;
        app.status = Status::success(format!("{} is ready.", entry.display_name));
        return;
    };
    let Some(onde_app) = app.apps.get(app_index) else {
        return;
    };

    let token = token::load().unwrap_or_default();
    let onde_app_id = onde_app.id.clone();
    let display_name = entry.display_name.clone();

    // Try to find the matching model in the remote catalog to get its API ID
    if let Some(remote_model) = app.models.iter().find(|m| {
        m.hf_repo_id.as_deref() == Some(entry.model_id.as_str())
            || m.name.as_deref() == Some(entry.display_name.as_str())
    }) {
        let api_model_id = remote_model.id.clone();
        app.busy = true;
        app.status = Status::neutral(format!("Assigning {display_name}…"));
        tokio::spawn(async move {
            match crate::gresiq::assign_model(&token, &onde_app_id, &api_model_id).await {
                Ok(()) => {
                    let _ = tx.send(AuthEvent::ModelAssigned {
                        app_index,
                        model_id: api_model_id,
                    });
                }
                Err(e) => {
                    let _ = tx.send(AuthEvent::ModelAssignFailed(e.to_string()));
                }
            }
        });
    } else {
        // Remote models not loaded yet — just update the local state
        if let Some(onde_app) = app.apps.get_mut(app_index) {
            onde_app.active_model = Some(display_name.clone());
        }
        app.screen = Screen::AppDetail;
        app.assigning_for_app_index = None;
        app.status = Status::success(format!("{display_name} selected."));
    }
}

fn clamp_inference_scroll(app: &mut App, max_visible: usize) {
    if app.inference_cursor < app.inference_offset {
        app.inference_offset = app.inference_cursor;
    } else if app.inference_cursor >= app.inference_offset + max_visible {
        app.inference_offset = app.inference_cursor + 1 - max_visible;
    }
}

fn trigger_inference_download(app: &mut App, tx: mpsc::UnboundedSender<AuthEvent>) {
    let Some(entry) = app.inference_models.get(app.inference_cursor) else {
        return;
    };
    if app.downloading {
        app.status = Status::error("A download is already in progress.");
        return;
    }
    let model_id = entry.model_id.clone();
    let hub = crate::hf::preferred_download_hub();

    app.downloading = true;
    app.download_progress = None;
    app.status = Status::neutral(format!("Downloading {}…", entry.display_name));

    let (dl_tx, mut dl_rx) = mpsc::unbounded_channel::<crate::hf_search::DownloadEvent>();

    let model_id_clone = model_id.clone();
    tokio::spawn(async move {
        crate::hf_search::download_model(model_id_clone, hub, dl_tx).await;
    });

    let auth_tx = tx.clone();
    tokio::spawn(async move {
        while let Some(event) = dl_rx.recv().await {
            match event {
                crate::hf_search::DownloadEvent::Progress(p) => {
                    let _ = auth_tx.send(AuthEvent::ModelDownloadProgress(p));
                }
                crate::hf_search::DownloadEvent::Complete => {
                    let _ =
                        auth_tx.send(AuthEvent::InferenceModelDownloadComplete(model_id.clone()));
                    break;
                }
                crate::hf_search::DownloadEvent::Failed(e) => {
                    let _ = auth_tx.send(AuthEvent::ModelDownloadFailed(e));
                    break;
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_derive_base_model_meta_known_qwen3() {
        let (name, family, parameter_class) =
            derive_base_model_meta(Some("bartowski/Qwen_Qwen3-4B-GGUF"));
        assert_eq!(family, "qwen3");
        assert_eq!(parameter_class, "4B");
        assert!(!name.is_empty());
    }

    #[test]
    fn test_derive_base_model_meta_known_qwen25_coder() {
        let (_, family, parameter_class) =
            derive_base_model_meta(Some("bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF"));
        assert_eq!(family, "qwen2.5-coder");
        assert_eq!(parameter_class, "1.5B");
    }

    #[test]
    fn test_derive_base_model_meta_unknown_falls_back() {
        let (name, family, parameter_class) = derive_base_model_meta(Some("someone/mystery-model"));
        assert_eq!(family, "custom");
        assert_eq!(parameter_class, "unknown");
        assert_eq!(name, "mystery-model");
    }

    #[test]
    fn test_derive_base_model_meta_none() {
        let (name, family, parameter_class) = derive_base_model_meta(None);
        assert_eq!(family, "custom");
        assert_eq!(parameter_class, "unknown");
        assert_eq!(name, "Custom model");
    }

    #[test]
    fn test_derive_base_model_meta_larger_size_not_shadowed_by_shorter_substring() {
        // "13B" contains the substring "3B" -- this must resolve to "13B",
        // not "3B".
        let (_, _, parameter_class) = derive_base_model_meta(Some("someone/Mystery-13B-GGUF"));
        assert_eq!(parameter_class, "13B");
    }

    #[test]
    fn test_derive_base_model_meta_qwen3_small_sizes() {
        let (_, family, parameter_class) = derive_base_model_meta(Some("Qwen/Qwen3-0.6B"));
        assert_eq!(family, "qwen3");
        assert_eq!(parameter_class, "0.6B");
        let (_, _, parameter_class) = derive_base_model_meta(Some("Qwen/Qwen3-8B"));
        assert_eq!(parameter_class, "8B");
    }

    #[test]
    fn test_derive_base_model_meta_decimal_size_not_matched_as_integer_tail() {
        // "1.7B" contains the substring "7B" -- this must resolve to "1.7B",
        // not "7B".
        let (_, _, parameter_class) = derive_base_model_meta(Some("Qwen/Qwen3-1.7B"));
        assert_eq!(parameter_class, "1.7B");
        // "2.7B" isn't a known size; its "7B" tail must not match either.
        let (_, _, parameter_class) = derive_base_model_meta(Some("someone/Mystery-2.7B-GGUF"));
        assert_eq!(parameter_class, "unknown");
    }

    #[test]
    fn test_derive_base_model_meta_size_not_matched_mid_word() {
        // "3B" is a substring of both "3BETA" (trailing letter) and "3B2"
        // (trailing digit) -- neither should resolve to "3B".
        let (_, _, beta) = derive_base_model_meta(Some("someone/Mystery-3BETA-GGUF"));
        assert_eq!(beta, "unknown");
        let (_, _, versioned) = derive_base_model_meta(Some("someone/Mystery-3B2-GGUF"));
        assert_eq!(versioned, "unknown");
    }
}
