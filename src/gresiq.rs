//! Apps and models, through the Onde console. Callers only need to pass the
//! user's session token; the console holds the GresIQ key.

use {
    crate::account::{Api, accept_session, send, unexpected},
    reqwest::{Method, RequestBuilder},
    serde::{Serialize, de::DeserializeOwned},
    serde_json::{Value, json},
    smbcloud_gresiq_sdk::{CreateModelParams, OndeApp, OndeModel},
};

async fn call<T: DeserializeOwned>(request: RequestBuilder) -> anyhow::Result<T> {
    let (status, body) = send(request).await?;
    let body = accept_session((status, body))?;
    Ok(serde_json::from_value(body).map_err(|_| unexpected(status))?)
}

/// A catalog entry to register. What is left unset is not sent, so the server
/// applies its own default: Hugging Face, and private to the account.
#[derive(Debug, Serialize)]
pub struct NewModel<'a> {
    pub hf_repo_id: &'a str,
    pub name: &'a str,
    pub org: &'a str,
    pub family: &'a str,
    pub parameter_class: &'a str,
    pub format: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gguf_file: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approx_size_bytes: Option<i64>,
    /// The Hub that serves the files, when it isn't Hugging Face.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hub: Option<&'a str>,
    /// Anyone can download the files, so an app needs no secret to use them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub public: Option<bool>,
}

/// One exact file of a model, which an app can be pinned to.
#[derive(Debug, Serialize)]
pub struct ModelVersion<'a> {
    /// The 40-character commit.
    pub revision: &'a str,
    pub gguf_file: &'a str,
    pub sha256: &'a str,
    pub size_bytes: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<&'a Value>,
}

impl Api {
    /// The catalog as the server sends it, with fields `OndeModel` doesn't have.
    async fn load_catalog(&self, token: &str) -> anyhow::Result<Value> {
        let mut body: Value = call(self.authed(Method::GET, &["gresiq", "models"], token)).await?;
        Ok(body["models"].take())
    }

    async fn register_model(&self, token: &str, model: &NewModel<'_>) -> anyhow::Result<Value> {
        let body = json!({ "gresiq_model": model });
        call(
            self.authed(Method::POST, &["gresiq", "models"], token)
                .json(&body),
        )
        .await
    }

    async fn list_versions(&self, token: &str, model_id: &str) -> anyhow::Result<Value> {
        let path = ["gresiq", "models", model_id, "versions"];
        call(self.authed(Method::GET, &path, token)).await
    }

    async fn add_version(
        &self,
        token: &str,
        model_id: &str,
        version: &ModelVersion<'_>,
    ) -> anyhow::Result<Value> {
        let path = ["gresiq", "models", model_id, "versions"];
        let body = json!({ "gresiq_version": version });
        call(self.authed(Method::POST, &path, token).json(&body)).await
    }

    /// Assign a model, at one version of it if named. The answer says what the
    /// app ran before, so the change can be undone.
    async fn assign_version(
        &self,
        token: &str,
        onde_app_id: &str,
        model_id: &str,
        version_id: Option<&str>,
    ) -> anyhow::Result<Value> {
        let path = ["gresiq", "apps", onde_app_id, "model"];
        let mut body = json!({ "model_id": model_id });
        if let Some(version_id) = version_id {
            body["version_id"] = version_id.into();
        }
        call(self.authed(Method::PATCH, &path, token).json(&body)).await
    }

    async fn load_apps(&self, token: &str) -> anyhow::Result<Vec<OndeApp>> {
        call(self.authed(Method::GET, &["gresiq", "apps"], token)).await
    }

    async fn create_app(&self, token: &str, name: &str) -> anyhow::Result<OndeApp> {
        let body = json!({ "gresiq_app": { "name": name } });
        call(
            self.authed(Method::POST, &["gresiq", "apps"], token)
                .json(&body),
        )
        .await
    }

    async fn load_models(&self, token: &str) -> anyhow::Result<Vec<OndeModel>> {
        let mut body: Value = call(self.authed(Method::GET, &["gresiq", "models"], token)).await?;
        Ok(serde_json::from_value(body["models"].take())?)
    }

    async fn create_model(
        &self,
        token: &str,
        params: CreateModelParams<'_>,
    ) -> anyhow::Result<OndeModel> {
        let body = json!({ "gresiq_model": params });
        call(
            self.authed(Method::POST, &["gresiq", "models"], token)
                .json(&body),
        )
        .await
    }

    async fn assign_model(
        &self,
        token: &str,
        onde_app_id: &str,
        model_id: &str,
    ) -> anyhow::Result<()> {
        let path = ["gresiq", "apps", onde_app_id, "model"];
        let request = self
            .authed(Method::PATCH, &path, token)
            .json(&json!({ "model_id": model_id }));
        accept_session(send(request).await?)?;
        Ok(())
    }

    async fn rename_app(
        &self,
        token: &str,
        onde_app_id: &str,
        new_name: &str,
    ) -> anyhow::Result<OndeApp> {
        let path = ["gresiq", "apps", onde_app_id];
        let body = json!({ "gresiq_app": { "name": new_name } });
        call(self.authed(Method::PATCH, &path, token).json(&body)).await
    }
}

pub async fn load_apps(token: &str) -> anyhow::Result<Vec<OndeApp>> {
    Api::from_env()?.load_apps(token).await
}

pub async fn create_app(token: &str, name: &str) -> anyhow::Result<OndeApp> {
    Api::from_env()?.create_app(token, name).await
}

pub async fn load_models(token: &str) -> anyhow::Result<Vec<OndeModel>> {
    Api::from_env()?.load_models(token).await
}

/// Registers a fine-tuned model (just uploaded to Hugging Face) into the
/// catalog, private to this account, so it can then be assigned to an app.
#[allow(clippy::too_many_arguments)]
pub async fn create_model(
    token: &str,
    hf_repo_id: &str,
    name: &str,
    family: &str,
    parameter_class: &str,
    gguf_file: Option<&str>,
    approx_size_bytes: Option<i64>,
) -> anyhow::Result<OndeModel> {
    let params = CreateModelParams {
        hf_repo_id,
        name,
        org: "Custom",
        family,
        parameter_class,
        format: "gguf",
        gguf_file,
        modality: Some("text"),
        description: Some("Fine-tuned with onde-cli."),
        approx_size_bytes,
    };
    Api::from_env()?.create_model(token, params).await
}

pub async fn assign_model(token: &str, onde_app_id: &str, model_id: &str) -> anyhow::Result<()> {
    Api::from_env()?
        .assign_model(token, onde_app_id, model_id)
        .await
}

pub async fn load_catalog(token: &str) -> anyhow::Result<Value> {
    Api::from_env()?.load_catalog(token).await
}

pub async fn register_model(token: &str, model: &NewModel<'_>) -> anyhow::Result<Value> {
    Api::from_env()?.register_model(token, model).await
}

pub async fn list_versions(token: &str, model_id: &str) -> anyhow::Result<Value> {
    Api::from_env()?.list_versions(token, model_id).await
}

pub async fn add_version(
    token: &str,
    model_id: &str,
    version: &ModelVersion<'_>,
) -> anyhow::Result<Value> {
    Api::from_env()?.add_version(token, model_id, version).await
}

pub async fn assign_version(
    token: &str,
    onde_app_id: &str,
    model_id: &str,
    version_id: Option<&str>,
) -> anyhow::Result<Value> {
    Api::from_env()?
        .assign_version(token, onde_app_id, model_id, version_id)
        .await
}

pub async fn rename_app(token: &str, onde_app_id: &str, new_name: &str) -> anyhow::Result<OndeApp> {
    Api::from_env()?
        .rename_app(token, onde_app_id, new_name)
        .await
}

#[cfg(test)]
mod tests {
    use {super::*, crate::account::mock};

    const APP: &str = r#"{"id":"a1","name":"Demo","status":"active","app_secret":"s","current_model_id":null,"active_model":null,"created_at":"2026-01-01T00:00:00Z","updated_at":"2026-01-01T00:00:00Z"}"#;

    fn body(sent: &mock::Sent) -> Value {
        serde_json::from_str(&sent.body).unwrap()
    }

    #[tokio::test]
    async fn lists_apps_with_the_session() {
        let (api, sent) = mock::serve(200, &format!("[{APP}]"));
        assert_eq!(api.load_apps("tok").await.unwrap()[0].name, "Demo");
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "GET /api/gresiq/apps");
        assert!(
            sent.headers
                .contains(&"authorization: bearer tok".to_string())
        );
    }

    #[tokio::test]
    async fn creates_and_renames_an_app() {
        let (api, sent) = mock::serve(201, APP);
        api.create_app("t", "Demo").await.unwrap();
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "POST /api/gresiq/apps");
        assert_eq!(body(&sent), json!({"gresiq_app": {"name": "Demo"}}));

        let (api, sent) = mock::serve(200, APP);
        api.rename_app("t", "a1", "New").await.unwrap();
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "PATCH /api/gresiq/apps/a1");
        assert_eq!(body(&sent), json!({"gresiq_app": {"name": "New"}}));
    }

    #[tokio::test]
    async fn assigns_a_model_and_escapes_the_app_id() {
        let (api, sent) = mock::serve(200, "{}");
        api.assign_model("t", "../x?y", "m1").await.unwrap();
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "PATCH /api/gresiq/apps/..%2Fx%3Fy/model");
        assert_eq!(body(&sent), json!({"model_id": "m1"}));
    }

    #[tokio::test]
    async fn reads_and_registers_models() {
        let (api, sent) = mock::serve(200, r#"{"models":[]}"#);
        assert!(api.load_models("t").await.unwrap().is_empty());
        assert_eq!(sent.recv().unwrap().line, "GET /api/gresiq/models");

        let (api, sent) = mock::serve(422, r#"{"error":"Name is taken"}"#);
        let params = CreateModelParams {
            hf_repo_id: "me/model",
            name: "Mine",
            org: "Custom",
            family: "qwen2",
            parameter_class: "1.7B",
            format: "gguf",
            gguf_file: None,
            modality: Some("text"),
            description: None,
            approx_size_bytes: None,
        };
        let error = api.create_model("t", params).await.unwrap_err();
        assert_eq!(error.to_string(), "Name is taken");
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "POST /api/gresiq/models");
        assert_eq!(body(&sent)["gresiq_model"]["hf_repo_id"], "me/model");
    }

    #[tokio::test]
    async fn registers_on_another_hub_and_sends_nothing_unset() {
        let (api, sent) = mock::serve(201, r#"{"id":"m1"}"#);
        let mut model = NewModel {
            hf_repo_id: "me/model",
            name: "Mine",
            org: "Custom",
            family: "qwen3",
            parameter_class: "0.6B",
            format: "gguf",
            gguf_file: None,
            approx_size_bytes: None,
            hub: None,
            public: None,
        };
        api.register_model("t", &model).await.unwrap();
        let sent_body = body(&sent.recv().unwrap());
        assert!(sent_body["gresiq_model"].get("hub").is_none());
        assert!(sent_body["gresiq_model"].get("public").is_none());

        let (api, sent) = mock::serve(201, r#"{"id":"m1"}"#);
        model.hub = Some("https://hub.example.com");
        model.public = Some(true);
        api.register_model("t", &model).await.unwrap();
        let sent_body = body(&sent.recv().unwrap());
        assert_eq!(sent_body["gresiq_model"]["hub"], "https://hub.example.com");
        assert_eq!(sent_body["gresiq_model"]["public"], true);
    }

    #[tokio::test]
    async fn adds_a_version_and_pins_an_app_to_it() {
        let (api, sent) = mock::serve(201, r#"{"id":"v1"}"#);
        let version = ModelVersion {
            revision: "abc",
            gguf_file: "model.gguf",
            sha256: "def",
            size_bytes: 7,
            evaluation: None,
        };
        assert_eq!(
            api.add_version("t", "m1", &version).await.unwrap()["id"],
            "v1"
        );
        let sent = sent.recv().unwrap();
        assert_eq!(sent.line, "POST /api/gresiq/models/m1/versions");
        assert_eq!(
            body(&sent),
            json!({"gresiq_version": {"revision": "abc", "gguf_file": "model.gguf",
                                      "sha256": "def", "size_bytes": 7}})
        );

        let (api, sent) = mock::serve(200, r#"{"previous":null}"#);
        api.assign_version("t", "a1", "m1", Some("v1"))
            .await
            .unwrap();
        assert_eq!(
            body(&sent.recv().unwrap()),
            json!({"model_id": "m1", "version_id": "v1"})
        );
    }

    #[tokio::test]
    async fn explains_an_ended_session_a_missing_app_and_no_network() {
        let (api, _) = mock::serve(401, "{}");
        let error = api.load_apps("t").await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "Your session has expired. Sign in again."
        );

        let (api, _) = mock::serve(404, r#"{"error":"Not found"}"#);
        let error = api.assign_model("t", "a1", "m1").await.unwrap_err();
        assert_eq!(error.to_string(), "Not found");

        let error = mock::offline().load_models("t").await.unwrap_err();
        assert!(error.to_string().starts_with("Couldn't reach Onde."));
    }
}
