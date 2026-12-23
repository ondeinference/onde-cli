//! Apps and models, through the Onde console. Callers only need to pass the
//! user's session token; the console holds the GresIQ key.

use {
    crate::account::{Api, accept_session, send, unexpected},
    reqwest::{Method, RequestBuilder},
    serde::de::DeserializeOwned,
    serde_json::{Value, json},
    smbcloud_gresiq_sdk::{CreateModelParams, OndeApp, OndeModel},
};

async fn call<T: DeserializeOwned>(request: RequestBuilder) -> anyhow::Result<T> {
    let (status, body) = send(request).await?;
    let body = accept_session((status, body))?;
    Ok(serde_json::from_value(body).map_err(|_| unexpected(status))?)
}

impl Api {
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
