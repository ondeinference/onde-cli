//! The Onde Cloud console: organizations, the apps in them, and moving an app
//! from one to another. Wraps `onde_cloud_sdk` with the stored access token.

use {
    onde_cloud_sdk::{OndeConsole, OndeError, StaticToken},
    std::{sync::Arc, time::Duration},
};

pub use onde_cloud_sdk::types::{AppSummary, Org};

const CONSOLE_URL: &str = "https://cloud.ondeinference.com";

fn console(token: &str, org_id: Option<&str>) -> anyhow::Result<OndeConsole> {
    let base_url = std::env::var("ONDE_CONSOLE_URL").unwrap_or_else(|_| CONSOLE_URL.to_string());
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?;
    Ok(OndeConsole::new(
        http,
        base_url,
        org_id.map(str::to_string),
        Arc::new(StaticToken(token.to_string())),
    ))
}

fn explain(error: OndeError) -> anyhow::Error {
    anyhow::anyhow!(match error {
        OndeError::Unauthorized => "Your session has expired. Sign in again.".to_string(),
        OndeError::NotFound => "Not found. Check that the app is in that organization and \
                                that you belong to both organizations."
            .to_string(),
        OndeError::Failed { status: Some(403) } => {
            "You need to be an owner or admin of both organizations.".to_string()
        }
        OndeError::Failed { status: Some(409) } => {
            "The destination organization is suspended, or the app has already moved.".to_string()
        }
        other => format!("The Onde console request {other}."),
    })
}

/// Whether this role can move apps into and out of the organization.
pub fn can_manage(org: &Org) -> bool {
    matches!(org.role.as_str(), "owner" | "admin")
}

/// The organizations the signed-in account belongs to.
pub async fn list_orgs(token: &str) -> anyhow::Result<Vec<Org>> {
    console(token, None)?.list_orgs().await.map_err(explain)
}

/// The apps in one organization.
pub async fn list_org_apps(token: &str, org_id: &str) -> anyhow::Result<Vec<AppSummary>> {
    console(token, Some(org_id))?
        .list_apps()
        .await
        .map_err(explain)
}

/// Move an app between two organizations the account manages.
pub async fn move_app(
    token: &str,
    app_id: &str,
    from_org_id: &str,
    to_org_id: &str,
) -> anyhow::Result<()> {
    console(token, Some(from_org_id))?
        .move_app(app_id, to_org_id)
        .await
        .map_err(explain)
}

/// Where an app is now, and where it could go.
#[derive(Debug, Clone)]
pub struct MoveOptions {
    pub from: Org,
    pub targets: Vec<Org>,
}

/// Find the organization that holds `app_id` and list the others the account
/// can move it to. The app list from GresIQ does not say which organization an
/// app is in, so this asks each managed organization for its apps.
pub async fn move_options(token: &str, app_id: &str) -> anyhow::Result<MoveOptions> {
    let managed: Vec<Org> = list_orgs(token)
        .await?
        .into_iter()
        .filter(can_manage)
        .collect();
    for (index, org) in managed.iter().enumerate() {
        let apps = list_org_apps(token, &org.id).await?;
        if apps.iter().any(|app| app.id == app_id) {
            let mut targets = managed.clone();
            let from = targets.remove(index);
            if targets.is_empty() {
                anyhow::bail!("There is no other organization you can move this app to.");
            }
            return Ok(MoveOptions { from, targets });
        }
    }
    anyhow::bail!(
        "This app is not in an organization you manage. An app that has never made a \
         cloud request is not in one yet."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn org(role: &str) -> Org {
        Org {
            id: "1".to_string(),
            name: "Team".to_string(),
            kind: "team".to_string(),
            role: role.to_string(),
        }
    }

    #[test]
    fn only_owners_and_admins_manage_an_org() {
        assert!(can_manage(&org("owner")));
        assert!(can_manage(&org("admin")));
        assert!(!can_manage(&org("member")));
    }

    #[test]
    fn a_refusal_says_what_to_do() {
        let message = explain(OndeError::Failed { status: Some(403) }).to_string();
        assert!(message.contains("owner or admin of both"));
    }
}
