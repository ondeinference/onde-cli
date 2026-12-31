//! Training and evaluation as background jobs, over a local project.
//!
//! A project is the folder the terminal UI makes: `~/.onde/projects/{owner}/{name}/`
//! with `dataset/train.jsonl`, `runs/` and, for evaluation,
//! `eval/eval_inputs.json` and optionally `eval/scoring.json`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;

use crate::eval::{EvalDir, GenerateProgress, GenerateSpec, Sampling};
use crate::gguf::GgufDtype;
use crate::jobs::{Jobs, Reporter, State};
use crate::pipeline::{GgufMeta, RunProgress, RunSpec, validate_run_name};
use crate::project::{OndeProject, load_project};

/// The kinds of job that load a model into memory.
pub const KINDS: [&str; 2] = ["train", "eval"];

/// A training run, as it is stored with the job.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainRequest {
    /// `owner/name` of a local project.
    pub project: String,
    /// The run's name, and its folder under `runs/`.
    pub name: String,
    /// JSONL of `{"text": …}`; the project's `dataset/train.jsonl` by default.
    pub data: Option<PathBuf>,
    pub epochs: Option<usize>,
    pub learning_rate: Option<f64>,
    pub lora_rank: Option<usize>,
    /// `q4_k_m` (default), `q8_0` or `f16`.
    pub dtype: Option<String>,
}

/// An evaluation of one GGUF, as it is stored with the job.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRequest {
    pub project: String,
    pub gguf: PathBuf,
    /// What the replies are saved as; the file's name by default.
    pub label: Option<String>,
    /// Replies per question.
    pub samples: Option<usize>,
}

/// One model at a time: two would fight for the same memory.
fn refuse_if_busy(jobs: &Jobs, own_id: Option<&str>) -> Result<()> {
    let busy = jobs.list().into_iter().find(|job| {
        job.state == State::Running
            && KINDS.contains(&job.kind.as_str())
            && Some(job.id.as_str()) != own_id
    });
    if let Some(job) = busy {
        anyhow::bail!(
            "Job `{}` is using the machine. Wait for it or cancel it.",
            job.id
        );
    }
    Ok(())
}

fn project(id: &str) -> Result<OndeProject> {
    // The id becomes a path under the projects folder.
    anyhow::ensure!(
        crate::publish::is_owner_name(id),
        "`project` must look like owner/name."
    );
    load_project(id)
}

fn dtype(name: Option<&str>) -> Result<GgufDtype> {
    match name.unwrap_or("q4_k_m") {
        "q4_k_m" => Ok(GgufDtype::Q4KM),
        "q8_0" => Ok(GgufDtype::Q8_0),
        "f16" => Ok(GgufDtype::F16),
        other => anyhow::bail!("`dtype` must be q4_k_m, q8_0 or f16, not `{other}`."),
    }
}

/// The job runs on its own, so a relative path would mean nothing to it.
fn check_data(path: &Path) -> Result<()> {
    anyhow::ensure!(
        path.is_absolute(),
        "`data` must be a full path, not {}.",
        path.display()
    );
    anyhow::ensure!(path.is_file(), "No training data at {}.", path.display());
    Ok(())
}

/// The full run a request stands for, with the terminal UI's defaults.
fn run_spec(request: &TrainRequest, project: &OndeProject) -> Result<RunSpec> {
    validate_run_name(&request.name)?;
    anyhow::ensure!(
        !project.runs_dir.join(&request.name).exists(),
        "Run `{}` already exists; pick another name.",
        request.name
    );
    let data_path = request
        .data
        .clone()
        .unwrap_or_else(|| project.dataset_path.clone());
    check_data(&data_path)?;
    let base_dir = crate::models::base_model_dir(&project.base_model_id).with_context(|| {
        format!(
            "{} is not downloaded. Download it in `onde --tui`.",
            project.base_model_id
        )
    })?;
    let rank = request.lora_rank.unwrap_or(8);
    let epochs = request.epochs.unwrap_or(3);
    let learning_rate = request.learning_rate.unwrap_or(1e-4);
    anyhow::ensure!(
        rank > 0 && epochs > 0,
        "`lora_rank` and `epochs` start at 1."
    );
    anyhow::ensure!(
        learning_rate.is_finite() && learning_rate >= 0.0,
        "`learning_rate` can't be negative."
    );
    Ok(RunSpec {
        name: request.name.clone(),
        base_dir,
        data_path,
        lora_rank: rank,
        lora_alpha: rank as f32 * 2.0,
        learning_rate,
        epochs,
        max_seq_len: 512,
        dtype: dtype(request.dtype.as_deref())?,
        gguf: GgufMeta {
            name: request.name.clone(),
            base_model_repo: Some(project.base_model_id.clone()),
            ..GgufMeta::default()
        },
        export: true,
        keep_merged: false,
    })
}

pub fn check_train(request: &TrainRequest, jobs: &Jobs) -> Result<()> {
    run_spec(request, &project(&request.project)?)?;
    refuse_if_busy(jobs, None)
}

pub async fn train(request: TrainRequest, reporter: Reporter) -> Result<Value> {
    // A run stops between steps and records that it did.
    reporter.stops_itself();
    let project = project(&request.project)?;
    let spec = run_spec(&request, &project)?;
    let (tx, mut rx) = unbounded_channel();
    crate::pipeline::start_run(spec, &project, Some(reporter.cancel.clone()), tx);
    while let Some(event) = rx.recv().await {
        match event {
            RunProgress::Phase { label } => reporter.progress(label),
            RunProgress::Training {
                epoch,
                total_epochs,
                step,
                total_steps,
                loss,
            } => reporter.progress(format!(
                "Epoch {epoch}/{total_epochs}, step {step}/{total_steps}, loss {loss:.4}"
            )),
            RunProgress::Merge { layer, total } => {
                reporter.progress(format!("Merging {layer}/{total}"))
            }
            RunProgress::Export { index, total } => {
                reporter.progress(format!("Exporting {index}/{total}"))
            }
            RunProgress::Done(record) => {
                return Ok(json!({
                    "run": record.name,
                    "gguf": record.gguf_path,
                    "size_bytes": record.gguf_size,
                    "final_loss": record.final_loss(),
                    "steps": record.steps,
                    "skipped_steps": record.skipped,
                    "backend": record.backend,
                }));
            }
            RunProgress::Failed { message } => anyhow::bail!(message),
            RunProgress::Cancelled => anyhow::bail!("Cancelled."),
            _ => {}
        }
    }
    anyhow::bail!("The training thread ended without a result.")
}

fn label(request: &EvalRequest) -> Result<String> {
    let label = match &request.label {
        Some(label) => label.clone(),
        None => request
            .gguf
            .file_stem()
            .and_then(|name| name.to_str())
            .context("The file has no name.")?
            .to_string(),
    };
    // Same rules as a run name: it becomes a file name.
    validate_run_name(&label)?;
    Ok(label)
}

fn generate_spec(request: &EvalRequest) -> Result<(GenerateSpec, EvalDir)> {
    let dir = EvalDir::new(&project(&request.project)?.project_dir);
    anyhow::ensure!(
        request.gguf.is_absolute() && request.gguf.is_file(),
        "`gguf` must be the full path of a file: {}",
        request.gguf.display()
    );
    let samples = request.samples.unwrap_or(3);
    anyhow::ensure!((1..=20).contains(&samples), "`samples` is 1 to 20.");
    let spec = GenerateSpec {
        gguf: request.gguf.clone(),
        items: crate::eval::load_items(&dir.inputs())?,
        samples,
        sampling: Sampling::default(),
        output: dir.result(&label(request)?),
    };
    Ok((spec, dir))
}

pub fn check_eval(request: &EvalRequest, jobs: &Jobs) -> Result<()> {
    let (_, dir) = generate_spec(request)?;
    crate::eval::load_rules(&dir.rules())?;
    refuse_if_busy(jobs, None)
}

pub async fn evaluate(request: EvalRequest, reporter: Reporter) -> Result<Value> {
    reporter.stops_itself();
    let (spec, dir) = generate_spec(&request)?;
    let rules = crate::eval::load_rules(&dir.rules())?;
    let items = spec.items.clone();
    std::fs::create_dir_all(dir.results())?;
    let (tx, mut rx) = unbounded_channel();
    crate::eval::start_generate(spec, Some(reporter.cancel.clone()), tx);
    while let Some(event) = rx.recv().await {
        match event {
            GenerateProgress::LoadingModel => reporter.progress("Loading the model"),
            GenerateProgress::Reply { done, total, .. } => {
                reporter.progress(format!("Reply {done}/{total}"))
            }
            GenerateProgress::Done { output } => {
                let replies = crate::eval::load_replies(&output)?;
                let scorecard = crate::eval::score(&items, &replies, &rules)?;
                return Ok(json!({ "replies": output, "scorecard": scorecard }));
            }
            GenerateProgress::Failed(message) => anyhow::bail!(message),
            GenerateProgress::Cancelled => anyhow::bail!("Cancelled."),
        }
    }
    anyhow::bail!("The evaluation thread ended without a result.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_id_cannot_leave_the_projects_folder() {
        for id in ["..", "a/..", "../a", "a", "/etc/passwd", "a/b/c"] {
            assert!(project(id).is_err(), "{id}");
        }
    }

    #[test]
    fn knows_the_export_types() {
        assert_eq!(dtype(None).unwrap(), GgufDtype::Q4KM);
        assert_eq!(dtype(Some("f16")).unwrap(), GgufDtype::F16);
        assert!(dtype(Some("q2")).is_err());
    }

    #[test]
    fn says_what_is_wrong_with_the_training_data() {
        let relative = check_data(Path::new("train.jsonl")).unwrap_err();
        assert!(relative.to_string().contains("full path"), "{relative}");

        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("train.jsonl");
        let missing = check_data(&data).unwrap_err();
        assert!(
            missing.to_string().contains("No training data"),
            "{missing}"
        );

        std::fs::write(&data, "{}").unwrap();
        check_data(&data).unwrap();
    }

    #[test]
    fn only_one_model_job_runs_at_a_time() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = Jobs::new(dir.path().to_path_buf());
        jobs.create("publish", json!({})).unwrap();
        refuse_if_busy(&jobs, None).unwrap();
        let training = jobs.create("train", json!({})).unwrap();
        assert!(refuse_if_busy(&jobs, None).is_err());
        refuse_if_busy(&jobs, Some(&training.id)).unwrap();
    }
}
