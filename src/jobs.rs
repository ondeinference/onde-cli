//! Long work that outlives whoever asked for it.
//!
//! An agent's connection can drop, or a terminal can close, long before an
//! upload or a training run ends. So each job is its own detached `onde`
//! process that keeps its state in `~/.onde/jobs/{id}/`:
//!
//! ```text
//! job.json   what was asked, where it is and how it ended (see [`Job`])
//! cancel     present once somebody asked for it to stop
//! log        the process's output
//! ```
//!
//! Arguments are stored as given, so they must never hold a secret. A job reads
//! tokens from the environment it inherits.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The hidden command a job's process is started with.
pub const RUN_COMMAND: &str = "job-run";
/// How often a running job says it is alive and looks for a cancel request.
const TICK: Duration = Duration::from_millis(500);
/// A running job silent for this long has lost its process.
const STALE_AFTER: u64 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Running,
    Done,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub kind: String,
    pub args: Value,
    pub state: State,
    /// What it is doing now, for a person to read.
    pub progress: Option<String>,
    pub result: Option<Value>,
    pub error: Option<String>,
    pub started_at: u64,
    pub updated_at: u64,
    pub finished_at: Option<u64>,
}

/// What the work uses to report and to learn that it should stop.
#[derive(Clone)]
pub struct Reporter {
    dir: PathBuf,
    job: Arc<Mutex<Job>>,
    pub cancel: Arc<AtomicBool>,
    stops_itself: Arc<AtomicBool>,
}

impl Reporter {
    /// The work watches [`Reporter::cancel`] and ends by itself, so it must be
    /// waited for rather than dropped.
    pub fn stops_itself(&self) {
        self.stops_itself.store(true, Ordering::Relaxed);
    }

    pub fn progress(&self, message: impl Into<String>) {
        self.update(|job| job.progress = Some(message.into()));
    }

    fn update(&self, change: impl FnOnce(&mut Job)) {
        // The lock is held over the write, so two updates can't cross.
        let mut job = self.job.lock().unwrap_or_else(|e| e.into_inner());
        change(&mut job);
        job.updated_at = now();
        if let Err(error) = write(&self.dir, &job) {
            eprintln!("[job] could not save its state: {error:#}");
        }
    }
}

/// The jobs kept under one directory.
pub struct Jobs {
    root: PathBuf,
}

impl Default for Jobs {
    fn default() -> Self {
        Self::new(crate::paths::onde_root().join("jobs"))
    }
}

impl Jobs {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    /// Record a job and start its process.
    pub fn start(&self, kind: &str, args: Value) -> Result<Job> {
        let job = self.create(kind, args)?;
        if let Err(error) = self.launch(&job.id) {
            let message = format!("Could not start the job: {error:#}");
            self.reporter(&job.id)?.update(|job| {
                job.state = State::Failed;
                job.error = Some(message.clone());
            });
            anyhow::bail!(message);
        }
        Ok(job)
    }

    pub(crate) fn create(&self, kind: &str, args: Value) -> Result<Job> {
        std::fs::create_dir_all(&self.root)
            .with_context(|| format!("creating {}", self.root.display()))?;
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let mut serial = 0;
        // `create_dir` fails when the directory exists, so two jobs started in
        // the same millisecond can't share one.
        let (id, dir) = loop {
            let id = format!("{kind}-{millis:x}-{serial}");
            let dir = self.root.join(&id);
            match std::fs::create_dir(&dir) {
                Ok(()) => break (id, dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => serial += 1,
                Err(e) => return Err(e).with_context(|| format!("creating {}", dir.display())),
            }
        };
        let job = Job {
            id,
            kind: kind.to_string(),
            args,
            state: State::Running,
            progress: None,
            result: None,
            error: None,
            started_at: now(),
            updated_at: now(),
            finished_at: None,
        };
        write(&dir, &job)?;
        Ok(job)
    }

    fn launch(&self, id: &str) -> Result<()> {
        let log = std::fs::File::create(self.root.join(id).join("log"))?;
        let mut command = std::process::Command::new(std::env::current_exe()?);
        command
            .args([RUN_COMMAND, id])
            .stdin(std::process::Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        detach(&mut command);
        let mut child = command.spawn()?;
        // Collect it if it ends while we are still here.
        std::thread::spawn(move || child.wait());
        Ok(())
    }

    fn dir(&self, id: &str) -> Result<PathBuf> {
        // The id becomes a path.
        let safe = !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
        let dir = self.root.join(id);
        anyhow::ensure!(safe && dir.join("job.json").is_file(), "No job `{id}`.");
        Ok(dir)
    }

    pub fn get(&self, id: &str) -> Result<Job> {
        let mut job = read(&self.dir(id)?)?;
        if job.state == State::Running && now().saturating_sub(job.updated_at) > STALE_AFTER {
            job.state = State::Failed;
            job.error = Some("The job's process stopped without finishing.".to_string());
        }
        Ok(job)
    }

    /// Every job, newest first.
    pub fn list(&self) -> Vec<Job> {
        let mut jobs: Vec<Job> = std::fs::read_dir(&self.root)
            .into_iter()
            .flatten()
            .filter_map(|entry| self.get(entry.ok()?.file_name().to_str()?).ok())
            .collect();
        jobs.sort_by(|a, b| (b.started_at, &b.id).cmp(&(a.started_at, &a.id)));
        jobs
    }

    /// Ask a running job to stop. It says `cancelled` once it has.
    pub fn cancel(&self, id: &str) -> Result<Job> {
        let job = self.get(id)?;
        if job.state == State::Running {
            std::fs::write(self.dir(id)?.join("cancel"), "")?;
        }
        Ok(job)
    }

    fn reporter(&self, id: &str) -> Result<Reporter> {
        let dir = self.dir(id)?;
        Ok(Reporter {
            job: Arc::new(Mutex::new(read(&dir)?)),
            dir,
            cancel: Arc::default(),
            stops_itself: Arc::default(),
        })
    }

    /// The job process: do the work, then record how it ended. `work` is
    /// dropped if the job is cancelled, unless it [stops
    /// itself](Reporter::stops_itself).
    pub async fn run<F, Fut>(&self, id: &str, work: F) -> Result<()>
    where
        F: FnOnce(String, Value, Reporter) -> Fut,
        Fut: Future<Output = Result<Value>>,
    {
        let reporter = self.reporter(id)?;
        let (kind, args, state) = {
            let job = reporter.job.lock().unwrap_or_else(|e| e.into_inner());
            (job.kind.clone(), job.args.clone(), job.state)
        };
        anyhow::ensure!(state == State::Running, "Job `{id}` has already ended.");

        // A thread, not a task: work that blocks the runtime must not stop the
        // heartbeat or hide a cancel request.
        let (cancelled_tx, cancelled) = tokio::sync::oneshot::channel();
        let finished = Arc::new(AtomicBool::new(false));
        let watcher = std::thread::spawn({
            let (reporter, finished) = (reporter.clone(), finished.clone());
            move || {
                while !finished.load(Ordering::Relaxed) {
                    if reporter.dir.join("cancel").exists() {
                        reporter.cancel.store(true, Ordering::Relaxed);
                        let _ = cancelled_tx.send(());
                        break;
                    }
                    reporter.update(|_| {});
                    std::thread::sleep(TICK);
                }
            }
        });

        let work = work(kind, args, reporter.clone());
        tokio::pin!(work);
        let outcome = tokio::select! {
            result = &mut work => Some(result),
            Ok(()) = cancelled => {
                if reporter.stops_itself.load(Ordering::Relaxed) {
                    Some(work.await)
                } else {
                    None
                }
            }
        };
        finished.store(true, Ordering::Relaxed);
        let _ = watcher.join();

        reporter.update(|job| {
            job.finished_at = Some(now());
            match outcome {
                Some(Ok(result)) => {
                    job.state = State::Done;
                    job.result = Some(result);
                }
                // Work that stopped because it was asked to did not fail.
                Some(Err(_)) if reporter.cancel.load(Ordering::Relaxed) => {
                    job.state = State::Cancelled
                }
                Some(Err(error)) => {
                    job.state = State::Failed;
                    job.error = Some(format!("{error:#}"));
                }
                None => job.state = State::Cancelled,
            }
        });
        Ok(())
    }
}

/// Keep the job alive when its parent's session or process group is ended.
fn detach(command: &mut std::process::Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `setsid` is async-signal-safe.
        unsafe {
            command.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        command.creation_flags(0x0000_0008 | 0x0000_0200);
    }
}

fn read(dir: &Path) -> Result<Job> {
    let path = dir.join("job.json");
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))
}

/// Replace `job.json` in one step, so a reader never sees half of it.
fn write(dir: &Path, job: &Job) -> Result<()> {
    let partial = dir.join("job.json.part");
    std::fs::write(&partial, serde_json::to_vec_pretty(job)?)?;
    std::fs::rename(&partial, dir.join("job.json"))?;
    Ok(())
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn jobs() -> (tempfile::TempDir, Jobs) {
        let dir = tempfile::tempdir().unwrap();
        let jobs = Jobs::new(dir.path().to_path_buf());
        (dir, jobs)
    }

    #[tokio::test]
    async fn records_how_work_ends() {
        let (_dir, jobs) = jobs();
        let first = jobs.create("publish", json!({"file": "a"})).unwrap();
        let second = jobs.create("publish", json!({})).unwrap();
        assert_ne!(first.id, second.id);

        jobs.run(&first.id, |kind, args, reporter| async move {
            reporter.progress("half way");
            Ok(json!({"kind": kind, "file": args["file"]}))
        })
        .await
        .unwrap();
        let done = jobs.get(&first.id).unwrap();
        assert_eq!(done.state, State::Done);
        assert_eq!(done.progress.as_deref(), Some("half way"));
        assert_eq!(
            done.result.unwrap(),
            json!({"kind": "publish", "file": "a"})
        );
        assert!(
            jobs.run(&first.id, |_, _, _| async { Ok(json!(null)) })
                .await
                .is_err()
        );

        jobs.run(&second.id, |_, _, _| async { anyhow::bail!("no network") })
            .await
            .unwrap();
        let failed = jobs.get(&second.id).unwrap();
        assert_eq!(failed.state, State::Failed);
        assert_eq!(failed.error.as_deref(), Some("no network"));
        assert_eq!(jobs.list().len(), 2);
    }

    #[tokio::test]
    async fn cancelling_stops_the_work() {
        let (_dir, jobs) = jobs();
        let job = jobs.create("publish", json!({})).unwrap();
        jobs.cancel(&job.id).unwrap();
        jobs.run(&job.id, |_, _, _| std::future::pending())
            .await
            .unwrap();
        assert_eq!(jobs.get(&job.id).unwrap().state, State::Cancelled);
    }

    #[tokio::test]
    async fn work_that_stops_itself_is_waited_for() {
        let (_dir, jobs) = jobs();
        let job = jobs.create("train", json!({})).unwrap();
        jobs.run(&job.id, |_, _, reporter| async move {
            reporter.stops_itself();
            jobs_cancel_and_wait(&reporter).await;
            reporter.progress("tidied up");
            anyhow::bail!("Cancelled.")
        })
        .await
        .unwrap();
        let ended = jobs.get(&job.id).unwrap();
        assert_eq!(ended.state, State::Cancelled);
        assert_eq!(ended.progress.as_deref(), Some("tidied up"));
        assert_eq!(ended.error, None);
    }

    async fn jobs_cancel_and_wait(reporter: &Reporter) {
        std::fs::write(reporter.dir.join("cancel"), "").unwrap();
        while !reporter.cancel.load(Ordering::Relaxed) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[test]
    fn a_silent_job_is_reported_as_failed_and_ids_stay_inside() {
        let (dir, jobs) = jobs();
        let mut job = jobs.create("publish", json!({})).unwrap();
        job.updated_at = now() - STALE_AFTER - 1;
        write(&dir.path().join(&job.id), &job).unwrap();
        assert_eq!(jobs.get(&job.id).unwrap().state, State::Failed);
        for id in ["", "..", "../jobs", "missing"] {
            assert!(jobs.get(id).is_err(), "{id}");
        }
    }
}
