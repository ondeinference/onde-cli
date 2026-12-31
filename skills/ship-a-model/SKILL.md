---
name: ship-a-model
description: Take a model from training data to an app with the Onde CLI or its MCP tools - fine-tune, evaluate, publish, record the version and assign it. Use when asked to train, ship, release, roll out or roll back a model for an app that uses Onde Inference.
---

# Ship a model

Each step is an MCP tool and an `onde` command with the same arguments. Long
steps return a job: poll `job_status` until its state is `done`, `failed` or
`cancelled`. Never report a step as done while its job is still `running`.

## Before you start

- A project folder `~/.onde/projects/{owner}/{name}/` with
  `dataset/train.jsonl` and `eval/eval_inputs.json`. `onde --tui` creates it and
  downloads the base model.
- Signed in (`me` answers). If not, ask the person to sign in with
  `onde --tui`. Don't ask for a password in chat.
- `HF_TOKEN`, and `HF_ENDPOINT` for a Hub other than Hugging Face, set where
  `onde` was started.

## Steps

1. **Train.** `train` with `project` and a new run `name`. The result names the
   GGUF.
2. **Evaluate.** `eval` the new GGUF, and `eval` whatever the app runs now, with
   the same `samples`. One job at a time.
3. **Decide.** Show both scorecards. If the new model is worse on anything the
   person cares about, stop and say so. Don't assign it.
4. **Publish.** `publish` the GGUF. It is private unless `public` is set; ask
   before setting it. An app without a secret can only use a public model.
5. **Register.** `model_register` once per repo, with the result's `repo_id` and
   `hub` (leave `hub` out for Hugging Face), and the same `public`.
6. **Record the version.** `model_version_add` with the result's `revision`,
   `gguf_file`, `sha256` and `size_bytes`. Put the scores in `evaluation`.
7. **Assign.** Ask which app, and confirm: every install picks the change up the
   next time it loads its model. Then `model_assign` with `version_id`. Keep the
   `previous` it returns.
8. **Check.** Have the person start the app and confirm it answers. An app keeps
   its last working model if the new one fails to load, so read its log to see
   which one it is running.

## Roll back

`model_assign` with the `previous` model and version from step 7.

## Never

- Put a token, password or app secret in a command, a file or the chat.
- Publish or assign without the person agreeing to that exact step.
