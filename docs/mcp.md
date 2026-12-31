# MCP server

Run `onde` as a [Model Context Protocol](https://modelcontextprotocol.io/) server over stdio instead of the TUI:

```sh
onde --mcp
```

This exposes Onde account and model-catalog operations as MCP tools — `login`, `me`, `apps_list`, `app_create`, `app_rename`, `orgs_list`, `org_apps_list`, `app_move`, `models_list`, `model_register`, `model_versions_list`, `model_version_add`, `model_assign`, `train`, `eval`, `publish`, `job_list`, `job_status`, `job_cancel`, `hf_search` — returning structured JSON. No tool returns an app secret; copy it from ondeinference.com or `onde --tui`. `apps_list` returns `{total, offset, apps}`, 50 apps at a time (200 at most), and `query` filters by name. stdout is the JSON-RPC channel; tools run non-interactively and reuse the token from a TUI sign-in (or the `login` tool). Point any MCP client at the command `onde --mcp`.

## Serving fewer tools

```sh
onde --mcp --read-only                 # only tools that change nothing
onde --mcp --toolsets models,training  # only these groups
```

The toolsets are `account`, `apps`, `models` and `training`. Every tool is marked as read-only or not, and `publish`, `model_assign` and `app_move` as destructive, so a client can ask before running them.

## Commands

Some tools are also terminal commands. They take the tool's arguments as flags and print its JSON:

```sh
onde apps list [--query name]
onde models list
onde models add --hf-repo-id user/model-gguf --name Tuned --family qwen3 --parameter-class 0.6B [--hub https://hub.example.com] [--public]
onde models add-version --model-id ID --revision COMMIT --gguf-file model.gguf --sha256 HASH --size-bytes N
onde models versions --model-id ID
onde models assign --app-id APP --model-id ID [--version-id VERSION]
onde train --project owner/name --name run1 [--epochs 3] [--learning-rate 0.0001] [--lora-rank 8] [--dtype q4_k_m]
onde eval --project owner/name --gguf /full/path/model.gguf [--samples 3]
onde publish --file /full/path/model.gguf --repo-id user/model-gguf [--public]
onde jobs list
onde jobs status --job-id ID
onde jobs cancel --job-id ID
```

## Long work

`train`, `eval` and `publish` return a job at once. The job runs in its own process, so it carries on if the client disconnects, and keeps its state and log in `~/.onde/jobs/`. It publishes to the Hub in `HF_ENDPOINT` (Hugging Face if unset) with `HF_TOKEN`, both read from the environment `onde` was started in.

`train` and `eval` work on a local project (`~/.onde/projects/owner/name/`), and only one of them runs at a time. [skills/ship-a-model](../skills/ship-a-model/SKILL.md) walks an agent from training data to an app.

The listing in the official MCP Registry is covered in [mcp-registry.md](mcp-registry.md).
