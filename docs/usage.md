# Usage

```sh
onde --tui
```

This opens the TUI. Plain `onde` prints usage and exits. You can sign up or sign in right there.

| Key | What it does |
|---|---|
| `Tab` | Move between fields |
| `Enter` | Submit or sign out |
| `Ctrl+L` | Go to the sign-in screen |
| `Ctrl+N` | Go to the new account screen |
| `Ctrl+C` | Quit |

## Uploading to Hugging Face

Creating a repo and uploading a model need a Hugging Face token with write access. Set `HF_TOKEN` before you start `onde`:

```sh
export HF_TOKEN=your-token
onde --tui
```

The `HF_` in these names stands for Huge Files: they name the service that holds your large model files and the token for it. Hugging Face is the default.

To use another Hub with the same API, set `HF_ENDPOINT` to its address. Searching, downloading, creating repos and uploading all go there, and so does your `HF_TOKEN`, so only point it at a Hub you trust with that token. The address must be https (http is allowed on localhost). A Hub that keeps large files in Xet storage gets them uploaded that way; huggingface.co is asked for plain LFS.

## Moving an app to another organization

Open an app from the Apps list and press `o`. Pick the destination, then press `Enter` twice to confirm. You need to be an owner or admin of both organizations.

The app keeps its ID, secret and limits, so nothing that uses it has to change. New usage is billed to the destination. Usage already recorded stays with the old organization.

An app that has never made a cloud request isn't in an organization yet and can't be moved.

## Debug log

Logs are written to `~/.cache/onde/debug.log`.

If you installed through pub.dev, the launcher cache lives under `~/.onde/cli` (see [install.md](install.md)).
