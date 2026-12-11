# Onde Desktop

The desktop app for the Onde fine-tune workflow: projects, datasets, training runs and their results. It is a Tauri v2 app (React front end, Rust back end) that uses the `onde-cli` library from this repository for everything that touches models.

## Build and run on Windows

You need:

- Windows 10 or 11.
- **Visual Studio 2022 Build Tools** with the "Desktop development with C++" workload (the MSVC toolset and a Windows SDK). Rust's MSVC target links with it.
- **Rust**, installed with [rustup](https://rustup.rs) (the stable MSVC toolchain). The repository's `rust-toolchain.toml` picks the version.
- **Node 22** (see `.nvmrc` at the repository root) and **pnpm 10**.
- **WebView2**. Windows 11 has it. On Windows 10, install the Evergreen runtime from Microsoft.

Then, from this folder:

```powershell
pnpm install
pnpm tauri dev
```

The first build compiles the whole dependency tree and takes a while. Later runs only rebuild the app's own code, because `tauri dev` builds dependencies with optimizations and the app unoptimized (see the end of `src-tauri/Cargo.toml`).

Plain `cargo` commands run in `src-tauri`:

```powershell
cd src-tauri
cargo clippy --all-targets -- -D warnings
cargo test
```

`tauri::generate_context!` needs the built front end, so run `pnpm build` once before `cargo clippy` or `cargo test` on a fresh checkout.

### What works without credentials

You do not need a `.env` file. Without the Onde and GresIQ credentials the build says so in a warning and runs as a "not connected" build: projects, datasets, fine-tuning, merging, GGUF export and evaluation all work, while cloud sign-in, publishing and assigning a model to an app are off. Official releases are built with the credentials.

### Training runs on the CPU

On Windows training uses candle on the CPU. There is no GPU backend yet, and MLX is macOS only, so a run is much slower than on a Mac. Try the app on a small base model and a small dataset first. The job panel shows which backend a run uses.

### Where things are stored

Projects live in `%USERPROFILE%\.onde`, the same folder the `onde` command line tool uses, so a project made with one shows up in the other. Downloaded base models go to the Hugging Face cache.

### The window

Windows has no native title bar in this app. The top bar draws minimize, maximize and close itself (`src/components/WindowControls.tsx`).

## Releases

Signed installers are built by `.github/workflows/release-desktop-windows.yml` (Windows, x64 and arm64) and `release-desktop-direct.yml` (macOS). Both attach their files to the same draft GitHub release, `desktop-v<version>`, which a person reviews and publishes.

`pnpm check:config` validates the Tauri configs, including the version, which must match the `onde-cli` crate version in the repository's `Cargo.toml`.
