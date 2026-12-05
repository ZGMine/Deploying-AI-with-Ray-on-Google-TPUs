# Title

This is an example file with default selections.

## Install

```
```

## Usage

```
```

## Create requirements.txt

pip freeze > requirements.txt

## Build
(At least 8Gib of storage needed)

This project uses a single reproducible **Distrobox** environment (`ray-tpu-dev`, based on `ubuntu:24.04` and defined in [`distrobox.ini`](./distrobox.ini)) so every teammate gets the exact same CLI, IaC, LaTeX, and IDE toolchain across Ubuntu, Fedora, and Windows WSL2.

### 1. Install Podman & Distrobox

Install **Podman** and **Distrobox** (`>= 1.8.2.5`) on your host OS:

- **Fedora (41 / 42+):**
  ```bash
  sudo dnf install -y podman distrobox
  ```
- **Ubuntu (22.04 / 24.04+):**
  ```bash
  sudo apt-get update && sudo apt-get install -y podman distrobox
  ```
- **Windows 10/11 (WSL2):**
  Install Ubuntu on WSL2 (`wsl --install -d Ubuntu`), then run the Ubuntu command above inside your WSL2 terminal.

### 2. Initialize the Distrobox Environment (`ray-tpu-dev`)

From the repository root, assemble and provision the container from [`distrobox.ini`](./distrobox.ini):

```bash
# Optional: preview the container command without executing it
distrobox assemble create --file distrobox.ini --dry-run

# Create and provision the box (downloads Ubuntu 24.04 and installs all tools). It can take some times, see logs below.
distrobox assemble create --file distrobox.ini

# See logs of the command above in real time
podman logs -f ray-tpu-dev
```

What gets packaged inside `ray-tpu-dev`:

- **LaTeX / Beamer (`xelatex`):** `texlive-xetex`, `texlive-latex-recommended`, `texlive-latex-extra`, `texlive-pictures`, `texlive-fonts-recommended`, `texlive-bibtex-extra`, `texlive-lang-french`, `biber`, `latexmk`, `lmodern`, `inkscape`  and `python3-pygments` (for `minted` syntax highlighting and future `biblatex` / `sample.bib` bibliographies).
- **Google Cloud CLI (`gcloud`):** `google-cloud-cli`, `google-cloud-cli-gke-gcloud-auth-plugin`, and `kubectl` installed via the official Google Cloud **APT CLI packages** (rather than the interactive tarball installer), following the [Google Cloud CLI documentation](https://docs.cloud.google.com/sdk/docs/install-sdk?hl=en).
- **Infrastructure as Code:** `terraform` via HashiCorp's official APT repository.
- **Ray & Dev Tooling:** `ray[default]>=2.58.0` and `pytest` (isolated in `/opt/ray-env` and linked to `/usr/local/bin`), `podman` host forwarding, `python3`, `git`, `jq`, `envsubst`, `unzip`, and `openssh-client`.
- **IDE:** **VSCodium** (`codium`), exported to your host desktop application menu (`exported_apps="codium"`).

> To rebuild the box from scratch after modifying `distrobox.ini`, run:
> ```bash
> distrobox assemble create --replace --file distrobox.ini
> ```

### 3. Enter the Box & Launch VSCodium

Because `codium` is exported via `exported_apps="codium"`, you can launch **VSCodium (on ray-tpu-dev)** directly from your host desktop application menu. This if the prefered way to go.

You can also enter the `ray-tpu-dev` container (your `$HOME` and repository workspace are automatically shared) and launch VSCodium:

```bash
distrobox enter ray-tpu-dev
codium .
```

### 4. Compiling the Slides (`docs/Slides/presentation.tex`)

Inside `ray-tpu-dev` use `latexmk`:

```bash
cd docs/Slides
latexmk -xelatex -shell-escape presentation.tex
```

- **Is `--shell-escape` required?** **Yes.** `docs/Slides/presentation.tex` uses `\usepackage{minted}`, and Ubuntu 24.04 ships TeX Live 2023 (`minted` v2), which requires `--shell-escape` to invoke `pygmentize`.
- `presentation.tex` contains "% TODO" comments telling to check the value of this line before submitting.

## Contributing

PRs accepted.

## License

MIT © Richard McRichface

<!-- Cheatsheet at : https://github.com/tchapi/markdown-cheatsheet/blob/main/README.md -->
