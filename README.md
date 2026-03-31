# backend-doc-test — Automated Documentation Generator

Scans the Python action files of a Rasa action server, extracts structure via AST analysis,
and generates rich Markdown documentation using Azure OpenAI GPT.

Generated `.md` files and `# docs:` source links are committed back to your repository
so documentation is always accessible directly from GitLab's file browser, with zero external
hosting required.

**Source:** https://gitlab.devops.telekom.de/rnai/voicecast/tools/backend-doc-test

---

## How It Works

1. **Pass 1 — AST analysis:** Parses every `.py` file in the configured folders.
   Extracts slots, class names, dependencies, follow-up actions.
2. **Change filter:** Detects files changed or deleted in the last commit via `git diff`.
   Skips files that are unchanged and already documented — no wasted LLM calls.
3. **Pass 2 — GPT generation:** Sends each file's source + dependency context to Azure OpenAI.
   Runs up to 5 files in parallel.
4. **Post-processing:** Writes `.md` files to `docs/`, injects `# docs: <url>` into each source
   file, and regenerates `docs/index.md` with a Mermaid dependency diagram.

---

## Setup — Consuming Project

### 1. Create `docgen.yml` in your repository root

This file tells the generator which folders to scan and which files to skip.

```yaml
scan_folders:
  - actions       # folders relative to repo root to scan for .py files
  - utils

excluded_filenames:
  - __init__.py   # filenames to skip regardless of folder
  - config.py

excluded_subfolders:
  - unittests     # subfolders to skip entirely
  - nir

poc_file_prefixes:    # only used with --poc flag (local preview)
  - action_alpha_
  - action_gamma_
```

| Key | Required | Description |
|-----|----------|-------------|
| `scan_folders` | Yes | List of folders (relative to repo root) to scan |
| `excluded_filenames` | No | Filenames to skip in all scan folders |
| `excluded_subfolders` | No | Subfolder names to skip during recursive scan |
| `poc_file_prefixes` | No | File prefixes for `--poc` mode (local dev only) |

### 2. Create the `AZURE_OPENAI_API_KEY` CI/CD variable

Go to **Settings → CI/CD → Variables** in your project and add:

| Key | Type | Protect | Mask |
|-----|------|---------|------|
| `AZURE_OPENAI_API_KEY` | Variable | Unchecked | Checked |

Value: your Azure OpenAI API key for `voicecast-gpt-sweden-central.openai.azure.com`.

### 3. Create the `DOCS_PUSH_TOKEN` Project Access Token

The job needs to push the generated docs commit back to your repository.

1. Go to **Settings → Access Tokens** in your project
2. Create a new Project Access Token:
   - **Token name:** `ci-docs-pusher`
   - **Expiration date:** set a far future date or leave blank if allowed
   - **Role:** Developer or Maintainer
   - **Scopes:** check `write_repository`
3. Click **Create project access token**
4. **Copy the token immediately** — you will not see it again
5. Go to **Settings → CI/CD → Variables** and add:

| Key | Type | Protect | Mask |
|-----|------|---------|------|
| `DOCS_PUSH_TOKEN` | Variable | Unchecked (unless `dev` is protected) | Checked |

Value: the token you just copied.

### 4. Add the pipeline include to your `.gitlab-ci.yml`

```yaml
include:
  - project: rnai/voicecast/tools/backend-doc-test
    ref: generator
    file: /.gitlab-ci.yml

variables:
  DOCS_BRANCH: "dev"    # branch to commit generated docs back to
```

The `generate-docs` job will appear in your pipeline as a **manual** job, triggered on
commits to `DOCS_BRANCH`. Run it from the pipeline UI whenever you want to regenerate docs.

### 5. Override the `docs` stage if needed

If your `.gitlab-ci.yml` already defines a `stages:` list, add `docs` to it. The template
defines `stages: [docs]` on its own but GitLab merges stages from `include:` files.

```yaml
stages:
  - build
  - test
  - docs      # ← add this
  - deploy
```

---

## CI Variables Reference

| Variable | Where to set | Required | Description |
|----------|-------------|----------|-------------|
| `AZURE_OPENAI_API_KEY` | Settings → CI/CD → Variables | Yes | Azure OpenAI API key (masked) |
| `DOCS_PUSH_TOKEN` | Settings → CI/CD → Variables | Yes | Project Access Token with `write_repository` (masked) |
| `DOCS_BRANCH` | `.gitlab-ci.yml` variables block | No | Branch to commit docs to (default: `dev`) |
| `DOCS_BASE_URL` | Auto-derived | No | Override only if `CI_SERVER_HOST`/`CI_PROJECT_PATH` don't resolve correctly |

---

## Local Usage

Install dependencies:

```bash
pip install -r requirements-docs.txt
```

| Command | Description |
|---------|-------------|
| `python generate_docs.py --dry-run` | Parse files, print what would be generated — no API calls, no file writes |
| `python generate_docs.py` | Full run — generate all docs |
| `python generate_docs.py --force` | Regenerate all files, ignoring git diff and existing `# docs:` comments |
| `python generate_docs.py --file actions/my_action.py` | Single file only |
| `python generate_docs.py --poc` | Restrict to `poc_file_prefixes` files, write to `docs/poc/` |

For local runs, set the environment variables:

```bash
export AZURE_OPENAI_API_KEY=your-key-here
export DOCS_BASE_URL=https://gitlab.devops.telekom.de/your-group/your-project/-/blob/dev
python generate_docs.py
```

If `DOCS_BASE_URL` is not set, doc links default to `http://localhost:8000`.

---

## Cost

Model: `gpt-5-mini` on Azure OpenAI Sweden Central (`voicecast-gpt-sweden-central.openai.azure.com`)

| Metric | Value |
|--------|-------|
| Input price | $0.28 / 1M tokens |
| Output price | $2.20 / 1M tokens |
| Avg full run (19 files) | ~$0.12, ~280 s |
| Parallel workers | 5 (configurable via `MAX_WORKERS` in script) |

The script prints a live cost line after each file and a full summary at the end.
Unchanged files (already documented, not modified in last commit) are skipped automatically.

---

## Project Structure

```
backend-doc-test/ (generator branch)
├── generate_docs.py       # The documentation generator script
├── .gitlab-ci.yml         # Importable CI template
├── docgen.yml             # Example/reference configuration
├── requirements-docs.txt  # Tool dependencies (openai, pyyaml)
├── README.md              # This file
└── .gitignore
```
