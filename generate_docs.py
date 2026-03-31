#!/usr/bin/env python3
"""
generate_docs.py — Automated LLM documentation generator for a Rasa action server.

Performs a two-pass analysis of the codebase:

  Pass 1 — Static Analysis (no LLM):
    Parses every eligible Python file using the `ast` module and builds
    an in-memory dependency graph. Extracts:
      - @metadata decorator declarations (input_slots, output_slots, action_name)
      - tracker.get_slot() calls (runtime slot reads)
      - SlotSet() calls (runtime slot writes)
      - FollowUpAction() calls (action chaining)
      - Imports (controller/utility dependencies)
      - Action class name and registered name() return value

  Pass 2 — GPT-5 Documentation Generation:
    For each eligible file, sends the source code plus its enriched dependency
    graph node to GPT-5. Receives structured Markdown documentation that
    describes not just the action itself but its full context in the system.

  Post-processing:
    - Writes .md files to /docs, mirroring the source folder structure
    - Injects a '# docs: <url>' comment at line 1 of each source file
      so the documentation is directly accessible from the script in VS Code
      (Ctrl+Click on the URL opens it in the browser)
    - Generates an index.md with a full Mermaid dependency diagram
    - Skips all of the above source-file modifications in --dry-run mode

Usage:
    python generate_docs.py                        # full run, all files
    python generate_docs.py --dry-run              # generate docs without modifying source files
    python generate_docs.py --file actions/action_example.py
    python generate_docs.py --dry-run --file actions/action_example.py

Requirements:
    pip install openai

Environment variables:
    AZURE_OPENAI_API_KEY — required, your Azure OpenAI API key
    DOCS_BASE_URL        — required in CI, the deployed GitLab Pages base URL
                           e.g. https://group.pages.example.com/project
                           Falls back to a localhost placeholder for local runs.
"""

import argparse
import ast
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import yaml
except ImportError:
    print("[ERROR] The 'pyyaml' package is required. Run: pip install pyyaml")
    sys.exit(1)

try:
    from openai import AzureOpenAI
except ImportError:
    print("[ERROR] The 'openai' package is required. Run: pip install openai")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Root of the repository (directory containing this script)
REPO_ROOT = Path(__file__).parent.resolve()

# Output directory for generated documentation (mirrors source structure)
DOCS_DIR = REPO_ROOT / "docs"


# ---------------------------------------------------------------------------
# docgen.yml loader
# ---------------------------------------------------------------------------

def _load_config() -> dict:
    """
    Load docgen.yml from the repository root.
    Returns the parsed config dict, or an empty dict if the file is absent.
    Keys: scan_folders, excluded_filenames, excluded_subfolders, poc_file_prefixes.
    """
    config_path = REPO_ROOT / "docgen.yml"
    if not config_path.exists():
        print(f"[WARN] docgen.yml not found at {config_path} — using built-in defaults.")
        return {}
    with config_path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


_CONFIG = _load_config()

# GitLab Pages base URL for this project.
# Set the DOCS_BASE_URL environment variable to the deployed Pages URL.
# Pattern: https://<group>.pages.<gitlab-domain>/<project>
# Falls back to a localhost placeholder so the script can run locally without the variable.
DEFAULT_PAGES_BASE_URL = "http://localhost:8000"
PAGES_BASE_URL = os.environ.get("DOCS_BASE_URL", DEFAULT_PAGES_BASE_URL).rstrip("/")


# ---------------------------------------------------------------------------
# Git-diff helpers (change-based filtering)
# ---------------------------------------------------------------------------

def _get_git_changed_files() -> set[str] | None:
    """
    Return the set of relative paths added or modified in the last commit.
    Returns None if the diff cannot be determined (e.g. shallow clone, first commit),
    which signals the caller to fall back to a full run.
    """
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=AM", "HEAD~1", "HEAD"],
            capture_output=True, text=True, check=True, cwd=REPO_ROOT,
        )
        return set(result.stdout.splitlines())
    except Exception as exc:
        print(f"[WARN] Could not determine changed files via git diff: {exc}")
        print("[WARN] Falling back to full run.")
        return None


def _get_git_deleted_files() -> set[str]:
    """
    Return the set of relative paths deleted in the last commit.
    Returns an empty set on failure (non-fatal).
    """
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=D", "HEAD~1", "HEAD"],
            capture_output=True, text=True, check=True, cwd=REPO_ROOT,
        )
        return set(result.stdout.splitlines())
    except Exception as exc:
        print(f"[WARN] Could not determine deleted files via git diff: {exc}")
        return set()


def _has_docs_comment(path: Path) -> bool:
    """Return True if the first line of *path* is a '# docs:' comment."""
    try:
        first_line = path.read_text(encoding="utf-8").splitlines()[0]
        return first_line.startswith("# docs:")
    except Exception:
        return False


def _delete_doc_file(rel_path: str, docs_dir: Path, dry_run: bool) -> None:
    """Delete the .md documentation file corresponding to a deleted source file."""
    doc_path = docs_dir / Path(rel_path).with_suffix(".md")
    if dry_run:
        print(f"  [DRY-RUN] Would delete doc → {doc_path.relative_to(REPO_ROOT).as_posix()}")
        return
    if doc_path.exists():
        doc_path.unlink()
        print(f"  [DELETED] {doc_path.relative_to(REPO_ROOT).as_posix()}")
    else:
        print(f"  [SKIP]    No doc found for deleted file: {rel_path}")

# Azure OpenAI configuration
AZURE_ENDPOINT = "https://voicecast-gpt-sweden-central.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-5-mini"
AZURE_API_VERSION = "2024-12-01-preview"
AZURE_MAX_TOKENS = 16384

# GPT model to use (must match the deployment name above)
GPT_MODEL = AZURE_DEPLOYMENT

# Maximum number of concurrent Azure OpenAI calls in Pass 2.
# Tune down to 3 if you hit 429 rate-limit errors.
MAX_WORKERS = 5

# Token pricing (USD per 1M tokens)
PRICE_INPUT_PER_M  = 0.28
PRICE_OUTPUT_PER_M = 2.20

# Folders to scan for eligible Python files (relative to REPO_ROOT)
# Loaded from docgen.yml; falls back to ["actions", "utils"] if not set.
SCAN_FOLDERS: list[str] = _CONFIG.get("scan_folders", ["actions", "utils"])

# Files to exclude by exact filename (case-insensitive)
EXCLUDED_FILENAMES: set[str] = set(
    _CONFIG.get(
        "excluded_filenames",
        [
            "__init__.py", "config.py", "settings.py", "constants.py",
            "old_rag.py", "test_myit_async.py", "tst_gpt4.py", "tst_tardis_gpt.py",
        ],
    )
)

# Subfolders to exclude entirely (relative to REPO_ROOT, any depth)
EXCLUDED_SUBFOLDERS: set[str] = set(
    _CONFIG.get(
        "excluded_subfolders",
        [
            "unittests", "nir", "notebooks", "local-integration-tests",
            "testcov", "hooks", "service_alpha", "service_gamma", "directory_service",
        ],
    )
)

# Prefix of the docs: comment injected into source files
DOCS_COMMENT_PREFIX = "# docs:"

# Filename prefixes that identify POC action files inside the actions/ folder
POC_FILE_PREFIXES: tuple[str, ...] = tuple(
    _CONFIG.get(
        "poc_file_prefixes",
        ["action_alpha_", "action_gamma_", "action_delta_"],
    )
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ActionNode:
    """
    Represents a single eligible Python file as a node in the dependency graph.
    All fields are populated during Pass 1 (AST analysis).
    """
    # File identity
    file_path: Path                         # absolute path
    rel_path: str                           # relative to REPO_ROOT (forward slashes)
    module_name: str                        # dotted module name derived from rel_path

    # Action identity (from class / name() method)
    class_name: str = ""
    action_name: str = ""                   # registered Rasa action name (from name() return)

    # Slot dependencies (from @metadata decorator and runtime calls)
    input_slots: dict = field(default_factory=dict)     # {slot_name: metadata_dict}
    output_slots: dict = field(default_factory=dict)    # {slot_name: metadata_dict}
    slot_reads: list = field(default_factory=list)      # tracker.get_slot() calls
    slot_writes: list = field(default_factory=list)     # SlotSet() calls

    # Action relationships
    follow_up_actions: list = field(default_factory=list)   # FollowUpAction() calls
    imports: list = field(default_factory=list)             # imported modules/names

    # Cross-referenced (filled after all nodes are built)
    provides_slots_to: list = field(default_factory=list)   # action names that read our output slots
    receives_slots_from: list = field(default_factory=list) # action names that write our input slots
    depends_on_modules: list = field(default_factory=list)  # other ActionNodes we import

    # Raw source (loaded once, used for GPT prompt)
    source_code: str = ""

    # Computed doc URL and path
    doc_url: str = ""
    doc_path: Path = None


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def is_excluded(path: Path) -> bool:
    """Return True if the given path should be excluded from documentation."""
    # Check excluded filename
    if path.name.lower() in EXCLUDED_FILENAMES:
        return True

    # Check if any part of the path is an excluded subfolder
    parts = set(path.parts)
    for excluded in EXCLUDED_SUBFOLDERS:
        if excluded in parts:
            return True

    return False


def discover_files(
    single_file: Optional[str] = None,
    poc_only: bool = False,
) -> list[Path]:
    """
    Return a sorted list of eligible Python file paths.

    If single_file is provided, validate it and return only that file.
    If poc_only is True, restrict the scan to:
      - actions/ files whose names start with a POC_FILE_PREFIXES entry
      - utils/ is always included via SCAN_FOLDERS
    Otherwise, walk all SCAN_FOLDERS and apply normal exclusion rules.
    """
    if single_file:
        p = Path(single_file)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            print(f"[ERROR] File not found: {p}")
            sys.exit(1)
        if is_excluded(p):
            print(f"[ERROR] File '{p.name}' is in the exclusion list.")
            sys.exit(1)
        return [p.resolve()]

    scan_folders = list(SCAN_FOLDERS)

    found = []
    for folder_name in scan_folders:
        folder = REPO_ROOT / folder_name
        if not folder.exists():
            continue
        for py_file in folder.rglob("*.py"):
            if is_excluded(py_file):
                continue
            # In poc_only mode, filter actions/ to just the POC files
            if poc_only and folder_name == "actions":
                if not any(py_file.name.startswith(pfx) for pfx in POC_FILE_PREFIXES):
                    continue
            found.append(py_file.resolve())

    return sorted(found)


# ---------------------------------------------------------------------------
# AST analysis — Pass 1
# ---------------------------------------------------------------------------

class _SlotAndActionVisitor(ast.NodeVisitor):
    """
    Walks an AST tree and collects:
      - tracker.get_slot() calls  → slot_reads
      - SlotSet() calls           → slot_writes
      - FollowUpAction() calls    → follow_up_actions
      - @metadata decorator args  → input_slots, output_slots, action_name
      - class names               → class_name
      - name() return value       → action_name (fallback)
    """

    def __init__(self):
        self.class_name = ""
        self.action_name = ""
        self.input_slots = {}
        self.output_slots = {}
        self.slot_reads = []
        self.slot_writes = []
        self.follow_up_actions = []
        self._inside_name_method = False

    # --- Class definition ---------------------------------------------------

    def visit_ClassDef(self, node: ast.ClassDef):
        if not self.class_name:
            self.class_name = node.name
        # Look for @metadata decorator on this class
        for decorator in node.decorator_list:
            self._process_metadata_decorator(decorator)
        self.generic_visit(node)

    # --- Function definitions (detect name() method) -----------------------

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if node.name == "name":
            self._inside_name_method = True
        self.generic_visit(node)
        self._inside_name_method = False

    visit_AsyncFunctionDef = visit_FunctionDef

    # --- Call expressions ---------------------------------------------------

    def visit_Call(self, node: ast.Call):
        func = node.func

        # tracker.get_slot("slot_name")
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "get_slot"
            and len(node.args) >= 1
            and isinstance(node.args[0], ast.Constant)
        ):
            self.slot_reads.append(str(node.args[0].value))

        # SlotSet("slot_name", value)
        elif (
            isinstance(func, ast.Name)
            and func.id == "SlotSet"
            and len(node.args) >= 1
            and isinstance(node.args[0], ast.Constant)
        ):
            self.slot_writes.append(str(node.args[0].value))

        # FollowUpAction("action_name")
        elif (
            isinstance(func, ast.Name)
            and func.id == "FollowUpAction"
            and len(node.args) >= 1
            and isinstance(node.args[0], ast.Constant)
        ):
            self.follow_up_actions.append(str(node.args[0].value))

        # return "action_name" inside name() method
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return):
        if self._inside_name_method and isinstance(node.value, ast.Constant):
            self.action_name = str(node.value.value)
        self.generic_visit(node)

    # --- @metadata decorator ------------------------------------------------

    def _process_metadata_decorator(self, decorator: ast.expr):
        """
        Parses @metadata(action_name=..., input_slots={...}, output_slots={...})
        and extracts the declared slot dependencies.
        """
        if not isinstance(decorator, ast.Call):
            return

        func = decorator.func
        func_name = ""
        if isinstance(func, ast.Name):
            func_name = func.id
        elif isinstance(func, ast.Attribute):
            func_name = func.attr

        if func_name != "metadata":
            return

        for keyword in decorator.keywords:
            if keyword.arg == "action_name" and isinstance(keyword.value, ast.Constant):
                self.action_name = str(keyword.value.value)

            elif keyword.arg == "input_slots":
                self.input_slots = self._parse_dict_literal(keyword.value)

            elif keyword.arg == "output_slots":
                self.output_slots = self._parse_dict_literal(keyword.value)

    def _parse_dict_literal(self, node: ast.expr) -> dict:
        """
        Attempts to extract a plain dict from an AST Dict node.
        Values are serialised to a descriptive string for readability.
        Returns an empty dict if the structure is too dynamic to parse.
        """
        if not isinstance(node, ast.Dict):
            return {}

        result = {}
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant):
                continue
            slot_name = str(key.value)
            # Try to get a human-readable summary of the value
            try:
                result[slot_name] = ast.literal_eval(value)
            except (ValueError, TypeError):
                # Not a simple literal — dump the AST source representation
                result[slot_name] = ast.unparse(value)
        return result


def _extract_imports(tree: ast.Module) -> list[str]:
    """Return a flat list of imported module/name strings from an AST module."""
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                imports.append(f"{module}.{alias.name}" if module else alias.name)
    return imports


def analyse_file(
    file_path: Path,
    pages_base_url: str = None,
    docs_dir: Path = None,
) -> Optional[ActionNode]:
    """
    Parse a single Python file and return an ActionNode populated with all
    statically extractable information. Returns None if the file cannot be parsed.
    """
    _pages_base_url = (pages_base_url or PAGES_BASE_URL).rstrip("/")
    _docs_dir = docs_dir or DOCS_DIR
    source_code = file_path.read_text(encoding="utf-8", errors="replace")

    try:
        tree = ast.parse(source_code, filename=str(file_path))
    except SyntaxError as exc:
        print(f"  [WARN] Skipping {file_path.name}: SyntaxError — {exc}")
        return None

    visitor = _SlotAndActionVisitor()
    visitor.visit(tree)
    imports = _extract_imports(tree)

    rel_path = file_path.relative_to(REPO_ROOT).as_posix()
    module_name = rel_path.replace("/", ".").removesuffix(".py")

    # Derive doc URL and path from rel_path
    doc_rel = rel_path.removesuffix(".py")
    doc_url = f"{_pages_base_url}/{rel_path}?ref_type=heads"
    doc_path = _docs_dir / (doc_rel + ".md")

    node = ActionNode(
        file_path=file_path,
        rel_path=rel_path,
        module_name=module_name,
        class_name=visitor.class_name,
        action_name=visitor.action_name or visitor.class_name,
        input_slots=visitor.input_slots,
        output_slots=visitor.output_slots,
        slot_reads=sorted(set(visitor.slot_reads)),
        slot_writes=sorted(set(visitor.slot_writes)),
        follow_up_actions=visitor.follow_up_actions,
        imports=imports,
        source_code=source_code,
        doc_url=doc_url,
        doc_path=doc_path,
    )
    return node


# ---------------------------------------------------------------------------
# Dependency graph — cross-referencing
# ---------------------------------------------------------------------------

def build_dependency_graph(nodes: list[ActionNode]) -> dict[str, ActionNode]:
    """
    Given a list of ActionNodes (from Pass 1), cross-reference slot reads/writes
    and imports to populate the provides_slots_to, receives_slots_from, and
    depends_on_modules fields.

    Returns a dict keyed by rel_path for easy lookup.
    """
    graph: dict[str, ActionNode] = {n.rel_path: n for n in nodes}

    # Build a slot-to-writer map: slot_name → list of rel_paths that write it
    slot_writers: dict[str, list[str]] = {}
    for node in nodes:
        all_written = list(node.output_slots.keys()) + node.slot_writes
        for slot in set(all_written):
            slot_writers.setdefault(slot, []).append(node.rel_path)

    # Build a slot-to-reader map: slot_name → list of rel_paths that read it
    slot_readers: dict[str, list[str]] = {}
    for node in nodes:
        all_read = list(node.input_slots.keys()) + node.slot_reads
        for slot in set(all_read):
            slot_readers.setdefault(slot, []).append(node.rel_path)

    # Cross-reference: for each node, find who writes its inputs and who reads its outputs
    for node in nodes:
        # Who writes the slots this node reads?
        for slot in list(node.input_slots.keys()) + node.slot_reads:
            for writer_path in slot_writers.get(slot, []):
                if writer_path != node.rel_path:
                    writer_name = graph[writer_path].action_name or graph[writer_path].class_name
                    if writer_name not in node.receives_slots_from:
                        node.receives_slots_from.append(writer_name)

        # Who reads the slots this node writes?
        for slot in list(node.output_slots.keys()) + node.slot_writes:
            for reader_path in slot_readers.get(slot, []):
                if reader_path != node.rel_path:
                    reader_name = graph[reader_path].action_name or graph[reader_path].class_name
                    if reader_name not in node.provides_slots_to:
                        node.provides_slots_to.append(reader_name)

        # Module-level dependencies: which of our imports refer to other tracked files?
        # Imports from `from X import Y` are stored as `X.Y` — strip components from the
        # right until we find a matching file path (handles symbol names appended to module).
        for imp in node.imports:
            parts = imp.split(".")
            for i in range(len(parts), 0, -1):
                candidate = "/".join(parts[:i]) + ".py"
                if candidate in graph and candidate != node.rel_path:
                    dep_module = graph[candidate].module_name
                    if dep_module not in node.depends_on_modules:
                        node.depends_on_modules.append(dep_module)
                    break

    return graph


# ---------------------------------------------------------------------------
# GPT-5 client — Pass 2
# ---------------------------------------------------------------------------

def _build_prompt(node: ActionNode, graph: dict[str, ActionNode]) -> str:
    """
    Build the prompt sent to GPT-5 for a single action node.
    The prompt includes:
      - The full source code
      - The node's dependency context (inputs, outputs, links)
      - Summaries of directly related nodes
    """
    # Summarise related nodes to give GPT-5 context without sending all source code
    related_summaries = []

    related_paths = set()
    for rel in node.receives_slots_from + node.provides_slots_to:
        for path, n in graph.items():
            if n.action_name == rel or n.class_name == rel:
                related_paths.add(path)

    for path in list(related_paths)[:8]:   # cap at 8 to keep prompt manageable
        n = graph[path]
        related_summaries.append(
            f"- {n.action_name or n.class_name} ({n.rel_path})\n"
            f"  Doc URL:      {n.doc_url}\n"
            f"  Input slots:  {list(n.input_slots.keys()) + n.slot_reads}\n"
            f"  Output slots: {list(n.output_slots.keys()) + n.slot_writes}\n"
        )

    related_block = "\n".join(related_summaries) if related_summaries else "  (none identified)"

    prompt = textwrap.dedent(f"""
        You are a technical documentation writer for a Rasa action server.
        Your task is to generate comprehensive Markdown documentation for a single Python script.

        The documentation must go beyond a simple description. It must capture:
        1. What this action does (purpose and behaviour)
        2. All input slots it requires and WHERE they come from (which upstream action sets them)
        3. All output slots it sets and WHERE they go (which downstream actions use them)
        4. Prerequisites — what must have already happened before this action can run
        5. What it triggers or enables downstream
        6. Which shared utilities, controllers, or services it depends on
        7. Any important error handling or edge cases visible in the code

        Use the dependency context to write accurate cross-links using the provided doc URLs.
        Be precise and concise. Use Markdown tables where appropriate.
        Do NOT guess — if something is unclear from the code and context, say so.

        Additional rules:
        - Place the documentation URL ONLY as a `**Documentation:**` line directly under the `## Overview` heading — do not repeat it elsewhere.
        - If multiple output slots share identical downstream consumers, list the consumers once in a note below the table rather than repeating them in every row.
        - If a slot's producer or consumer cannot be determined from the provided context, write "Unknown — see [docs/index.md]({PAGES_BASE_URL}/)" instead of leaving it blank or guessing.
        - If this file does NOT define a Rasa Action class (e.g. it is a utility/helper module), replace the Input Slots and Output Slots sections with a single "## Functions" section documenting each public function: signature, purpose, parameters, return value, and side effects.

        ---

        ## File information

        - **File:** `{node.rel_path}`
        - **Class:** `{node.class_name}`
        - **Registered action name:** `{node.action_name}`
        - **Module:** `{node.module_name}`
        - **Documentation URL:** {node.doc_url}

        ---

        ## Declared slot dependencies (from @metadata decorator)

        **Input slots:**
        {json.dumps(node.input_slots, indent=2, default=str) if node.input_slots else "  (none declared)"}

        **Output slots:**
        {json.dumps(node.output_slots, indent=2, default=str) if node.output_slots else "  (none declared)"}

        ---

        ## Runtime slot access (from AST analysis)

        **Slots read at runtime (tracker.get_slot):** {node.slot_reads or "(none detected)"}
        **Slots written at runtime (SlotSet):**         {node.slot_writes or "(none detected)"}

        ---

        ## Action relationships

        **Receives slot values from:** {node.receives_slots_from or "(none)"}
        **Provides slot values to:**   {node.provides_slots_to or "(none)"}
        **Triggers (FollowUpAction):** {node.follow_up_actions or "(none)"}
        **Module imports:**            {node.imports}
        **Module dependencies (tracked files):** {node.depends_on_modules or "(none)"}

        ---

        ## Related actions (summaries)

        {related_block}

        ---

        ## Source code

        ```python
        {node.source_code}
        ```

        ---

        ## Required output format

        Generate a Markdown document with the following sections.
        Replace the section content with accurate information derived from the code and context above.

        # <ClassName> — <short one-line description>

        ## Overview
        **Documentation:** <doc_url>
        <2-3 sentence description of what this action does and its role in the system>

        ## Input Slots
        | Slot | Type | Set By | Notes |
        |------|------|--------|-------|
        | ... | ... | [ActionName](doc_url) or "Unknown — see [docs/index.md](...)" | ... |

        ## Output Slots
        | Slot | Type | Used By | Notes |
        |------|------|---------|-------|
        | ... | ... | [ActionName](doc_url) or "Unknown — see [docs/index.md](...)" | ... |

        *(If multiple slots share the same consumers, list consumers once as a note below the table.)*

        ## Prerequisites
        <List what must have already happened — upstream actions, non-null slot values, etc.>

        ## Downstream Effects
        <What does this action enable or trigger? What breaks if this action fails?>

        ## Dependencies
        | Module / Service | Role |
        |-----------------|------|
        | ... | ... |

        ## Error Handling
        <Describe any error cases, fallback behaviour, or edge cases visible in the code>

        ## Notes
        <Any additional remarks — performance, known limitations, or unclear behaviour>
    """).strip()

    return prompt


def generate_documentation_for_node(
    node: ActionNode,
    graph: dict[str, ActionNode],
    client: AzureOpenAI,
) -> str:
    """
    Call the Azure OpenAI deployment for a single ActionNode and return the
    generated Markdown string.
    """
    prompt = _build_prompt(node, graph)

    response = client.chat.completions.create(
        model=AZURE_DEPLOYMENT,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise, technical documentation writer. "
                    "You write clear Markdown documentation for Python-based Rasa action server scripts. "
                    "You never fabricate information. You derive everything from the provided source code and context."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        max_completion_tokens=AZURE_MAX_TOKENS,
        timeout=300,  # 5 minutes per call 
    )

    choice = response.choices[0]
    if choice.finish_reason == "length":
        print(
            f"    [WARN] Response truncated (finish_reason=length) for {node.rel_path}. "
            f"Consider reducing prompt size or increasing AZURE_MAX_TOKENS."
        )

    return choice.message.content.strip(), response.usage


# ---------------------------------------------------------------------------
# Documentation writer
# ---------------------------------------------------------------------------

def write_doc_file(node: ActionNode, markdown: str) -> None:
    """Write the generated Markdown to the appropriate /docs path."""
    node.doc_path.parent.mkdir(parents=True, exist_ok=True)
    node.doc_path.write_text(markdown, encoding="utf-8")
    print(f"  [DOC]    Written → {node.doc_path.relative_to(REPO_ROOT).as_posix()}")


def inject_docs_comment(node: ActionNode, dry_run: bool) -> None:
    """
    Ensure line 1 of the source file is a '# docs: <url>' comment.

    - If the comment already exists (matching the prefix), it is updated in-place.
    - If it does not exist, it is prepended.
    - In dry-run mode, the change is only printed, not applied.
    """
    docs_line = f"{DOCS_COMMENT_PREFIX} {node.doc_url}\n"
    lines = node.source_code.splitlines(keepends=True)

    if lines and lines[0].startswith(DOCS_COMMENT_PREFIX):
        if lines[0] == docs_line:
            return  # Already correct, nothing to do
        action = "UPDATE"
        lines[0] = docs_line
    else:
        action = "INJECT"
        lines.insert(0, docs_line)

    new_source = "".join(lines)

    if dry_run:
        print(f"  [DRY-RUN] Would {action} # docs comment in {node.rel_path}")
    else:
        node.file_path.write_text(new_source, encoding="utf-8")
        print(f"  [COMMENT] {action}ED # docs comment → {node.rel_path}")


# ---------------------------------------------------------------------------
# Index + Mermaid diagram generator
# ---------------------------------------------------------------------------

def generate_index(graph: dict[str, ActionNode]) -> str:
    """
    Generate an index.md containing:
      - A project overview table linking to every action's documentation
      - A Mermaid dependency diagram showing slot-based connections
    """
    lines = [
        "# rasa-action-server-poc — Documentation Index",
        "",
        "This index is auto-generated by `generate_docs.py`. Do not edit manually.",
        "",
        "## All Actions",
        "",
        "| Action | Class | File | Docs |",
        "|--------|-------|------|------|",
    ]

    for rel_path, node in sorted(graph.items()):
        action = node.action_name or node.class_name or node.module_name
        cls = node.class_name or "—"
        file_link = f"[{node.rel_path}]({PAGES_BASE_URL}/{node.rel_path})"
        doc_link = f"[docs]({node.doc_url})"
        lines.append(f"| `{action}` | `{cls}` | {file_link} | {doc_link} |")

    lines += [
        "",
        "---",
        "",
        "## Dependency Diagram",
        "",
        "Arrows represent slot-based dependencies: **A → B** means A sets a slot that B reads.",
        "",
        "```mermaid",
        "graph TD",
    ]

    added_edges = set()
    for rel_path, node in graph.items():
        src_label = (node.action_name or node.class_name or node.module_name).replace(
            " ", "_"
        )

        for target_name in node.provides_slots_to:
            tgt_label = target_name.replace(" ", "_")
            edge = (src_label, tgt_label)
            if edge not in added_edges:
                lines.append(f'    {src_label} --> {tgt_label}')
                added_edges.add(edge)

        for target_name in node.follow_up_actions:
            tgt_label = target_name.replace(" ", "_")
            edge = (src_label, tgt_label)
            if edge not in added_edges:
                lines.append(f'    {src_label} -->|triggers| {tgt_label}')
                added_edges.add(edge)

    lines += [
        "```",
        "",
        "---",
        "",
        f"*Generated automatically. Base URL: {PAGES_BASE_URL}*",
    ]

    return "\n".join(lines)


def write_index(graph: dict[str, ActionNode], dry_run: bool, docs_dir: Path = None) -> None:
    docs_dir = docs_dir or DOCS_DIR
    index_content = generate_index(graph)
    index_path = docs_dir / "index.md"
    rel_label = index_path.relative_to(REPO_ROOT).as_posix()

    if dry_run:
        print(f"  [DRY-RUN] Would write index → {rel_label}")
    else:
        docs_dir.mkdir(parents=True, exist_ok=True)
        index_path.write_text(index_content, encoding="utf-8")
        print(f"  [INDEX]  Written → {rel_label}")


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def run(
    dry_run: bool = False,
    single_file: Optional[str] = None,
    poc_only: bool = False,
    force: bool = False,
) -> None:
    """
    Main entry point for the documentation generator.

    Args:
        dry_run:     If True, generate docs but do not modify source files or write to /docs.
        single_file: If set, only process this one file (relative or absolute path).
        poc_only:    If True, restrict scope to POC action files and write docs to docs/poc/.
    """
    api_key = os.environ.get("AZURE_OPENAI_API_KEY")
    if not dry_run and not os.environ.get("DOCS_BASE_URL"):
        print("[WARN] DOCS_BASE_URL is not set — doc links will point to localhost:8000")

    start_time = time.monotonic()
    if not dry_run:
        if not api_key:
            print("[ERROR] AZURE_OPENAI_API_KEY environment variable is not set.")
            sys.exit(1)
        client = AzureOpenAI(
            api_version=AZURE_API_VERSION,
            azure_endpoint=AZURE_ENDPOINT,
            api_key=api_key,
        )
    else:
        client = None

    # Use local variables to avoid mutating module-level globals
    docs_dir = DOCS_DIR
    pages_base_url = os.environ.get("DOCS_BASE_URL", DEFAULT_PAGES_BASE_URL).rstrip("/")

    if poc_only:
        docs_dir = REPO_ROOT / "docs" / "poc"
        pages_base_url = pages_base_url.rstrip("/") + "/poc"

    print("=" * 60)
    print("rasa-action-server-poc — Documentation Generator")
    print(f"Config:   {REPO_ROOT / 'docgen.yml'} ({'loaded' if (REPO_ROOT / 'docgen.yml').exists() else 'not found — using defaults'})")
    print(f"Mode:     {'DRY RUN (no source files will be modified)' if dry_run else 'FULL RUN'}")
    print(f"Scope:    {'POC only (actions/action_alpha|gamma|delta_* + utils/)' if poc_only else 'Full codebase'}")
    print(f"Model:    {AZURE_DEPLOYMENT} (Azure OpenAI)")
    print(f"Base URL: {pages_base_url}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Pass 1: File discovery + AST analysis
    # ------------------------------------------------------------------
    print("\n[PASS 1] Discovering and analysing files...")

    eligible_files = discover_files(single_file, poc_only=poc_only)
    if not eligible_files:
        print("[ERROR] No eligible Python files found.")
        sys.exit(1)

    print(f"  Found {len(eligible_files)} eligible file(s).")

    nodes: list[ActionNode] = []
    for file_path in eligible_files:
        node = analyse_file(file_path, pages_base_url=pages_base_url, docs_dir=docs_dir)
        if node:
            nodes.append(node)
            print(f"  [AST]    {node.rel_path}  →  {node.action_name or node.class_name}")

    print(f"\n  Successfully analysed {len(nodes)} file(s).")

    # ------------------------------------------------------------------
    # Pass 1c: Handle deletions and filter unchanged/already-documented files
    # ------------------------------------------------------------------
    if not single_file:
        # Step 1 — delete docs for files removed in the last commit
        deleted_files = _get_git_deleted_files()
        if deleted_files:
            relevant_deleted = [
                p for p in sorted(deleted_files)
                if any(p.startswith(f"{folder}/") for folder in SCAN_FOLDERS)
            ]
            if relevant_deleted:
                print(f"\n[CLEANUP] Removing docs for {len(relevant_deleted)} deleted file(s)...")
                for rel_path in relevant_deleted:
                    _delete_doc_file(rel_path, docs_dir, dry_run=dry_run)

        # Step 2 — skip unchanged files that already have a # docs: comment
        if not force:
            changed_files = _get_git_changed_files()
            if changed_files is None:
                print("[INFO] Git diff unavailable — processing all files.")
            else:
                before = len(nodes)
                nodes = [
                    n for n in nodes
                    if not _has_docs_comment(n.file_path) or n.rel_path in changed_files
                ]
                skipped = before - len(nodes)
                if skipped:
                    print(f"\n[FILTER] {len(nodes)} file(s) need documentation "
                          f"({skipped} skipped — unchanged and already documented).")
                else:
                    print(f"\n[FILTER] All {len(nodes)} file(s) need documentation.")
        else:
            print("\n[FILTER] --force flag set — processing all files.")

        if not nodes:
            print("\n[INFO] Nothing to do — all files are up to date.")
            return

    # ------------------------------------------------------------------
    # Pass 1c: Build dependency graph
    # ------------------------------------------------------------------
    print("\n[PASS 1b] Building dependency graph...")
    graph = build_dependency_graph(nodes)

    total_edges = sum(
        len(n.provides_slots_to) + len(n.receives_slots_from) + len(n.follow_up_actions)
        for n in nodes
    )
    print(f"  Graph built: {len(nodes)} nodes, ~{total_edges} relationship edges.")

    # ------------------------------------------------------------------
    # Pass 2: GPT-5 documentation generation
    # ------------------------------------------------------------------
    print("\n[PASS 2] Generating documentation with GPT-5...")

    total_input_tokens  = 0
    total_output_tokens = 0

    if dry_run:
        for i, node in enumerate(nodes, 1):
            print(f"  [{i}/{len(nodes)}] {node.rel_path}")
            print(f"    [DRY-RUN] Would call Azure OpenAI for → {node.rel_path}")
            print(f"    [DRY-RUN] Would write → {node.doc_path.relative_to(REPO_ROOT).as_posix()}")
            inject_docs_comment(node, dry_run=dry_run)
    else:
        token_lock = threading.Lock()

        def _process_node(node: ActionNode):
            for attempt in range(1, 3):
                try:
                    markdown, usage = generate_documentation_for_node(node, graph, client)
                    return node, markdown, usage
                except Exception as exc:
                    print(f"    [ERROR] [{node.rel_path}] Attempt {attempt}/2 failed: {exc}")
                    if attempt == 2:
                        print(f"    [SKIP]  [{node.rel_path}] Could not generate docs.")
            return node, None, None

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(_process_node, node): node for node in nodes}
            completed = 0
            for future in as_completed(futures):
                completed += 1
                node, markdown, usage = future.result()
                print(f"  [{completed}/{len(nodes)}] {node.rel_path}")

                if markdown is None:
                    continue

                if usage:
                    in_tok  = usage.prompt_tokens
                    out_tok = usage.completion_tokens
                    with token_lock:
                        total_input_tokens  += in_tok
                        total_output_tokens += out_tok
                        run_in_cost  = total_input_tokens  / 1_000_000 * PRICE_INPUT_PER_M
                        run_out_cost = total_output_tokens / 1_000_000 * PRICE_OUTPUT_PER_M
                    print(f"    [COST]   in={in_tok} out={out_tok} | "
                          f"running total: {total_input_tokens}in / {total_output_tokens}out "
                          f"= ${run_in_cost + run_out_cost:.4f}")

                write_doc_file(node, markdown)
                inject_docs_comment(node, dry_run=dry_run or poc_only)

    # ------------------------------------------------------------------
    # Write index
    # ------------------------------------------------------------------
    print("\n[INDEX] Generating dependency index and Mermaid diagram...")
    write_index(graph, dry_run=dry_run, docs_dir=docs_dir)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    elapsed = int(time.monotonic() - start_time)
    if dry_run:
        print(f"DRY RUN complete. {len(nodes)} file(s) analysed. No files were modified.")
    else:
        final_in_cost  = total_input_tokens  / 1_000_000 * PRICE_INPUT_PER_M
        final_out_cost = total_output_tokens / 1_000_000 * PRICE_OUTPUT_PER_M
        print(f"Done. Documentation for {len(nodes)} file(s) written to docs/")
        print(f"")
        print(f"Token usage:")
        print(f"  Input  tokens : {total_input_tokens:>8,}  x  ${PRICE_INPUT_PER_M:.2f}/1M  =  ${final_in_cost:.5f}")
        print(f"  Output tokens : {total_output_tokens:>8,}  x  ${PRICE_OUTPUT_PER_M:.2f}/1M  =  ${final_out_cost:.5f}")
        print(f"  Total cost    :                          ${final_in_cost + final_out_cost:.4f}")
    print(f"Elapsed time  : {elapsed}s")
    print(f"Docs base URL : {pages_base_url}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate LLM-powered documentation for a Rasa action server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            Examples:
              python generate_docs.py
              python generate_docs.py --dry-run
              python generate_docs.py --file actions/action_example.py
              python generate_docs.py --dry-run --file actions/action_example.py

            Environment variables:
              AZURE_OPENAI_API_KEY   (required) Your Azure OpenAI API key
              DOCS_BASE_URL          (optional) Override the GitLab Pages base URL
        """),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Generate documentation output without modifying any source files or writing to /docs.",
    )
    parser.add_argument(
        "--file",
        metavar="PATH",
        default=None,
        help="Process a single file instead of the full codebase (relative or absolute path).",
    )
    parser.add_argument(
        "--poc",
        action="store_true",
        default=False,
        help=(
            "Restrict scan to POC action files (action_alpha_*, action_gamma_*, action_delta_*) "
            "and utils/. Documentation is written to docs/poc/ instead of docs/."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Regenerate docs for all files regardless of git diff or existing # docs: comments.",
    )

    args = parser.parse_args()
    run(dry_run=args.dry_run, single_file=args.file, poc_only=args.poc, force=args.force)


if __name__ == "__main__":
    main()
