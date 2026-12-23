# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Hold pull requests to the rules of this repository.

    python scripts/pr_rules.py check 17
    python scripts/pr_rules.py clean 17

`check` looks at the commits, the changed files and the description. It fails if a commit credits
Claude, if a changed method was not compared with its sources, or if results and default settings
come without a sweep. `clean` removes generated footers and claude.ai links from the description
and from the owner's comments and reviews.

It only sees what the pull request says, so it can tell that a comparison is missing, not that it is
wrong. The standard library is enough, because `clean` runs with a token that can write.
"""

import ast
import json
import os
import re
import shlex
import subprocess
import sys
from argparse import ArgumentParser
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

METHOD_PATHS = (
    "src/jepalib/variants/",
    "src/jepalib/nn/",
    "src/jepalib/training/",
    "src/jepalib/benchmark/protocol.py",
)
SETTINGS_FILES = ("config.py", "recipe.py", "protocol.py")
COMPARISON = ("Paper", "Official code", "Other implementation", "Compared", "Differences")
FIELDS = {
    "Checked against": (*COMPARISON, "Not checked"),
    "Tuning": ("Sweep", "Confirmed on seeds", "Best", "Not tuned"),
}
SWEEP_SEEDS = 3
SWEEP_TRIALS = 20

CLAUDE_NAME = re.compile(r"claude(\[bot\]|\s+(code|opus|sonnet|haiku|fable)\b.*)?", re.IGNORECASE)
CLAUDE_EMAIL = re.compile(r"@anthropic\.com$|^(\d+\+)?claude(\[bot\])?@", re.IGNORECASE)
TRAILER = re.compile(
    r"^\s*[\w-]+-by:\s*(?P<name>[^<]*?)\s*(<(?P<email>[^>]*)>)?\s*$", re.IGNORECASE
)
CREDIT_LINE = re.compile(
    r"^\s*claude-session:|^[\W_]*generated (by|with)\b.*\bclaude\b|https?://claude\.ai\b",
    re.IGNORECASE,
)

FOOTER = re.compile(
    r"^[\W_]*generated (by|with)\b.*\bclaude\b"
    r"|^[\W_]*requested by\b.*(\*\*|claude\.ai/)"
    r"|^\s*claude-session:"
    r"|^\s*[<(]?https?://claude\.ai/\S*\s*$",
    re.IGNORECASE,
)
CLAUDE_LINK = re.compile(r"\[(?P<text>[^\]]*)\]\(https?://claude\.ai/[^)]*\)", re.IGNORECASE)
CLAUDE_URL = re.compile(r"<?https?://claude\.ai/[^\s)>\]]*>?", re.IGNORECASE)

FIELD = re.compile(r"^[-*]\s+\**(?P<name>[A-Z][\w ]*?)\**:\**\s*(?P<value>.*)$")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
LINK = re.compile(r"https?://\S+")
JSON_BLOCK = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True, slots=True, kw_only=True)
class Commit:
    """Who a commit names, and what it says."""

    sha: str
    author: tuple[str, str]
    committer: tuple[str, str]
    message: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Change:
    """One changed file of a pull request.

    Attributes:
        path: Path in the repository.
        added: Lines that the pull request adds.
        code_changed: Whether more than comments, docstrings and formatting changed.
    """

    path: str
    added: tuple[str, ...]
    code_changed: bool


def is_claude(name: str, email: str) -> bool:
    """Tell whether a Git identity is Claude. A person called Claude Dupont is not."""
    return bool(CLAUDE_NAME.fullmatch(name.strip()) or CLAUDE_EMAIL.search(email.strip()))


def find_credits(commit: Commit) -> list[str]:
    """List every place where a commit credits Claude.

    Args:
        commit: Commit to look at.

    Returns:
        One sentence per problem, empty if the commit is fine.
    """
    problems = [
        f"commit {commit.sha[:7]}: the {role} is {name} <{email}>"
        for role, (name, email) in (("author", commit.author), ("committer", commit.committer))
        if is_claude(name, email)
    ]
    for line in commit.message.splitlines():
        trailer = TRAILER.match(line)
        credited = trailer and is_claude(trailer["name"], trailer["email"] or "")
        if credited or CREDIT_LINE.search(line):
            problems.append(f"commit {commit.sha[:7]}: the message says '{line.strip()}'")
    return problems


def clean_text(text: str) -> str:
    """Remove generated footers and claude.ai links from Markdown.

    Args:
        text: Description, comment or review.

    Returns:
        The text without them, or the same text if there were none.
    """
    kept: list[str] = []
    for line in text.splitlines():
        trailer = TRAILER.match(line)
        if FOOTER.search(line) or (trailer and is_claude(trailer["name"], trailer["email"] or "")):
            while kept and kept[-1].strip() in {"", "---"}:
                kept.pop()
            continue
        kept.append(CLAUDE_URL.sub("", CLAUDE_LINK.sub(r"\g<text>", line)))
    return text if kept == text.splitlines() else "\n".join(kept).strip()


def read_section(body: str, title: str) -> dict[str, str] | None:
    """Read the `- Name: value` lines under a second-level heading.

    Args:
        body: Description of a pull request.
        title: Text of the heading, one of FIELDS.

    Returns:
        Values by lowercase name, or None if the section is missing. Lines that follow a field
        belong to it, and a repeated field collects all its values.
    """
    body = COMMENT.sub("", body).replace("\r\n", "\n")
    match = re.search(
        rf"^##[ \t]+{re.escape(title)}[ \t]*\n(.*?)(?=^##?[ \t]|\Z)",
        body,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if match is None:
        return None
    names = {name.lower() for name in FIELDS[title]}
    values: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in match[1].splitlines():
        found = FIELD.match(line)
        if found and found["name"].lower() in names:
            current = values.setdefault(found["name"].lower(), [])
            current.append(found["value"])
        elif current is not None:
            current.append(line)
    return {name: "\n".join(lines).strip() for name, lines in values.items()}


def check_comparison(body: str) -> list[str]:
    """Check that a changed method was compared with its sources.

    Args:
        body: Description of the pull request.

    Returns:
        One sentence per missing piece.
    """
    fields = read_section(body, "Checked against")
    if fields is None:
        return ["this changes how a method works, so it needs a '## Checked against' section"]
    problems = [
        f"'Checked against' has no '{name}'" for name in COMPARISON if not fields.get(name.lower())
    ]
    if not fields.get("not checked"):
        problems.append("'Checked against' has no 'Not checked', write 'nothing' if that is true")
    for name in ("Paper", "Official code", "Other implementation"):
        value = fields.get(name.lower(), "")
        if value and not LINK.search(value) and not re.match(r"none\b.{10,}", value, re.I | re.S):
            problems.append(f"'{name}' needs a link, or 'none' and the reason")
    compared = fields.get("compared", "")
    if compared and not re.search(r"\d", compared):
        problems.append("'Compared' needs the numbers of both sides")
    return problems


def check_tuning(body: str) -> list[str]:
    """Check that results and settings come from a sweep, or say that they do not.

    Args:
        body: Description of the pull request.

    Returns:
        One sentence per problem.
    """
    fields = read_section(body, "Tuning")
    if fields is None:
        return ["this changes results or default settings, so it needs a '## Tuning' section"]
    if reason := fields.get("not tuned"):
        return [] if len(reason) >= 10 else ["'Not tuned' needs the reason"]

    problems: list[str] = []
    commands = fields.get("sweep", "").replace("\\\n", " ")
    sweeps = [line for line in commands.splitlines() if "jepalib sweep" in line]
    if not sweeps:
        problems.append("'Sweep' needs the `jepalib sweep` command, one line per variant")
    trials = {read_flag(line, "num_trials", SWEEP_TRIALS) for line in sweeps}
    if len(trials) > 1:
        problems.append("the sweeps have different numbers of trials, so they cannot be compared")
    if any(read_flag(line, "val_split", "") != "dev" for line in sweeps):
        problems.append("the sweep has to rank on the dev split: --val_split dev")

    confirmed = {int(seed) for seed in re.findall(r"\d+", fields.get("confirmed on seeds", ""))}
    if not confirmed:
        problems.append("'Confirmed on seeds' needs the seeds of the final runs")
    for line in sweeps:
        first = int(read_flag(line, "seed", 0))
        searched = set(range(first, first + int(read_flag(line, "seeds", SWEEP_SEEDS))))
        if reused := sorted(confirmed & searched):
            problems.append(f"the sweep already used seeds {reused}, confirm on new ones")

    results = [read_json(block) for block in JSON_BLOCK.findall(fields.get("best", ""))]
    if len(results) < max(len(sweeps), 1) or not all(map(is_sweep_result, results)):
        problems.append("'Best' needs the sweep.json of every sweep in a ```json block")
    return problems


def read_flag[T: (str, int)](command: str, name: str, default: T) -> T:
    """Read the value of a flag from a command line.

    Args:
        command: Command, possibly inside Markdown code marks.
        name: Name of the flag without dashes.
        default: Value if the flag is missing or has no usable value.

    Returns:
        The value, converted to the type of the default.
    """
    match = re.search(rf"--{name}[ =]+[\"']?([\w./-]+)", command)
    if match is None or (isinstance(default, int) and not match[1].isdecimal()):
        return default
    return type(default)(match[1])


def read_json(text: str) -> Any:
    """Parse JSON, or return None if it is broken."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def is_sweep_result(value: Any) -> bool:
    """Tell whether a value has the shape of the sweep.json that `jepalib sweep` writes."""
    if not isinstance(value, dict) or not isinstance(value.get("metrics"), dict):
        return False
    return bool(value.get("params")) and "knn_top1" in value["metrics"]


def changes_method(change: Change) -> bool:
    """Tell whether a change can alter how a variant learns."""
    return change.code_changed and change.path.startswith(METHOD_PATHS)


def reports_results(change: Change) -> bool:
    """Tell whether a change brings new results or settings that a sweep should have chosen."""
    path = PurePosixPath(change.path)
    if changes_method(change) and path.name in SETTINGS_FILES:
        return True
    if path.name == "results.json":
        return True
    is_text = path.suffix in {".md", ".typ"} and ".github" not in path.parts
    return is_text and any(re.search(r"\d\s?\\?%", line) for line in change.added)


def find_problems(commits: Iterable[Commit], changes: Iterable[Change], body: str) -> list[str]:
    """Apply every rule to a pull request.

    Args:
        commits: Commits that the pull request adds.
        changes: Files that it changes.
        body: Its description.

    Returns:
        One sentence per problem, empty if it follows the rules.
    """
    changes = list(changes)
    problems = [problem for commit in commits for problem in find_credits(commit)]
    if any(map(changes_method, changes)):
        problems += check_comparison(body)
    if any(map(reports_results, changes)):
        problems += check_tuning(body)
    return problems


def same_code(before: str, after: str) -> bool:
    """Tell whether two Python files only differ in comments, docstrings and formatting."""

    def parse(source: str) -> str:
        """Dump the syntax tree without docstrings."""
        tree = ast.parse(source)
        for node in ast.walk(tree):
            documented = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
            if isinstance(node, documented) and ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:]
        return ast.dump(tree)

    try:
        return parse(before) == parse(after)
    except SyntaxError:
        return False


def git(*arguments: str, check: bool = True) -> str:
    """Run Git and return what it prints."""
    result = subprocess.run(["git", *arguments], capture_output=True, text=True, check=check)
    return result.stdout


def read_commits(base: str, head: str) -> list[Commit]:
    """Read the commits that a branch adds.

    Args:
        base: Revision that the branch goes into.
        head: Last commit of the branch.

    Returns:
        The commits, newest first.
    """
    log = git("log", "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e", f"{base}..{head}")
    commits = []
    for entry in log.split("\x1e"):
        if entry.strip():
            sha, author, author_email, committer, committer_email, message = entry.split("\x1f")
            commits.append(
                Commit(
                    sha=sha.strip(),
                    author=(author, author_email),
                    committer=(committer, committer_email),
                    message=message,
                )
            )
    return commits


def read_changes(base: str, head: str) -> list[Change]:
    """Read the files that a branch changes.

    Args:
        base: Revision that the branch goes into.
        head: Last commit of the branch.

    Returns:
        The changes since the branch left the base.
    """
    start = git("merge-base", base, head).strip()
    names = git("diff", "--name-only", "--no-renames", "-z", start, head)
    changes = []
    for path in filter(None, names.split("\0")):
        diff = git("diff", "--no-renames", "--unified=0", start, head, "--", path)
        sources = [git("show", f"{revision}:{path}", check=False) for revision in (start, head)]
        changes.append(
            Change(
                path=path,
                added=tuple(
                    line[1:]
                    for line in diff.splitlines()
                    if line.startswith("+") and not line.startswith("+++ ")
                ),
                code_changed=path.endswith(".py") and not same_code(*sources),
            )
        )
    return changes


def call_github(path: str, method: str = "GET", fields: Mapping[str, str] | None = None) -> Any:
    """Call the GitHub API for this repository with the gh command line.

    Args:
        path: Path below the repository.
        method: HTTP method.
        fields: Body of the request, or None.

    Returns:
        The decoded answer. Lists are joined over all pages.
    """
    url = f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"
    command = ["gh", "api", url, "--method", method]
    command += ["--input", "-"] if fields else ["--paginate", "--slurp"]
    result = subprocess.run(
        command,
        input=json.dumps(fields) if fields else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{shlex.join(command)}: {result.stderr.strip()}")
    answer = json.loads(result.stdout)
    if fields:
        return answer
    if answer and isinstance(answer[0], list):
        return [item for page in answer for item in page]
    return answer[0]


def check(number: int) -> list[str]:
    """Check a pull request whose commits are available locally.

    Args:
        number: Number of the pull request.

    Returns:
        One sentence per problem.
    """
    pull = call_github(f"pulls/{number}")
    base, head = f"origin/{pull['base']['ref']}", pull["head"]["sha"]
    return find_problems(read_commits(base, head), read_changes(base, head), pull["body"] or "")


def clean(number: int) -> list[str]:
    """Clean everything the owner of the repository wrote on a pull request.

    Args:
        number: Number of the pull request.

    Returns:
        The API path of every text that changed.
    """
    owner = os.environ["GITHUB_REPOSITORY"].partition("/")[0]
    texts = [
        (f"issues/comments/{item['id']}", "PATCH", item)
        for item in call_github(f"issues/{number}/comments")
    ]
    texts += [
        (f"pulls/comments/{item['id']}", "PATCH", item)
        for item in call_github(f"pulls/{number}/comments")
    ]
    texts += [
        (f"pulls/{number}/reviews/{item['id']}", "PUT", item)
        for item in call_github(f"pulls/{number}/reviews")
    ]
    texts.append((f"pulls/{number}", "PATCH", call_github(f"pulls/{number}")))

    changed = []
    for path, method, item in texts:
        before = item["body"] or ""
        after = clean_text(before)
        if item["user"] and item["user"]["login"] == owner and after != before:
            call_github(path, method, {"body": after})
            changed.append(path)
    return changed


def main() -> None:
    """Parse the command line and run one command."""
    parser = ArgumentParser(description="Hold pull requests to the rules of this repository.")
    parser.add_argument("command", choices=("check", "clean"))
    parser.add_argument("number", type=int, help="number of the pull request")
    args = parser.parse_args()

    if args.command == "clean":
        for path in clean(args.number):
            print(f"cleaned {path}")
        return
    problems = check(args.number)
    for problem in problems:
        print(f"::error::{problem}" if os.environ.get("GITHUB_ACTIONS") else problem)
    if problems:
        sys.exit("The rules are under Development in README.md.")
    print("follows the rules")


if __name__ == "__main__":
    main()
