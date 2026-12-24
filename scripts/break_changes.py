"""Break the changed Python code on purpose and list the breaks that no test notices.

uv run python scripts/break_changes.py origin/main

Every changed statement, decorator and context manager is removed, every changed condition,
comparison and calculation is turned around, every changed loop gets nothing to loop over, every
changed match and default value gets None, and every changed number, True and False gets another
value, one at a time. Left alone are the tests, deleted code, imports, base classes, type
annotations, `frozen=True`, `slots=True`, `kw_only=True`, `final`, `overload`, `override`,
`with ... as name`, calls of the logger, `%` and assert statements, because an assert only states
what is always true, and `%` also formats texts.

Each broken copy has to make a test fail. A test run that does not finish or dies proves nothing,
and neither does a break that leaves no valid Python.
Breaks that no test can notice are listed in tests/accepted_breaks.toml, with the reason. An entry
only counts in the change that adds it. A line such as `size: int` is a statement like any other,
because a dataclass makes a field of it. Where it only informs the type checker, it needs an entry.

Written for Linux and macOS, so far only tried on Linux.
"""

import ast
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue

ACCEPTED = "tests/accepted_breaks.toml"
NOT_NOTICED = "not noticed"
MEMORY = 3 * 2**30
STATEMENTS = (
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Return,
    ast.Raise,
    ast.Delete,
    ast.Break,
    ast.Continue,
)
COMPARISONS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.GtE,
    ast.GtE: ast.Lt,
    ast.Gt: ast.LtE,
    ast.LtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}
CALCULATIONS: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Mult,
    ast.Pow: ast.Mult,
    ast.MatMult: ast.Mult,
    ast.BitAnd: ast.BitOr,
    ast.BitOr: ast.BitAnd,
    ast.BitXor: ast.BitOr,
    ast.LShift: ast.RShift,
    ast.RShift: ast.LShift,
}
SIGNS = (ast.Not, ast.USub, ast.Invert)
TYPING_DECORATORS = ("final", "overload", "override")


@dataclass
class Break:
    """One deliberate mistake in a file.

    Attributes:
        file: Path of the file, relative to the repository.
        lines: Lines of the code that is replaced.
        start: Where that code starts, in bytes.
        end: Where that code ends, in bytes.
        old: The code that is replaced, on one line.
        new: The wrong code that takes its place.
    """

    file: str
    lines: range
    start: int
    end: int
    old: str
    new: str

    def __str__(self) -> str:
        """Describe the break the way the list of accepted breaks names it."""
        return f"{self.old} -> {self.new}"

    def apply(self, source: bytes) -> bytes:
        """Put the mistake into the source of the file."""
        return source[: self.start] + self.new.encode() + source[self.end :]


def git(repo: Path, *arguments: str) -> bytes:
    """Run a git command and return what it prints."""
    return subprocess.check_output(["git", *arguments], cwd=repo)


def changed_lines(repo: Path, base: str, head: str) -> dict[str, set[int]]:
    """Find the lines of Python code, tests aside, that a branch adds or edits.

    Args:
        repo: The repository.
        base: Branch or commit to compare with.
        head: The commit to check.

    Returns:
        The line numbers in the checked commit, by file.
    """
    options = ["--text", "--no-color", "--no-ext-diff", "--dst-prefix=b/", "--find-renames", "-U0"]
    commits = ["--inter-hunk-context=0", "--diff-filter=d", f"{base}...{head}"]
    diff = git(
        repo, "-c", "core.quotePath=false", "diff", *options, *commits, "--", "*.py", ":!tests"
    ).decode()
    changed: dict[str, set[int]] = defaultdict(set)
    for name, start, count in re.findall(
        r"^\+\+\+ b/(.+?)\t?$|^@@ .*?\+(\d+)(?:,(\d+))? @@", diff, re.M
    ):
        if name:
            file = name
        else:
            changed[file] |= set(range(int(start), int(start) + int(count or 1)))
    return changed


def breakable(node: ast.AST) -> Iterator[ast.AST]:
    """Yield a node of the syntax tree and all below it, but nothing that is left alone."""
    match node:
        case ast.Assert() | ast.TypeAlias() | ast.TypeVar():
            return
        case ast.keyword("frozen" | "slots" | "kw_only", ast.Constant(True)):
            return
        case ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id="logger")))):
            return
    yield node
    types = (getattr(node, "annotation", None), getattr(node, "returns", None))
    for child in ast.iter_child_nodes(node):
        if child not in types:
            yield from breakable(child)


def replacements(node: ast.AST) -> Iterator[tuple[ast.expr | ast.stmt | ast.pattern, str]]:
    """Yield the code to replace, and its replacement, for one node of the syntax tree."""
    match node:
        case ast.Expr(value=ast.Call() | ast.Await() | ast.Yield() | ast.YieldFrom()):
            yield node, "pass"
        case ast.stmt() if isinstance(node, STATEMENTS):
            yield node, "pass"
        case ast.Compare(left=left, ops=ops, comparators=comparators):
            for index, operator in enumerate(ops):
                wrong = [*ops[:index], COMPARISONS[type(operator)](), *ops[index + 1 :]]
                yield node, f"({ast.unparse(ast.Compare(left, wrong, comparators))})"
        case ast.BoolOp(op=operator, values=values):
            swapped = ast.And() if isinstance(operator, ast.Or) else ast.Or()
            yield node, f"({ast.unparse(ast.BoolOp(swapped, values))})"
        case ast.BinOp(left=left, op=operator, right=right) if type(operator) in CALCULATIONS:
            wrong_operator = CALCULATIONS[type(operator)]()
            yield node, f"({ast.unparse(ast.BinOp(left, wrong_operator, right))})"
        case ast.UnaryOp(op=operator, operand=operand):
            if isinstance(operator, SIGNS) and not isinstance(operand, ast.Constant):
                yield node, f"({ast.unparse(operand)})"
        case ast.Constant(value=bool() as value):
            yield node, str(not value)
        case ast.Constant(value=int() | float() as value):
            yield node, str(2 * value + 1)
        case (
            ast.For(iter=part)
            | ast.AsyncFor(iter=part)
            | ast.comprehension(iter=part)
            | ast.ExceptHandler(type=ast.expr() as part)
        ):
            yield part, "()"
        case ast.Match(subject=subject):
            yield subject, "None"
        case ast.arguments(defaults=defaults, kw_defaults=kw_defaults):
            for default in (*defaults, *kw_defaults):
                match default:
                    case None | ast.Constant(value=None | bool() | int() | float()):
                        continue
                yield default, "None"
        case ast.withitem(context_expr=part, optional_vars=None):
            yield part, "__import__('contextlib').nullcontext()"
        case ast.match_case(pattern=pattern, guard=None):
            yield pattern, "'no match'"
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            for decorator in node.decorator_list:
                if ast.unparse(decorator).split(".")[-1] not in TYPING_DECORATORS:
                    yield decorator, "(lambda made: made)"
    conditions: list[ast.expr] = []
    match node:
        case ast.If(test=test) | ast.While(test=test) | ast.IfExp(test=test):
            conditions = [test]
        case ast.match_case(guard=ast.expr() as guard):
            conditions = [guard]
        case ast.comprehension(ifs=ifs):
            conditions = ifs
    for condition in conditions:
        match condition:
            case ast.Compare(ops=[_]) | ast.UnaryOp(op=ast.Not()):
                continue
        yield condition, f"(not ({ast.unparse(condition)}))"


def find_breaks(file: str, source: bytes) -> list[Break]:
    """List every way to break a file.

    Args:
        file: Path of the file, relative to the repository.
        source: Its content.

    Returns:
        The breaks, in the order of the lines.
    """
    offsets = [0]
    for text in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(text))
    found = []
    for node in breakable(ast.parse(source)):
        for part, new in replacements(node):
            last = part.end_lineno or part.lineno
            start = offsets[part.lineno - 1] + part.col_offset
            end = offsets[last - 1] + (part.end_col_offset or part.col_offset)
            old = " ".join(source[start:end].decode().split())
            found.append(Break(file, range(part.lineno, last + 1), start, end, old, new))
    return sorted(found, key=lambda item: item.start)


class Tests:
    """Copies of the repository in which breaks are tried."""

    def __init__(self, repo: Path, head: str, folder: Path, jobs: int) -> None:
        """Copy a commit once for every test run that goes on at the same time.

        Args:
            repo: The repository.
            head: The commit to check. The repository may move on to another one meanwhile.
            folder: Empty folder for the copies.
            jobs: Number of test runs at the same time.
        """
        self.repo = repo
        self.head = head
        self.copies: SimpleQueue[Path] = SimpleQueue()
        for index in range(jobs):
            copy = folder / str(index)
            git(folder, "clone", "-q", "--shared", str(repo), str(copy))
            self.copies.put(copy)
        self.timeout: float | None = None

    def run(self, file: str, item: Break | None = None) -> str | None:
        """Run the tests in a fresh copy, with or without a break.

        Args:
            file: The file to break. The tests that mention it run first.
            item: The break to put in.

        Returns:
            Why the run does not show that a test noticed something, or None if one did.
        """
        if item is not None:
            broken = item.apply(git(self.repo, "show", f"{self.head}:{file}"))
            try:
                compile(broken, file, "exec")
            except SyntaxError:
                return "the broken file is not valid Python"
        copy = self.copies.get()
        git(copy, "checkout", "--quiet", "--force", "--detach", self.head)
        git(copy, "clean", "-ffdxq")
        if item is not None:
            (copy / file).write_bytes(broken)
        about = Path(file).stem
        tests = sorted(copy.glob("tests/test_*.py"), key=lambda path: about not in path.read_text())
        command = [sys.executable, "-m", "pytest", "-qx", "-p", "no:cacheprovider"]
        with (
            copy.with_suffix(".log").open("w") as log,
            subprocess.Popen(
                [*command, *map(str, tests)],
                cwd=copy,
                env=os.environ | {"PYTHONPATH": str(copy / "src"), "OMP_NUM_THREADS": "1"},
                stdout=log,
                stderr=log,
                start_new_session=True,
            ) as process,
        ):
            try:
                code = process.wait(self.timeout)
                problem = NOT_NOTICED if code == 0 else None
                if code < 0:
                    problem = f"signal {-code} ended the tests"
            except subprocess.TimeoutExpired:
                problem = "the tests did not finish"
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        self.copies.put(copy)
        return problem


def accepted_breaks(repo: Path, base: str, head: str) -> Counter[tuple[str, str]]:
    """Read the breaks that a commit accepts, with a reason, and the base did not."""
    lists = []
    for commit in (head, git(repo, "merge-base", base, head).decode().strip()):
        listed = git(repo, "ls-tree", "--name-only", commit, ACCEPTED)
        text = git(repo, "show", f"{commit}:{ACCEPTED}").decode() if listed else ""
        entries = tomllib.loads(text).get("accepted", [])
        lists.append(Counter((e["file"], e["break"]) for e in entries if e["reason"].strip()))
    return lists[0] - lists[1]


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command line.

    Args:
        argv: Arguments, or None to read them from the process.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Branch or commit to compare the current commit with")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="Test runs at a time")
    parser.add_argument(
        "--patience",
        type=float,
        default=60,
        help="Seconds that a run may take longer than without a break",
    )
    args = parser.parse_args(argv)
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        del os.environ[name]
    resource.setrlimit(resource.RLIMIT_DATA, (MEMORY, MEMORY))
    repo = Path(git(Path(), "rev-parse", "--show-toplevel").decode().strip())
    if git(repo, "status", "--porcelain", "--untracked-files=normal"):
        raise SystemExit("Commit or put away the files that git status lists first.")

    head = git(repo, "rev-parse", "HEAD").decode().strip()
    accepted = accepted_breaks(repo, args.base, head)
    breaks = [
        item
        for file, lines in changed_lines(repo, args.base, head).items()
        for item in find_breaks(file, git(repo, "show", f"{head}:{file}"))
        if not lines.isdisjoint(item.lines)
    ]
    missed = excused = 0
    if breaks:
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.jobs) as pool:
            tests = Tests(repo, head, Path(folder), args.jobs)
            files = sorted({item.file for item in breaks})
            begin = time.monotonic()
            unbroken = (files * args.jobs)[: max(args.jobs, len(files))]
            if set(pool.map(tests.run, unbroken)) != {NOT_NOTICED}:
                logs = [log.read_text() for log in sorted(Path(folder).glob("*.log"))]
                raise SystemExit("\n".join(["The tests fail without any break.", *logs]))
            tests.timeout = args.patience + (time.monotonic() - begin)
            for item, problem in pool.map(lambda item: (item, tests.run(item.file, item)), breaks):
                if problem is None:
                    continue
                if accepted[item.file, str(item)]:
                    accepted[item.file, str(item)] -= 1
                    excused += 1
                    problem = "accepted"
                else:
                    missed += 1
                print(f"{item.file}:{item.lines[0]} {item} ({problem})")
    print(f"{len(breaks)} breaks, {missed} not noticed, {excused} accepted")
    raise SystemExit(bool(missed))


if __name__ == "__main__":
    main()
