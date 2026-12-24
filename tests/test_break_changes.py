import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "break_changes.py"
IDENTITY = ("-c", "user.name=test", "-c", "user.email=test@example.com")
BEFORE = "def old(a, b):\n    return a + b\n"
AFTER = BEFORE + "\n\ndef cost(hours, rate):\n    if hours > 10:\n        return 0\n"
AFTER += "    return hours * rate\n"
WEAK = "from lib import cost\n\n\ndef test_cost():\n    assert cost(2, 1) == 2\n"
STRONG = "from lib import cost\n\n\ndef test_cost():\n    assert cost(2, 3) == 6\n"
STRONG += "    assert cost(11, 3) == 0\n"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("break_changes", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def git(repo: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", *IDENTITY, *arguments], cwd=repo, text=True).strip()


def commit(repo: Path, **files: str) -> None:
    for name, content in files.items():
        path = repo / {"lib": "src/lib.py", "test": "tests/test_lib.py"}.get(name, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "change")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    commit(tmp_path, lib=BEFORE, test=WEAK, **{"tests/accepted_breaks.toml": "accepted = []\n"})
    git(tmp_path, "switch", "-qc", "change")
    return tmp_path


def run(
    repo: Path, jobs: int = 2, patience: int = 60, **env: str
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(SCRIPT),
        "main",
        "--jobs",
        str(jobs),
        "--patience",
        str(patience),
    ]
    home = {"HOME": str(repo / ".git"), "XDG_CONFIG_HOME": str(repo / ".git")}
    return subprocess.run(
        command, cwd=repo, capture_output=True, text=True, timeout=60, env=os.environ | home | env
    )


def test_breaks_that_no_test_notices_are_listed(repo: Path) -> None:
    commit(repo, lib=AFTER)
    result = run(repo)
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "src/lib.py:6 10 -> 21 (not noticed)",
        "src/lib.py:7 return 0 -> pass (not noticed)",
        "src/lib.py:7 0 -> 1 (not noticed)",
        "src/lib.py:8 hours * rate -> (hours / rate) (not noticed)",
        "6 breaks, 4 not noticed, 0 accepted",
    ]


def test_noticed_breaks_pass_and_leave_the_repository_alone(repo: Path) -> None:
    commit(repo, lib=AFTER, test=STRONG)
    result = run(repo)
    assert (result.returncode, result.stdout) == (0, "6 breaks, 0 not noticed, 0 accepted\n")
    assert (repo / "src/lib.py").read_text() == AFTER
    assert git(repo, "status", "--porcelain") == ""


def test_uncommitted_files_are_refused(repo: Path) -> None:
    commit(repo, lib=AFTER, test=STRONG)
    git(repo, "config", "status.showUntrackedFiles", "no")
    (repo / "src/other.py").write_text("x = 1\n")
    result = run(repo)
    assert result.returncode == 1
    assert "Commit or put away" in result.stderr


def accept(**reasons: str) -> dict[str, str]:
    entry = '[[accepted]]\nfile = "src/lib.py"\nbreak = "{}"\nreason = "{}"\n'
    breaks = {"zero": "return 0 -> pass", "product": "hours * rate -> (hours / rate)"}
    text = "".join(entry.format(breaks[name], reason) for name, reason in reasons.items())
    return {"tests/accepted_breaks.toml": text or "accepted = []\n"}


def test_accepted_breaks_need_a_reason(repo: Path) -> None:
    commit(repo, lib=AFTER, **accept(zero="needs a GPU", product=" "))
    result = run(repo)
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "src/lib.py:6 10 -> 21 (not noticed)",
        "src/lib.py:7 return 0 -> pass (accepted)",
        "src/lib.py:7 0 -> 1 (not noticed)",
        "src/lib.py:8 hours * rate -> (hours / rate) (not noticed)",
        "6 breaks, 3 not noticed, 1 accepted",
    ]


def test_accepted_breaks_excuse_one_line_in_one_change(repo: Path) -> None:
    commit(repo, lib=AFTER, **accept(zero="needs a GPU"))
    git(repo, "branch", "-f", "main", "change")
    commit(repo, lib=AFTER + "\n\ndef refund():\n    return 0\n")
    assert "src/lib.py:12 return 0 -> pass (not noticed)" in run(repo).stdout


def test_one_accepted_break_excuses_one_line(repo: Path) -> None:
    more = "\n\ndef refund():\n    return 0\n\n\ndef fee():\n    return 0\n"
    commit(repo, lib=AFTER + more, **accept(zero="needs a GPU"))
    assert run(repo).stdout.count("return 0 -> pass (not noticed)") == 2


def test_an_accepted_break_is_not_spent_on_a_line_that_a_test_checks(repo: Path) -> None:
    code = "def fee():\n    return 0\n\n\ndef on_gpu():\n    return 0\n"
    test = "from lib import fee\n\n\ndef test_fee():\n    assert fee() == 0\n"
    commit(repo, lib=code, test=test, **accept(zero="needs a GPU"))
    assert run(repo).stdout.splitlines() == [
        "src/lib.py:6 return 0 -> pass (accepted)",
        "src/lib.py:6 0 -> 1 (not noticed)",
        "4 breaks, 1 not noticed, 1 accepted",
    ]


def test_the_first_list_of_accepted_breaks_counts(repo: Path) -> None:
    git(repo, "rm", "-q", "tests/accepted_breaks.toml")
    git(repo, "commit", "-qm", "no list yet")
    git(repo, "branch", "-f", "main", "change")
    commit(repo, lib=AFTER, **accept(zero="needs a GPU"))
    assert "1 accepted" in run(repo).stdout


def test_an_empty_list_accepts_nothing(repo: Path) -> None:
    commit(repo, lib=AFTER, test=STRONG, **{"tests/accepted_breaks.toml": ""})
    assert run(repo).stdout == "6 breaks, 0 not noticed, 0 accepted\n"


def test_a_commit_made_meanwhile_changes_nothing(
    repo: Path, script: ModuleType, tmp_path_factory: pytest.TempPathFactory
) -> None:
    commit(repo, lib=AFTER)
    head = git(repo, "rev-parse", "HEAD")
    commit(repo, lib="import missing\n" + AFTER)
    tests = script.Tests(repo, head, tmp_path_factory.mktemp("copies"), 1)
    [item] = [
        item
        for item in script.find_breaks("src/lib.py", AFTER.encode())
        if str(item) == "return 0 -> pass"
    ]
    assert tests.run("src/lib.py", item) == "not noticed"


def test_nothing_to_break(repo: Path) -> None:
    commit(repo, **{"README.md": "text"})
    result = run(repo)
    assert (result.returncode, result.stdout) == (0, "0 breaks, 0 not noticed, 0 accepted\n")


def test_failing_tests_prove_nothing(repo: Path) -> None:
    commit(repo, lib=AFTER, test="def test_cost():\n    assert False\n")
    result = run(repo)
    assert result.returncode == 1
    assert "The tests fail without any break" in result.stderr
    assert "assert False" in result.stderr


def test_attributes_and_colors_hide_nothing(repo: Path) -> None:
    git(repo, "config", "color.ui", "always")
    git(repo, "config", "diff.mnemonicPrefix", "true")
    commit(repo, lib=AFTER, **{".gitattributes": "*.py -diff\n"})
    assert "6 breaks, 4 not noticed" in run(repo).stdout


def test_a_renamed_file_did_not_change(repo: Path) -> None:
    git(repo, "mv", "src/lib.py", "src/libé.py")
    git(repo, "commit", "-qm", "rename")
    assert run(repo).stdout == "0 breaks, 0 not noticed, 0 accepted\n"
    commit(repo, test="def test_text():\n    'text'\n", **{"src/libé.py": BEFORE + "\n\nx = 1\n"})
    assert "src/libé.py:5 x = 1 -> pass (not noticed)" in run(repo).stdout


def test_windows_line_endings_change_nothing(repo: Path) -> None:
    (repo / "src/lib.py").write_bytes(AFTER.replace("\n", "\r\n").encode())
    commit(repo)
    assert "src/lib.py:7 return 0 -> pass (not noticed)" in run(repo).stdout


def test_git_may_change_line_endings_on_checkout(repo: Path) -> None:
    commit(repo, lib=AFTER)
    (repo / ".git" / ".gitconfig").write_text("[core]\n\tautocrlf = true\n")
    assert "6 breaks, 4 not noticed" in run(repo).stdout


def test_tests_that_need_their_usual_order_prove_nothing(repo: Path) -> None:
    first = "import os\n\n\ndef test_first():\n    os.environ['READY'] = 'yes'\n"
    second = (
        "import os\n\nimport lib\n\n\ndef test_second():\n    assert lib and os.environ['READY']\n"
    )
    commit(repo, lib=AFTER, test=second, **{"tests/test_first.py": first})
    result = run(repo, jobs=1)
    assert result.returncode == 1
    assert "The tests fail without any break" in result.stderr


def test_files_left_by_one_break_do_not_reach_the_next(repo: Path) -> None:
    lock = "import os\n\n\ndef leave():\n    os.mkdir('lock')\n    os.rmdir('lock')\n"
    commit(repo, lib=lock, **{".gitignore": "lock\n"})
    git(repo, "branch", "-f", "main", "change")
    test = "import lib\n\n\ndef test_leave():\n    lib.leave()\n    lib.leave()\n"
    lib = lock.replace("rmdir('lock')", 'rmdir("lock")') + "\n\ndef cost():\n    return 0\n"
    commit(repo, lib=lib, test=test)
    result = run(repo, jobs=1)
    assert result.stdout.splitlines() == [
        "src/lib.py:10 return 0 -> pass (not noticed)",
        "src/lib.py:10 0 -> 1 (not noticed)",
        "3 breaks, 2 not noticed, 0 accepted",
    ]


def test_a_break_does_not_stay_in_the_copy(repo: Path) -> None:
    commit(repo, lib=AFTER, test=STRONG, **{"src/other.py": "x = 1\n"})
    result = run(repo, jobs=1)
    assert result.stdout.splitlines() == [
        "src/other.py:1 x = 1 -> pass (not noticed)",
        "src/other.py:1 1 -> 3 (not noticed)",
        "8 breaks, 2 not noticed, 0 accepted",
    ]


def test_a_run_that_never_ends_leaves_nothing_behind(
    repo: Path, script: ModuleType, tmp_path_factory: pytest.TempPathFactory
) -> None:
    pid = tmp_path_factory.mktemp("pid") / "pid"
    test = "import subprocess\n\n\ndef test_slow():\n"
    test += f"    subprocess.run('echo $$ > {pid}; exec sleep 60', shell=True)\n"
    commit(repo, lib=AFTER, test=test)
    tests = script.Tests(repo, "HEAD", tmp_path_factory.mktemp("copies"), 1)
    tests.timeout = 3
    item = script.find_breaks("src/lib.py", AFTER.encode())[0]
    begin = time.monotonic()
    assert tests.run("src/lib.py", item) == "the tests did not finish"
    assert time.monotonic() - begin < 30
    time.sleep(0.2)
    status = subprocess.run(
        ["ps", "-o", "stat=", "-p", pid.read_text().strip()], capture_output=True
    )
    assert status.stdout.strip() in (b"", b"Z")
    assert tests.copies.qsize() == 1


def test_only_failing_tests_notice_a_break(repo: Path) -> None:
    code = "import os\nimport time\n\n\ndef end(n):\n    if n == 5:\n        time.sleep(600)\n"
    code += "    if n == 7:\n        os.kill(os.getpid(), 9)\n"
    commit(repo, lib=code, test="")
    git(repo, "branch", "-f", "main", "change")
    slow = "import time\n\n\ndef test_ends():\n    time.sleep(3)\n    import ends\n"
    ends = "import lib\n\nlib.end(2)\nlib.end(3)\n"
    commit(repo, **{"src/ends.py": ends}, test=slow)
    assert run(repo, patience=5).stdout.splitlines() == [
        "src/ends.py:3 lib.end(2) -> pass (not noticed)",
        "src/ends.py:3 2 -> 5 (the tests did not finish)",
        "src/ends.py:4 lib.end(3) -> pass (not noticed)",
        "src/ends.py:4 3 -> 7 (signal 9 ended the tests)",
        "4 breaks, 4 not noticed, 0 accepted",
    ]


def test_a_break_that_stops_pytest_from_starting_is_noticed(repo: Path) -> None:
    conftest = {"tests/conftest.py": "from lib import NAMES\n"}
    commit(repo, lib="NAMES = ['a']\n", test="def test_text():\n    'text'\n", **conftest)
    assert run(repo).stdout == "1 breaks, 0 not noticed, 0 accepted\n"


def test_only_the_changed_line_is_broken(repo: Path) -> None:
    commit(repo, lib="a = 'a'\nb = 'b'\nc = 'c'\n")
    git(repo, "branch", "-f", "main", "change")
    commit(
        repo, lib="a = 'a'\nb = 'x'\nc = 'c'\n", test="import lib\n\n\ndef test_b():\n    lib.b\n"
    )
    assert run(repo).stdout == "1 breaks, 0 not noticed, 0 accepted\n"


def test_an_unchanged_line_between_two_changes_is_left_alone(repo: Path) -> None:
    git(repo, "config", "diff.interHunkContext", "5")
    commit(repo, lib="a = 'a'\nb = 'b'\nc = 'c'\n")
    git(repo, "branch", "-f", "main", "change")
    test = "import lib\n\n\ndef test_ends():\n    assert lib.a + lib.c == 'xx'\n"
    commit(repo, lib="a = 'x'\nb = 'b'\nc = 'x'\n", test=test)
    assert run(repo).stdout == "2 breaks, 0 not noticed, 0 accepted\n"


def test_a_break_that_leaves_no_valid_python_proves_nothing(repo: Path) -> None:
    code = "def count():\n    n = ''\n\n    def more():\n        nonlocal n\n        n += 'a'\n\n"
    code += "    more()\n    return n\n"
    test = "import lib\n\n\ndef test_count():\n    assert lib.count() == 'a'\n"
    commit(repo, lib=code, test=test)
    assert run(repo, jobs=1).stdout.splitlines() == [
        "src/lib.py:2 n = '' -> pass (the broken file is not valid Python)",
        "4 breaks, 1 not noticed, 0 accepted",
    ]


def test_a_hook_that_names_another_index_is_ignored(repo: Path) -> None:
    commit(repo, lib=AFTER, test=STRONG)
    index = repo / ".git" / "index"
    before = index.read_bytes()
    result = run(repo, GIT_INDEX_FILE=str(index), GIT_DIR=str(repo / ".git"))
    assert result.returncode == 0
    assert index.read_bytes() == before


def test_a_run_cannot_eat_all_memory(repo: Path) -> None:
    test = "import resource\n\n\ndef test_limit():\n"
    test += "    assert resource.getrlimit(resource.RLIMIT_DATA)[0] == 3 * 2**30\n"
    commit(repo, lib=BEFORE + "\n\nx = 1\n", test=test)
    assert "2 breaks, 2 not noticed" in run(repo).stdout


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x = y", ["x = y -> pass"]),
        ("x += y", ["x += y -> pass"]),
        ("x: int = y", ["x: int = y -> pass"]),
        ("raise ValueError", ["raise ValueError -> pass"]),
        ("assert x is not None and y == 1", []),
        ("del x", ["del x -> pass"]),
        ("save(x)", ["save(x) -> pass"]),
        ("logger.info('saved', n + 1, 'all' if n else 'none')", []),
        ("log.logger.info(1)", ["log.logger.info(1) -> pass", "1 -> 3"]),
        ("'''Text.'''", []),
        ("import os", []),
        ("while x:\n    break", ["x -> (not (x))", "break -> pass"]),
        ("for x in y:\n    continue", ["y -> ()", "continue -> pass"]),
        ("async def f():\n    async for x in y:\n        'text'", ["y -> ()"]),
        ("try:\n    'text'\nexcept OSError:\n    'text'", ["OSError -> ()"]),
        ("try:\n    'text'\nexcept:\n    'text'", []),
        ("with a:\n    'text'", ["a -> __import__('contextlib').nullcontext()"]),
        ("with a as b:\n    'text'", []),
        ("@a.b\ndef f():\n    'text'", ["a.b -> (lambda made: made)"]),
        ("@a\nasync def f():\n    'text'", ["a -> (lambda made: made)"]),
        ("@a\nclass C:\n    'text'", ["a -> (lambda made: made)"]),
        (
            "@d(frozen=True, slots=True, kw_only=True, order=True)\nclass C:\n    'text'",
            [
                "d(frozen=True, slots=True, kw_only=True, order=True) -> (lambda made: made)",
                "True -> False",
            ],
        ),
        ("[d(frozen=x < y, slots=False)]", ["x < y -> (x >= y)", "False -> True"]),
        ("@typing.override\ndef f():\n    'text'", []),
        ("if x < y:\n    'text'", ["x < y -> (x >= y)"]),
        (
            "x < y > z == 'text'",
            [
                "x < y > z == 'text' -> (x >= y > z == 'text')",
                "x < y > z == 'text' -> (x < y <= z == 'text')",
                "x < y > z == 'text' -> (x < y > z != 'text')",
            ],
        ),
        ("(\n    a\n    and b\n)", ["a and b -> (a or b)"]),
        ("[x for x in y if x]", ["y -> ()", "x -> (not (x))"]),
        (
            "x if a < b < c else y",
            [
                "a < b < c -> (not (a < b < c))",
                "a < b < c -> (a >= b < c)",
                "a < b < c -> (a < b >= c)",
            ],
        ),
        ("a if b else c", ["b -> (not (b))"]),
        ("match x:\n    case 'a' | 'b':\n        'text'", ["x -> None", "'a' | 'b' -> 'no match'"]),
        (
            "match x:\n    case (\n        'a'\n        | 'b'\n    ):\n        'text'",
            ["x -> None", "'a' | 'b' -> 'no match'"],
        ),
        ("match x:\n    case z if y:\n        'text'", ["x -> None", "y -> (not (y))"]),
        ("'é'; a + b", ["a + b -> (a - b)"]),
        ("a - b", ["a - b -> (a + b)"]),
        ("a / b", ["a / b -> (a * b)"]),
        ("a // b", ["a // b -> (a * b)"]),
        ("a ** b", ["a ** b -> (a * b)"]),
        ("a @ b", ["a @ b -> (a * b)"]),
        ("a & b", ["a & b -> (a | b)"]),
        ("a | b", ["a | b -> (a & b)"]),
        ("a ^ b", ["a ^ b -> (a | b)"]),
        ("a << b", ["a << b -> (a >> b)"]),
        ("a >> b", ["a >> b -> (a << b)"]),
        ("a % b", []),
        ("f(-x, dim=-1)", ["f(-x, dim=-1) -> pass", "-x -> (x)", "1 -> 3"]),
        ("y = ~x", ["y = ~x -> pass", "~x -> (x)"]),
        ("y = not x", ["y = not x -> pass", "not x -> (x)"]),
        ("if not x:\n    'text'", ["not x -> (x)"]),
        ("y = +x", ["y = +x -> pass"]),
        ("x: a | b = y", ["x: a | b = y -> pass"]),
        ("def f[T: a | b](x: Literal[1]) -> a | b:\n    'text'", []),
        ("type C = a | b", []),
        ("match x.y:\n    case z if a:\n        'text'", ["x.y -> None", "a -> (not (a))"]),
        ("def f(a, b='x', *, c, d=y, e=None):\n    'text'", ["'x' -> None", "y -> None"]),
        ("def f(x=0.5):\n    'text'", ["0.5 -> 2.0"]),
        ("f(on=True)", ["f(on=True) -> pass", "True -> False"]),
        ("0", ["0 -> 1"]),
        ("'1'", []),
    ],
)
def test_every_kind_of_break(script: ModuleType, source: str, expected: list[str]) -> None:
    found = script.find_breaks("a.py", source.encode())
    assert [str(item) for item in found] == expected
    for item in found:
        compile(item.apply(source.encode()), "a.py", "exec", flags=0x400)


@pytest.mark.parametrize(
    ("before", "after"),
    [("<", ">="), (">", "<="), ("==", "!="), ("in", "not in"), ("is", "is not")],
)
def test_comparisons_turn_into_their_opposite(script: ModuleType, before: str, after: str) -> None:
    for old, new in ((before, after), (after, before)):
        [item] = script.find_breaks("a.py", f"a {old} b".encode())
        assert item.new == f"(a {new} b)"


def test_a_changed_line_inside_a_statement_breaks_the_statement(repo: Path) -> None:
    lines = "def limits():\n    return dict(\n        low=1,\n        high={},\n    )\n"
    commit(repo, lib=lines.format(2))
    git(repo, "branch", "-f", "main", "change")
    commit(repo, lib=lines.format(3), test="import lib\n\n\ndef test_import():\n    assert lib\n")
    assert run(repo).stdout.startswith("src/lib.py:2 return dict( low=1, high=3, ) -> pass (not")
