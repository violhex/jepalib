import hashlib
import importlib.util
import json
import mmap
import os
import shutil
import subprocess
import sys
import tarfile
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "vast.py"


@pytest.fixture
def vast(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("vast", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "vast", module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    return module


class FakeVast:
    def __init__(self, status: str = "running", failed_destroys: int = 0) -> None:
        self.status = status
        self.failed_destroys = failed_destroys
        self.rented = {7}

    def show_instances(self) -> list[dict[str, Any]]:
        state = {"actual_status": self.status, "ssh_host": "host", "ssh_port": 22}
        return [state | {"id": id} for id in self.rented]

    def destroy_instance(self, id: int) -> dict[str, Any]:
        if self.failed_destroys:
            self.failed_destroys -= 1
            raise ConnectionError("no network")
        self.rented.discard(id)
        return {"success": True}

    def create_instance(self, id: int, **options: Any) -> dict[str, Any]:
        return {"success": True, "new_contract": 7}

    def attach_ssh(self, instance_id: int, ssh_key: str) -> dict[str, Any]:
        raise ConnectionError("no network")

    def search_offers(self, query: str, order: str, storage: float) -> list[dict[str, Any]]:
        offer = {"gpu_name": "RTX 4090", "cpu_cores_effective": 16, "geolocation": None}
        return [
            offer | {"id": 1, "machine_id": 1, "dph_total": 0.30, "inet_down_cost": 0.05},
            offer | {"id": 2, "machine_id": 2, "dph_total": 0.40, "inet_down_cost": 0.0},
            offer | {"id": 3, "machine_id": 3, "dph_total": 0.30, "inet_down_cost": 0.5},
            offer | {"id": 4, "machine_id": 2, "dph_total": 0.45, "inet_down_cost": 0.0},
        ]


def rental(vast: ModuleType, seconds: float) -> Any:
    return vast.Rental(
        instance_id=7, ends_at=vast.time.time() + seconds, hourly=0.4, host_secret="s"
    )


def test_offers_are_ranked_by_total_cost(vast: ModuleType) -> None:
    limits = vast.Limits(max_price=0.5, max_hours=1.0, max_cost=1.0)
    offers = vast.find_offers(FakeVast(), "RTX_4090", 40, limits)
    assert [offer.id for offer in offers] == [2, 1]


def test_direct_address_comes_before_the_relay(vast: ModuleType) -> None:
    relay = {"ssh_host": "relay", "ssh_port": 10}
    direct = {"public_ipaddr": "1.2.3.4", "ports": {"22/tcp": [{"HostPort": "40"}]}}
    assert vast.ssh_addresses(relay | direct) == [("1.2.3.4", 40), ("relay", 10)]
    assert vast.ssh_addresses(relay | {"ports": None}) == [("relay", 10)]


def test_failed_start_destroys_the_machine(vast: ModuleType, tmp_path: Path) -> None:
    client = FakeVast(status="exited", failed_destroys=2)
    with pytest.raises(RuntimeError, match="exited"):
        vast.watch(client, rental(vast, 60), tmp_path / "key", tmp_path)
    assert not client.rented


def test_timeout_destroys_the_machine(vast: ModuleType, tmp_path: Path) -> None:
    client = FakeVast()
    with pytest.raises(vast.StartError):
        vast.watch(client, rental(vast, -1), tmp_path / "key", tmp_path)
    assert not client.rented


def test_failed_key_destroys_the_machine(vast: ModuleType) -> None:
    client = FakeVast()
    offer = vast.find_offers(
        client, "RTX_4090", 40, vast.Limits(max_price=1, max_hours=1, max_cost=9)
    )[0]
    with pytest.raises(ConnectionError):
        vast.rent(client, offer, "", "key", 40, "run", 1.0, "s")
    assert not client.rented


@pytest.mark.parametrize("status", [400, 404, 410])
def test_gone_offer_is_told_apart(
    vast: ModuleType, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    def create_instance(id: int, **options: Any) -> dict[str, Any]:
        error = ConnectionError("refused")
        error.__dict__["response"] = SimpleNamespace(status_code=status, text="unavailable " * 40)
        raise error

    client = FakeVast()
    limits = vast.Limits(max_price=1, max_hours=1, max_cost=9)
    offer = vast.find_offers(client, "RTX_4090", 40, limits)[0]
    monkeypatch.setattr(client, "create_instance", create_instance)
    with pytest.raises(vast.OfferGoneError) as refused:
        vast.rent(client, offer, "", "key", 40, "run", 1.0, "s")
    assert str(refused.value) == f"offer {offer.id} was refused: " + ("unavailable " * 40)[:300]


def test_gone_offers_do_not_count_as_tries(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def rent(client: Any, offer: Any, *args: Any) -> Any:
        if offer.id == 2:
            raise vast.OfferGoneError("gone")
        return rental(vast, 60)

    client = FakeVast()
    monkeypatch.setattr(client, "show_user", lambda: {"credit": 5.0}, raising=False)
    monkeypatch.setattr(vast, "MAX_TRIES", 1)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast, "rent", rent)
    monkeypatch.setattr(vast, "find_commit", lambda ref, path: {"job.sh": ref}[path])
    monkeypatch.setattr(vast, "watch", lambda *args, **options: 0)
    argv = ["--output", str(tmp_path), "run", "--name", "a", "--commit", "abc", "--", "job.sh"]
    assert vast.main(argv) == 0


def test_undestroyed_machine_is_reported(vast: ModuleType) -> None:
    client = FakeVast(failed_destroys=100)
    with pytest.raises(RuntimeError, match="may still be running"):
        vast.destroy(client, 7)


def test_two_factor_session_is_preferred(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = tmp_path / "vast_tfa_key"
    modules = {
        "vastai": SimpleNamespace(VastAI=lambda api_key: api_key),
        "vastai.cli.util": SimpleNamespace(TFAKEY_FILE=str(session)),
    }
    monkeypatch.setattr(vast, "import_module", modules.__getitem__)
    assert vast.connect_to_vast() is None
    session.write_text("session\n")
    assert vast.connect_to_vast() == "session"


def test_next_machine_is_tried_after_a_failed_start(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tried: list[int] = []

    secrets: set[str] = set()

    def rent(client: Any, offer: Any, script: str, *args: Any) -> Any:
        tried.append(offer.id)
        secrets.update(line for line in script.splitlines() if "host_secret" in line)
        return rental(vast, 60)

    def watch(*args: Any, **options: Any) -> int:
        if len(tried) == 1:
            raise vast.StartError("no image")
        return 0

    client = FakeVast()
    monkeypatch.setattr(client, "show_user", lambda: {"credit": 5.0}, raising=False)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast, "rent", rent)
    monkeypatch.setattr(vast, "find_commit", lambda ref, path: {"job.sh": ref}[path])
    monkeypatch.setattr(vast, "watch", watch)
    argv = ["--output", str(tmp_path), "run", "--name", "a", "--commit", "abc", "--", "job.sh"]
    assert vast.main(argv) == 0
    assert tried == [2, 1]
    assert len(secrets) == 2


SHA256 = "0123456789abcdef" * 4


def upload(vast: ModuleType, folder: Path, seconds: float = 60) -> bool:
    run_dir = folder.parent
    archive = run_dir / "upload.tar"
    archive.unlink(missing_ok=True)
    marker = vast.pack_folder(folder, archive)
    sent: bool = vast.Machine("host", 22, run_dir / "key", run_dir).upload(archive, marker, seconds)
    return sent


def dataset(vast: ModuleType) -> Any:
    return vast.Dataset(uri="s3://bucket/folder/images.tar", sha256=SHA256, profile="r2")


def test_rental_survives_a_restart(vast: ModuleType, tmp_path: Path) -> None:
    pinned = replace(dataset(vast), etag='"v1"')
    for archive, marker in ((None, None), (dataset(vast), None), (pinned, None), (None, "end")):
        saved = vast.Rental(
            instance_id=7,
            ends_at=1.0,
            hourly=0.4,
            host_secret="s",
            dataset=archive,
            packed_upload=marker,
        )
        saved.save(tmp_path / "rental.json")
        if sys.platform != "win32":
            assert (tmp_path / "rental.json").stat().st_mode & 0o777 == 0o600
        assert vast.Rental.load(tmp_path / "rental.json") == saved
        record = json.loads((tmp_path / "rental.json").read_text())
        assert ("packed_upload" in record) == (marker is not None)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_job_that_ends_meanwhile_gets_no_link(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def end_job(self: Any) -> str:
        (tmp_path / "exit_code").write_text("1")
        return "link"

    monkeypatch.setattr(vast, "LINK_FILE", str(tmp_path / "dataset_link"))
    monkeypatch.setattr(vast, "DATASET_DIR", str(tmp_path / "dataset"))
    monkeypatch.setattr(vast.Dataset, "link", end_job)
    vast.Machine("host", 22, tmp_path / "key", tmp_path).send_link(dataset(vast))
    assert not list(tmp_path.glob("dataset_link*"))


def test_inputs_are_sent_from_the_packed_folder(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "upload-7.tar"
    archive.touch()
    send = Mock(side_effect=[False, True])
    monkeypatch.setattr(vast.Machine, "upload", send)
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)
    rented = replace(rental(vast, 60), packed_upload="end")
    assert not vast.send_inputs(machine, rented)
    assert archive.exists()
    assert vast.send_inputs(machine, rented)
    assert send.call_args.args[:2] == (archive, "end")
    assert not archive.exists()


def test_dataset_link_is_only_sent_over_ssh(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    sent: list[tuple[str, str]] = []

    def run(self: Any, command: str, text: str = "") -> str:
        sent.append((command, text))
        return ""

    monkeypatch.setattr(vast.Dataset, "link", lambda self: 'url = "https://secret"')
    monkeypatch.setattr(vast.Machine, "run", run)
    caplog.set_level("INFO")
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)
    machine.send_link(dataset(vast))
    machine.send_link(dataset(vast))
    assert len(sent) == 2
    assert sent[-1][1] == 'url = "https://secret"'
    assert all("secret" not in command for command, _ in sent)
    assert "secret" not in caplog.text
    assert "https://secret" not in vast.startup_script("abc", ["job.sh"], 1.0, "s", dataset(vast))


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake scp")
def test_broken_off_download_keeps_the_earlier_file(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scp = tmp_path / "bin" / "scp"
    scp.parent.mkdir()
    monkeypatch.setenv("PATH", f"{scp.parent}:/usr/bin:/bin")
    run_dir = tmp_path / "run"
    target = run_dir / "results" / "model.safetensors"
    machine = vast.Machine("host", 22, tmp_path / "key", run_dir)

    scp.write_text('#!/bin/bash\necho complete > "${@: -1}"\n')
    scp.chmod(0o755)
    machine.download("model", target)
    sibling = target.with_name(f"{target.name}.part")
    sibling.write_text("another result")
    scp.write_text('#!/bin/bash\necho half > "${@: -1}"\nexit 1\n')
    with pytest.raises(subprocess.CalledProcessError):
        machine.download("model", target)
    assert target.read_text() == "complete\n"
    assert sibling.read_text() == "another result"
    assert [path.name for path in run_dir.iterdir()] == ["results"]


@pytest.mark.skipif(sys.platform == "win32", reason="runs on the rented Linux machine")
def test_only_the_rented_machine_proves_its_host_key(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ssh_host_ed25519_key.pub").write_text("ssh-ed25519 REAL root@machine\n")
    (tmp_path / "ssh_host_rsa_key.pub").write_text("ssh-rsa OTHER root@machine\n")
    (tmp_path / "started").touch()
    monkeypatch.setattr(vast, "WORKSPACE", str(tmp_path))
    startup = vast.startup_script("abc", ["job.sh"], 1, "secret")
    keep = next(line for line in startup.splitlines() if "host_secret" in line)
    subprocess.run(["bash", "-c", keep], cwd=tmp_path, check=True)
    assert (tmp_path / "host_secret").stat().st_mode & 0o777 == 0o600
    prove = vast.PROVE_HOST_KEYS.replace("/workspace", str(tmp_path))
    prove = prove.replace("/etc/ssh", str(tmp_path))
    proofs = subprocess.check_output(["bash", "-c", prove], text=True)
    monkeypatch.setattr(vast.Machine, "run", lambda self, command: proofs)

    known = tmp_path / "known_hosts"
    known.write_text("[other]:40 ssh-ed25519 FAKE\n[host]:40 ssh-ed25519 REAL\n")
    machine = vast.Machine("host", 40, tmp_path / "key", tmp_path)
    with pytest.raises(vast.HostKeyError):
        machine.verify_host("another secret")
    assert "StrictHostKeyChecking=accept-new" in machine.options
    machine.verify_host("secret")
    assert "StrictHostKeyChecking=yes" in machine.options
    for impostor in ("[host]:40 ssh-ed25519 FAKE\n", ""):
        known.write_text(impostor)
        with pytest.raises(vast.HostKeyError):
            vast.Machine("host", 40, tmp_path / "key", tmp_path).verify_host("secret")


def test_unproven_machine_gets_no_inputs(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeVast()
    send = Mock()
    verify = Mock(side_effect=vast.HostKeyError("no proof"))
    monkeypatch.setattr(vast, "send_inputs", send)
    monkeypatch.setattr(vast.Machine, "verify_host", verify)
    with pytest.raises(vast.StartError, match="no proof"):
        vast.watch(client, rental(vast, 0.2), tmp_path / "key", tmp_path, wait=0.05)
    assert verify.called
    send.assert_not_called()
    assert not client.rented


def test_machine_of_an_older_version_is_left_running(vast: ModuleType, tmp_path: Path) -> None:
    client = FakeVast()
    old = vast.Rental(instance_id=7, ends_at=vast.time.time() + 60, hourly=0.4)
    with pytest.raises(ValueError, match="older version"):
        vast.watch(client, old, tmp_path / "key", tmp_path)
    assert client.rented


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_uploads_stop_at_the_traffic_that_was_budgeted(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    monkeypatch.setattr(vast.Machine, "run", lambda self, command: "waiting")
    (tmp_path / "bin" / "ssh").write_text("#!/bin/bash\ncat > /dev/null\nexit 255\n")
    for _ in range(vast.INPUT_TRIES):
        with pytest.raises(subprocess.CalledProcessError):
            upload(vast, folder)
    with pytest.raises(RuntimeError, match="failed 3 times"):
        upload(vast, folder)


def test_packed_folder_keeps_its_content(vast: ModuleType, tmp_path: Path) -> None:
    run = tmp_path / "models" / "seed_0"
    (run / "non_finite.d").mkdir(parents=True)
    (run / "non_finite.d" / "notes.txt").write_text("kept")
    (run / "non_finite.pt").write_text("training images")
    (run / f"{'long' * 50}.txt").write_text("selected")
    archive = tmp_path / "upload.tar"
    marker = vast.pack_folder(run.parent, archive)
    (run / "non_finite.d" / "notes.txt").write_text("changed later")
    with tarfile.open(archive) as tar:
        files = {member.name: tar.extractfile(member) for member in tar if member.isfile()}
        content = {name: file.read() for name, file in files.items() if file is not None}
    assert content == {
        "./seed_0/non_finite.d/notes.txt": b"kept",
        f"./seed_0/{'long' * 50}.txt": b"selected",
        marker: b"",
    }
    assert list(content)[-1] == marker
    if sys.platform != "win32":
        assert archive.stat().st_mode & 0o777 == 0o600


def test_packed_folder_leaves_out_its_own_archive_and_keeps_hard_links(
    vast: ModuleType, tmp_path: Path
) -> None:
    (tmp_path / "non_finite.pt").write_text("weights")
    (tmp_path / "z.pt").hardlink_to(tmp_path / "non_finite.pt")
    archive = tmp_path / "upload.tar"
    marker = vast.pack_folder(tmp_path, archive)
    with tarfile.open(archive) as tar:
        assert sorted(tar.getnames()) == sorted([".", "./z.pt", marker])
        kept = tar.extractfile("./z.pt")
        assert kept is not None and kept.read() == b"weights"


@pytest.mark.parametrize("change", ["file", "empty folder"])
def test_folder_that_changes_while_it_is_packed_is_refused(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "config.json").write_text("old")
    add = tarfile.TarFile.addfile

    def add_and_change(self: tarfile.TarFile, *args: Any) -> None:
        add(self, *args)
        if change == "empty folder":
            (folder / "added").mkdir(exist_ok=True)
            return
        earlier = (folder / "config.json").stat()
        (tmp_path / "new").write_text("new")
        os.utime(tmp_path / "new", ns=(earlier.st_atime_ns, earlier.st_mtime_ns))
        (tmp_path / "new").replace(folder / "config.json")

    monkeypatch.setattr(tarfile.TarFile, "addfile", add_and_change)
    argv = ["--output", str(tmp_path / "runs"), "run", "--name", "a", "--upload", str(folder)]
    monkeypatch.setattr(vast, "connect_to_vast", FakeVast)
    with pytest.raises(RuntimeError, match="changed while it was packed"):
        vast.main([*argv, "--", "job.sh"])
    assert not list((tmp_path / "runs").iterdir())


@pytest.mark.skipif(sys.platform != "linux", reason="depends on Linux mmap metadata behavior")
def test_packing_refuses_mmap_changes_without_metadata_changes(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    a, b = folder / "a.pt", folder / "b.pt"
    for path in (a, b):
        path.write_bytes(b"---")
    add = tarfile.TarFile.addfile

    def metadata() -> list[tuple[int, ...]]:
        return [
            (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for s in (a.stat(), b.stat())
        ]

    with (
        a.open("r+b") as a_file,
        b.open("r+b") as b_file,
        mmap.mmap(a_file.fileno(), 0) as a_map,
        mmap.mmap(b_file.fileno(), 0) as b_map,
    ):
        a_map[:], b_map[:] = b"old", b"old"
        before = metadata()

        def add_and_change(self: tarfile.TarFile, member: tarfile.TarInfo, *args: Any) -> None:
            add(self, member, *args)
            if member.name == "./a.pt":
                a_map[:], b_map[:] = b"new", b"new"
                if metadata() != before:
                    pytest.skip("filesystem recorded the mapped writes")

        monkeypatch.setattr(tarfile.TarFile, "addfile", add_and_change)
        with pytest.raises(RuntimeError, match="changed while it was packed"):
            vast.pack_folder(folder, tmp_path / "upload.tar")


def test_only_the_archive_of_the_machine_is_deleted_with_it(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("upload-7.tar", "upload-8.tar"):
        (tmp_path / name).touch()
    monkeypatch.setattr(vast, "connect", Mock(side_effect=vast.StartError))
    with pytest.raises(vast.StartError):
        vast.watch(FakeVast(), rental(vast, 60), tmp_path / "key", tmp_path)
    assert [path.name for path in tmp_path.glob("upload-*")] == ["upload-8.tar"]


def test_archive_is_copied_without_hard_links(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=OSError("not supported")))
    (tmp_path / "models").mkdir()
    vast.pack_folder(tmp_path / "models", tmp_path / "upload.tar")
    copy = shutil.copyfileobj

    def check_and_copy(source: Any, target: Any) -> None:
        if sys.platform != "win32":
            assert os.fstat(target.fileno()).st_mode & 0o777 == 0o600
        copy(source, target)

    monkeypatch.setattr(shutil, "copyfileobj", check_and_copy)
    vast._link_or_copy(tmp_path / "upload.tar", tmp_path / "copy.tar")
    assert (tmp_path / "copy.tar").read_bytes() == (tmp_path / "upload.tar").read_bytes()
    if sys.platform != "win32":
        assert (tmp_path / "copy.tar").stat().st_mode & 0o777 == 0o600


def test_run_is_watched_once(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeVast()

    def watch_again(*args: Any) -> Any:
        with pytest.raises(BlockingIOError, match="another process"):
            vast.watch(client, rental(vast, 60), tmp_path / "key", tmp_path)
        assert client.rented
        raise vast.StartError("enough")

    monkeypatch.setattr(vast, "connect", watch_again)
    with pytest.raises(vast.StartError, match="enough"):
        vast.watch(client, rental(vast, 60), tmp_path / "key", tmp_path)
    assert not client.rented


def test_dataset_link_is_only_signed_for_https(
    vast: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = Mock()
    modules = {
        "boto3": SimpleNamespace(Session=lambda profile_name: Mock(client=lambda *a, **b: client)),
        "botocore.config": SimpleNamespace(Config=Mock()),
    }
    monkeypatch.setattr(vast, "import_module", modules.__getitem__)
    client.meta.endpoint_url = "http://storage.example"
    for method in (dataset(vast).pinned, dataset(vast).link):
        with pytest.raises(ValueError, match="must use https"):
            method()
    client.meta.endpoint_url = "https://storage.example"
    client.generate_presigned_url.return_value = "https://storage.example/signed"
    client.head_object.return_value = {"ContentLength": 1_250_000_000, "ETag": '"v1"'}
    pinned, size = dataset(vast).pinned()
    assert size == 1.25
    assert pinned.link().splitlines() == [
        'url = "https://storage.example/signed"',
        'header = "If-Match: \\"v1\\""',
    ]
    params = {"Bucket": "bucket", "Key": "folder/images.tar", "IfMatch": '"v1"'}
    assert client.generate_presigned_url.call_args.kwargs["Params"] == params


def test_dataset_counts_towards_cost(vast: ModuleType) -> None:
    limits = vast.Limits(max_price=0.5, max_hours=1.0, max_cost=1.0, download_gb=20.0)
    offers = vast.find_offers(FakeVast(), "RTX_4090", 40, limits)
    assert [offer.id for offer in offers] == [2]


@pytest.mark.skipif(sys.platform == "win32", reason="runs on the rented Linux machine")
@pytest.mark.parametrize("intact", [True, False])
def test_dataset_is_only_unpacked_with_the_right_hash(tmp_path: Path, intact: bool) -> None:
    (tmp_path / "image.txt").write_text("cat")
    archive = tmp_path / "images.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(tmp_path / "image.txt", "train/image.txt")
    archive.write_bytes(archive.read_bytes() + bytes(1_000_000))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest() if intact else "wrong"
    link = tmp_path / "link"
    link.write_text(f'url = "{archive.as_uri()}"')
    target = tmp_path / "dataset"
    result = subprocess.run(
        ["bash", SCRIPT.with_name("fetch_dataset.sh"), link, digest, target],
        env={"PATH": "/usr/bin:/bin", "RETRY_WAIT": "0"},
        capture_output=True,
        timeout=60,
    )
    assert (result.returncode == 0) == intact
    assert target.is_dir() == intact
    assert not link.exists()
    if intact:
        assert (target / "train" / "image.txt").read_text() == "cat"


@pytest.fixture
def local_ssh(vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ssh = tmp_path / "bin" / "ssh"
    ssh.parent.mkdir()
    ssh.write_text('#!/bin/bash\nexec bash -c "${@: -1}"\n')
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ssh.parent}:/usr/bin:/bin")
    monkeypatch.setattr(vast, "WORKSPACE", str(tmp_path))
    monkeypatch.setattr(vast, "UPLOAD_DIR", str(tmp_path / "upload"))
    (tmp_path / "upload.waiting").touch()


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_interrupted_upload_is_not_published(vast: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    for name in ("a.txt", "b.txt"):
        (folder / name).write_text(name)
    archive = tmp_path / "upload.tar"
    marker = vast.pack_folder(folder, archive)
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)

    with tarfile.open(archive) as tar:
        end = tar.getmember(marker).offset
    (tmp_path / "cut.tar").write_bytes(archive.read_bytes()[:end])
    with pytest.raises(subprocess.CalledProcessError):
        machine.upload(tmp_path / "cut.tar", marker, 60)
    assert not list(tmp_path.glob("upload.*.part"))
    assert not (tmp_path / "upload").exists()

    (tmp_path / "upload.other.part").mkdir()
    assert machine.upload(archive, marker, 60)
    assert sorted(path.name for path in (tmp_path / "upload").iterdir()) == ["a.txt", "b.txt"]
    assert (tmp_path / "upload_tries").read_text() == "2"
    assert (tmp_path / "upload.other.part").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
@pytest.mark.parametrize("failed", [False, True])
def test_folder_is_only_sent_to_a_waiting_job(
    vast: ModuleType, tmp_path: Path, failed: bool
) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    if failed:
        (tmp_path / "exit_code").write_text("1")
    else:
        (tmp_path / "upload.waiting").unlink()
    assert not upload(vast, folder)
    assert not list(tmp_path.glob("upload*/"))


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_upload_never_lands_inside_an_earlier_one(vast: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "a.txt").touch()
    ssh = tmp_path / "bin" / "ssh"
    ssh.write_text(
        '#!/bin/bash\nbash -c "${@: -1}"\ncode=$?\n'
        f"cd {tmp_path}; [ -d upload ] || {{ mkdir upload; touch upload/b.txt; }}\n"
        "exit $code\n"
    )
    with pytest.raises(subprocess.CalledProcessError):
        upload(vast, folder)
    assert [path.name for path in (tmp_path / "upload").iterdir()] == ["b.txt"]


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_stalled_upload_is_given_up(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(bytes(5_000_000))
    monkeypatch.setattr(vast.Machine, "run", lambda self, command: "waiting")
    (tmp_path / "bin" / "ssh").write_text("#!/bin/bash\nexec sleep 30\n")
    with pytest.raises(subprocess.TimeoutExpired):
        upload(vast, folder, 0.5)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_full_disk_is_reported_with_its_exit_code(vast: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(bytes(5_000_000))
    (tmp_path / "bin" / "tar").write_text("#!/bin/bash\nexit 2\n")
    (tmp_path / "bin" / "tar").chmod(0o755)
    with pytest.raises(subprocess.CalledProcessError) as error:
        upload(vast, folder)
    assert error.value.returncode == 2
    assert not (tmp_path / "upload").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_upload_arrives_completely(vast: ModuleType, tmp_path: Path) -> None:
    model = tmp_path / "models" / "seed0" / "last" / "model.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(bytes(range(256)) * 1000)
    original = model.read_bytes()
    assert upload(vast, tmp_path / "models")
    model.write_bytes(b"changed after the first upload")
    (tmp_path / "models" / "new.txt").touch()
    assert upload(vast, tmp_path / "models")
    copy = tmp_path / "upload" / "seed0" / "last" / "model.safetensors"
    assert copy.read_bytes() == original
    assert [path for path in (tmp_path / "upload").rglob("*") if path.is_file()] == [copy]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["offers", "--dataset", "s3://bucket/images.tar"], "--dataset needs --dataset_sha256"),
        (
            ["offers", "--dataset", "s3://bucket/images.tar", "--dataset_sha256", SHA256[1:]],
            "64 hexadecimal digits",
        ),
        (
            ["offers", "--dataset", "s3://bucket/images.tar", "--dataset_sha256", "g" + SHA256[1:]],
            "64 hexadecimal digits",
        ),
        (["run", "--name", "job", "--upload", "file", "--", "job.sh"], "file is not a folder"),
    ],
)
def test_invalid_transfer_options_stop_before_connecting(
    vast: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "file").touch()
    connect = Mock()
    monkeypatch.setattr(vast, "connect_to_vast", connect)
    with pytest.raises(SystemExit) as error:
        vast.main(args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    connect.assert_not_called()


def test_dataset_size_uses_the_full_object_key(
    vast: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = Mock()
    storage.head_object.return_value = {"ContentLength": 1_250_000_000, "ETag": "v1"}
    monkeypatch.setattr(vast.Dataset, "_client", lambda self: storage)
    assert dataset(vast).pinned() == (vast.replace(dataset(vast), etag="v1"), 1.25)
    storage.head_object.assert_called_once_with(Bucket="bucket", Key="folder/images.tar")


@pytest.mark.parametrize("ghz", [0.0, 3.5])
def test_offer_search_applies_cpu_limits(
    vast: ModuleType, monkeypatch: pytest.MonkeyPatch, ghz: float
) -> None:
    client = FakeVast()
    rows = client.search_offers("", "", 40)
    rows[1]["cpu_name"] = "Example CPU"
    search = Mock(return_value=rows)
    monkeypatch.setattr(client, "search_offers", search)
    limits = vast.Limits(max_price=1, max_hours=1, max_cost=1, min_cores=20, min_ghz=ghz)
    offers = vast.find_offers(client, "RTX_4090", 40, limits)

    filters = search.call_args.kwargs["query"].split()
    assert [term for term in filters if term.startswith("cpu_cores_effective")] == [
        "cpu_cores_effective>=20"
    ]
    assert [term for term in filters if term.startswith("cpu_ghz")] == (
        ["cpu_ghz>=3.5"] if ghz else []
    )
    assert [(offer.id, offer.cpu) for offer in offers] == [(2, "Example CPU"), (1, "unknown CPU")]


@pytest.mark.parametrize("credit", [1.2, 2.0])
def test_transfers_count_towards_budget_and_disk(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, credit: float
) -> None:
    client = FakeVast()
    row = client.search_offers("", "", 40)[0]
    search = Mock(return_value=[row])
    create = Mock(return_value={"success": True, "new_contract": 7})
    watch = Mock(return_value=0)
    monkeypatch.setattr(client, "search_offers", search)
    monkeypatch.setattr(client, "create_instance", create)
    monkeypatch.setattr(client, "attach_ssh", Mock(return_value={"success": True}))
    monkeypatch.setattr(client, "show_user", lambda: {"credit": credit}, raising=False)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast.Dataset, "pinned", lambda self: (self, 5.1))
    monkeypatch.setattr(vast, "watch", watch)
    monkeypatch.setattr(vast, "find_commit", lambda ref, path: "f" * 40)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "seed0").mkdir(parents=True)
    with (tmp_path / "models" / "seed0" / "model.safetensors").open("wb") as file:
        file.truncate(2_000_000_000)
    argv = [
        "--output",
        ".",
        "run",
        "--name",
        "run",
        "--commit",
        "abc",
        "--disk",
        "40",
        "--dataset",
        "s3://bucket/folder/images.tar",
        "--dataset_sha256",
        SHA256.upper(),
        "--aws_profile",
        "custom",
        "--upload",
        "models",
        "--",
        "job.sh",
    ]

    status = vast.main(argv)
    assert search.call_args.kwargs["storage"] == 48.0
    assert "disk_space>=48" in search.call_args.kwargs["query"].split()
    if credit == 1.2:
        assert status == 1
        create.assert_not_called()
        watch.assert_not_called()
    else:
        assert status == 0
        assert create.call_args.kwargs["disk"] == 48
        assert "f" * 40 in create.call_args.kwargs["onstart_cmd"]
        saved = vast.Rental.load(tmp_path / "run" / "rental.json")
        assert saved == watch.call_args.args[1]
        assert saved.dataset == vast.Dataset(
            uri="s3://bucket/folder/images.tar", sha256=SHA256, profile="custom"
        )
        with tarfile.open(tmp_path / "run" / "upload-7.tar") as tar:
            assert saved.packed_upload == tar.getnames()[-1]
    assert not list(tmp_path.glob(".upload-*"))


def test_machine_without_a_record_is_destroyed(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeVast()
    monkeypatch.setattr(client, "attach_ssh", Mock(return_value={"success": True}))
    monkeypatch.setattr(client, "show_user", lambda: {"credit": 9.0}, raising=False)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast, "find_commit", lambda ref, path: "f" * 40)
    monkeypatch.setattr(vast.Rental, "save", Mock(side_effect=OSError("disk full")))
    (tmp_path / "models").mkdir()
    argv = ["--output", str(tmp_path / "runs"), "run", "--name", "a", "--commit", "abc"]
    argv += ["--upload", str(tmp_path / "models"), "--", "job.sh"]
    with pytest.raises(OSError, match="disk full"):
        vast.main(argv)
    assert not client.rented
    assert not list((tmp_path / "runs").rglob("*.tar"))


def test_machine_that_cannot_be_destroyed_keeps_its_record(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeVast()
    monkeypatch.setattr(client, "attach_ssh", Mock(return_value={"success": True}))
    monkeypatch.setattr(client, "show_user", lambda: {"credit": 9.0}, raising=False)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast, "find_commit", lambda ref, path: "f" * 40)
    monkeypatch.setattr(vast, "_link_or_copy", Mock(side_effect=OSError("disk full")))
    monkeypatch.setattr(vast, "destroy", Mock(side_effect=RuntimeError("still there")))
    (tmp_path / "models").mkdir()
    argv = ["--output", str(tmp_path / "runs"), "run", "--name", "a", "--commit", "abc"]
    argv += ["--upload", str(tmp_path / "models"), "--", "job.sh"]
    with pytest.raises(RuntimeError, match="still there"):
        vast.main(argv)
    assert vast.Rental.load(tmp_path / "runs" / "a" / "rental.json").instance_id == 7


def test_commit_without_the_fetcher_is_not_rented_for(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeVast()
    create = Mock()
    monkeypatch.setattr(client, "create_instance", create)
    monkeypatch.setattr(client, "show_user", lambda: {"credit": 9.0}, raising=False)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast.Dataset, "pinned", lambda self: (self, 1.0))
    monkeypatch.setattr(vast, "find_commit", Mock(side_effect=LookupError("not on GitHub")))
    argv = ["--output", str(tmp_path), "run", "--name", "run", "--commit", "abc", "--max_cost", "5"]
    argv += ["--dataset", "s3://bucket/images.tar", "--dataset_sha256", SHA256, "--", "job.sh"]
    assert vast.main(argv) == 1
    create.assert_not_called()


def test_commits_are_checked_where_the_machine_fetches_them(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(folder: Path, *args: str) -> str:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        return subprocess.check_output(["git", *identity, *args], cwd=folder, text=True).strip()

    github = tmp_path / "github"
    clone = tmp_path / "clone"
    github.mkdir()
    git(github, "init", "-q")
    git(github, "commit", "-q", "--allow-empty", "-m", "empty")
    empty = git(github, "rev-parse", "HEAD")
    git(tmp_path, "clone", "-q", str(github), str(clone))
    for folder in (github, clone):
        (folder / "scripts").mkdir()
        (folder / vast.FETCHER).write_text(folder.name)
        git(folder, "add", ".")
        git(folder, "commit", "-q", "-m", folder.name)
    monkeypatch.setattr(vast, "REPOSITORY", github.as_uri())
    monkeypatch.chdir(clone)
    head = git(github, "rev-parse", "HEAD")
    branch = git(github, "branch", "--show-current")
    git(github, "tag", "-a", "v1", "-m", "v1")
    for ref in (head, branch, "v1"):
        assert vast.find_commit(ref, vast.FETCHER) == head
    assert vast.find_commit(head, "scripts/..//scripts/fetch_dataset.sh") == head
    with pytest.raises(LookupError, match="could not fetch"):
        vast.find_commit(git(clone, "rev-parse", "HEAD"), vast.FETCHER)
    with pytest.raises(LookupError, match=f"has no {vast.FETCHER}"):
        vast.find_commit(empty, vast.FETCHER)


def test_watch_resumes_transfers_before_polling(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeVast()
    saved = vast.Rental(
        instance_id=7,
        ends_at=100,
        hourly=0.4,
        host_secret="s",
        dataset=dataset(vast),
        packed_upload="end",
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    saved.save(run_dir / "rental.json")
    machine = Mock(run_dir=run_dir)
    machine.exit_code.return_value = 4
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "connect", lambda *args: machine)
    monkeypatch.setattr(vast.time, "time", lambda: 99)

    assert vast.main(["--output", str(tmp_path), "watch", "run"]) == 4
    assert [call[0] for call in machine.mock_calls[:3]] == ["send_link", "upload", "exit_code"]
    machine.send_link.assert_called_once_with(saved.dataset)
    machine.upload.assert_called_once_with(run_dir / "upload-7.tar", "end", 1)
    assert not client.rented


def test_delivered_folder_frees_its_disk_space(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = tmp_path / "staged.tar"
    staged.touch()
    machine = Mock(run_dir=tmp_path)
    machine.upload.side_effect = [False, True]
    remaining = []

    def exit_code() -> int | None:
        remaining.append(staged.exists())
        return None if len(remaining) < 3 else 0

    machine.exit_code.side_effect = exit_code
    monkeypatch.setattr(vast, "connect", lambda *args: machine)
    saved = replace(rental(vast, 60), packed_upload="end")
    assert vast.watch(FakeVast(), saved, tmp_path / "key", tmp_path, 0, staged) == 0
    assert remaining == [True, False, False]


@pytest.mark.parametrize("answer", ["ready", "waiting"])
def test_machine_of_an_earlier_version_is_watched_once_it_has_its_folder(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)
    monkeypatch.setattr(machine, "run", lambda *args: answer)
    monkeypatch.setattr(machine, "exit_code", lambda: 0)
    monkeypatch.setattr(machine, "sync_results", Mock())
    monkeypatch.setattr(machine, "verify_results", Mock())
    monkeypatch.setattr(vast, "connect", lambda *args: machine)
    client = FakeVast()
    saved = replace(rental(vast, 60), packed_upload="")
    if answer == "ready":
        assert vast.watch(client, saved, tmp_path / "key", tmp_path) == 0
    else:
        with pytest.raises(LookupError, match="earlier version"):
            vast.watch(client, saved, tmp_path / "key", tmp_path)
    assert not client.rented


@pytest.mark.parametrize("problem", [subprocess.CalledProcessError(2, "ssh"), OSError("gone")])
def test_refused_inputs_end_the_run(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: Exception
) -> None:
    client = FakeVast()
    saved = vast.Rental(
        instance_id=7,
        ends_at=vast.time.time() + 60,
        hourly=0.4,
        host_secret="s",
        packed_upload="end",
    )
    machine = Mock(run_dir=tmp_path)
    machine.upload.side_effect = problem
    machine.exit_code.return_value = None
    monkeypatch.setattr(vast, "connect", lambda *args: machine)

    with pytest.raises(type(problem)):
        vast.watch(client, saved, tmp_path / "key", tmp_path)
    assert machine.upload.call_count == vast.TRANSFER_TRIES
    assert not client.rented


@pytest.mark.parametrize(
    "problem", [subprocess.TimeoutExpired("ssh", 300), subprocess.CalledProcessError(255, "ssh")]
)
def test_lost_connection_does_not_end_the_run(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: Exception
) -> None:
    client = FakeVast()
    saved = vast.Rental(
        instance_id=7,
        ends_at=vast.time.time() + 60,
        hourly=0.4,
        host_secret="s",
        dataset=dataset(vast),
        packed_upload="end",
    )
    outage = 2 * vast.TRANSFER_TRIES
    machine = Mock(run_dir=tmp_path)
    machine.send_link.side_effect = [problem] * outage + [None] * 2
    machine.upload.side_effect = [problem, True]
    machine.exit_code.side_effect = [None] * (outage + 2) + [0]
    monkeypatch.setattr(vast, "connect", lambda *args: machine)

    assert vast.watch(client, saved, tmp_path / "key", tmp_path) == 0
    assert machine.send_link.call_count == outage + 2
    assert machine.upload.call_count == 2
    assert machine.sync_results.call_count == outage + 3


def test_ready_dataset_does_not_request_another_link(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = Mock()
    run = Mock(return_value="ready\n")
    monkeypatch.setattr(vast.Dataset, "link", link)
    monkeypatch.setattr(vast.Machine, "run", run)
    vast.Machine("host", 22, tmp_path / "key", tmp_path).send_link(dataset(vast))
    assert run.call_count == 1
    link.assert_not_called()


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_ended_job_gets_no_link(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = Mock()
    monkeypatch.setattr(vast.Dataset, "link", link)
    (tmp_path / "exit_code").write_text("1")
    vast.Machine("host", 22, tmp_path / "key", tmp_path).send_link(dataset(vast))
    link.assert_not_called()


@pytest.mark.skipif(sys.platform == "win32", reason="runs on the rented Linux machine")
def test_missing_dataset_link_does_not_create_a_target(tmp_path: Path) -> None:
    link = tmp_path / "missing"
    target = tmp_path / "dataset"
    result = subprocess.run(
        ["bash", SCRIPT.with_name("fetch_dataset.sh"), link, "unused", target],
        env={"PATH": "/usr/bin:/bin", "LINK_TIMEOUT": "0"},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert "no dataset link arrived" in result.stderr
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="runs on the rented Linux machine")
@pytest.mark.parametrize("fetch_succeeds", [True, False])
def test_startup_gates_job_on_dataset_fetch(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fetch_succeeds: bool
) -> None:
    monkeypatch.setattr(vast, "WORKSPACE", str(tmp_path))
    monkeypatch.setattr(vast, "DATASET_DIR", str(tmp_path / "dataset"))
    monkeypatch.setattr(vast, "UPLOAD_DIR", str(tmp_path / "upload"))
    (tmp_path / "upload").mkdir()
    repo = tmp_path / "jepalib"
    (repo / "scripts").mkdir(parents=True)
    fetch = repo / "scripts" / "fetch_dataset.sh"
    fetch.write_text(f"exit {0 if fetch_succeeds else 7}\n")
    (repo / "job.sh").write_text('printf "%s\\n" "$DATASET_DIR" "$UPLOAD_DIR" "$1"\n')
    startup = vast.startup_script("abc", ["job.sh", "two words"], 1, "s", dataset(vast), True)
    job = startup.split("<<'JOB'\n", 1)[1].split("\nJOB\n", 1)[0]

    # Execute the generated job without contacting GitHub or installing dependencies.
    result = subprocess.run(
        ["bash", "-c", "git() { :; }; uv() { :; };\n" + job],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=5,
    )
    if fetch_succeeds:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            str(tmp_path / "dataset"),
            str(tmp_path / "upload"),
            "two words",
        ]
    else:
        assert result.returncode == 7
        assert not result.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="runs on the rented Linux machine")
def test_job_waits_for_the_upload(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = tmp_path / "upload"
    monkeypatch.setattr(vast, "WORKSPACE", str(tmp_path))
    monkeypatch.setattr(vast, "UPLOAD_DIR", str(upload))
    (tmp_path / "jepalib").mkdir()
    (tmp_path / "jepalib" / "job.sh").write_text("echo job >> ../calls\n")
    startup = vast.startup_script("abc", ["job.sh"], 1, "s", None, True)
    job = startup.split("<<'JOB'\n", 1)[1].split("\nJOB\n", 1)[0]
    arrive = f"[[ $(wc -l < {tmp_path}/calls) == 2 ]] && mkdir {upload}"
    sleep = f"sleep() {{ echo wait >> {tmp_path}/calls; {arrive}; :; }}"
    stubs = f"git() {{ :; }}; uv() {{ :; }}; {sleep};\n"

    subprocess.run(["bash", "-c", stubs + job], cwd=tmp_path, check=True, timeout=5)
    assert (tmp_path / "calls").read_text().split() == ["wait", "wait", "job"]
    assert (tmp_path / "upload.waiting").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="runs on the rented Linux machine")
def test_dataset_fetch_gives_up_after_three_attempts(tmp_path: Path) -> None:
    link = tmp_path / "link"
    link.write_text("url")
    curl = tmp_path / "bin" / "curl"
    curl.parent.mkdir()
    curl.write_text("#!/bin/bash\necho attempt >> attempts\nexit 1\n")
    curl.chmod(0o755)
    result = subprocess.run(
        ["bash", SCRIPT.with_name("fetch_dataset.sh"), link, SHA256, tmp_path / "dataset"],
        cwd=tmp_path,
        env={"PATH": f"{curl.parent}:{os.defpath}", "RETRY_WAIT": "0"},
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert (tmp_path / "attempts").read_text().split() == ["attempt"] * 3
    assert not list(tmp_path.glob("dataset*"))
    assert not link.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="runs on the rented Linux machine")
def test_dataset_fetch_retries_then_publishes_archive(tmp_path: Path) -> None:
    source = tmp_path / "image.txt"
    source.write_text("cat")
    archive = tmp_path / "images.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(source, "train/image.txt")
    link = tmp_path / "link"
    link.write_text(f'url = "{archive.as_uri()}"')
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(
        "#!/bin/bash\n"
        "echo attempt >> attempts\n"
        "[[ -d dataset ]] && exit 2\n"
        "[[ $(wc -l < attempts) == 1 ]] && exit 1\n"
        "cat images.tar\n"
    )
    curl.chmod(0o755)
    target = tmp_path / "dataset"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    result = subprocess.run(
        ["bash", SCRIPT.with_name("fetch_dataset.sh"), link, digest, target],
        cwd=tmp_path,
        env={"PATH": f"{bin_dir}:{os.defpath}", "RETRY_WAIT": "0"},
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "attempts").read_text().splitlines() == ["attempt", "attempt"]
    assert (target / "train" / "image.txt").read_text() == "cat"
    assert not link.exists()
    assert not list(tmp_path.glob("dataset.*"))


def test_legacy_rental_record_loads_without_transfer_fields(
    vast: ModuleType, tmp_path: Path
) -> None:
    record = tmp_path / "rental.json"
    record.write_text('{"instance_id": 7, "ends_at": 100, "hourly": 0.4}')
    saved = vast.Rental.load(record)
    assert saved.instance_id == 7
    assert saved.dataset is None
    assert saved.packed_upload is None


@pytest.mark.parametrize("folder", [None, "/home/me/models"])
def test_rental_of_the_last_version_can_be_destroyed(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str | None
) -> None:
    record = {"instance_id": 7, "ends_at": 9e9, "hourly": 0.4, "host_secret": "s", "dataset": None}
    record |= {"upload": folder, "upload_state": folder and "state"}
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "rental.json").write_text(json.dumps(record))
    saved = vast.Rental.load(tmp_path / "a" / "rental.json")
    assert saved.host_secret == "s"
    assert saved.packed_upload == ("" if folder else None)
    client = FakeVast()
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    assert vast.main(["--output", str(tmp_path), "destroy", "a"]) == 0
    assert not client.rented
