import hashlib
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from conftest import VAST_SCRIPT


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
    monkeypatch.setattr(vast, "watch", lambda *args: 0)
    argv = [
        "--output",
        str(tmp_path),
        "run",
        "--name",
        "a",
        "--commit",
        "abc",
        "--exploratory",
        "--",
        "job.sh",
    ]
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


@pytest.mark.parametrize("download_price", [0.0, 0.04])
def test_retry_reserves_the_failed_rentals_download_budget(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, download_price: float
) -> None:
    tried: list[int] = []

    secrets: set[str] = set()

    def rent(client: Any, offer: Any, script: str, *args: Any) -> Any:
        tried.append(offer.id)
        secrets.update(line for line in script.splitlines() if "host_secret" in line)
        return rental(vast, 3600)

    def watch(*args: Any) -> int:
        if len(tried) == 1:
            raise vast.StartError("no image")
        return 0

    client = FakeVast()
    offers = client.search_offers("", "", 40)[:2]
    offers[1].update(dph_total=0.1, inet_down_cost=download_price)
    monkeypatch.setattr(client, "search_offers", lambda **kwargs: offers)
    monkeypatch.setattr(client, "show_user", lambda: {"credit": 5.0}, raising=False)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast, "rent", rent)
    monkeypatch.setattr(vast, "find_commit", lambda ref, path: {"job.sh": ref}[path])
    monkeypatch.setattr(vast, "watch", watch)
    argv = [
        "--output",
        str(tmp_path),
        "run",
        "--name",
        "a",
        "--commit",
        "abc",
        "--max_cost",
        "1.0",
        "--exploratory",
        "--",
        "job.sh",
    ]
    assert vast.main(argv) == (1 if download_price else 0)
    assert tried == ([2] if download_price else [2, 1])
    assert len(secrets) == len(tried)


@pytest.mark.parametrize(("max_cost", "expected"), [("0.45", [1]), ("0.6", [1, 2])])
def test_failed_starts_count_towards_the_limit(
    vast: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    max_cost: str,
    expected: list[int],
) -> None:
    tried: list[int] = []

    def rent(client: Any, offer: Any, *args: Any) -> Any:
        tried.append(offer.id)
        return rental(vast, 1800)

    client = FakeVast()
    offers = [offer | {"inet_down_cost": 0.0} for offer in client.search_offers("", "", 40)[:2]]
    monkeypatch.setattr(client, "search_offers", lambda **kwargs: offers)
    monkeypatch.setattr(client, "show_user", lambda: {"credit": 5.0}, raising=False)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast, "rent", rent)
    monkeypatch.setattr(vast, "watch", Mock(side_effect=vast.StartError("no image")))
    monkeypatch.setattr(vast, "find_commit", lambda ref, path: {"job.sh": ref}[path])
    limits = ["--max_hours", "1", "--max_cost", max_cost]
    argv = ["--output", str(tmp_path), "run", "--name", "a", "--commit", "abc", *limits]
    assert vast.main([*argv, "--exploratory", "--", "job.sh"]) == 1
    assert tried == expected


SHA256 = "0123456789abcdef" * 4


def dataset(vast: ModuleType) -> Any:
    return vast.Dataset(uri="s3://bucket/folder/images.tar", sha256=SHA256, profile="r2")


def test_rental_survives_a_restart(vast: ModuleType, tmp_path: Path) -> None:
    for archive, folder in ((None, None), (dataset(vast), None), (None, str(tmp_path))):
        saved = vast.Rental(
            instance_id=7,
            ends_at=1.0,
            hourly=0.4,
            host_secret="s",
            dataset=archive,
            upload=folder,
            purpose="a/short",
        )
        saved.save(tmp_path / "rental.json")
        if sys.platform != "win32":
            assert (tmp_path / "rental.json").stat().st_mode & 0o777 == 0o600
        assert vast.Rental.load(tmp_path / "rental.json") == saved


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
            vast.Machine("host", 22, tmp_path / "key", tmp_path).upload(folder, 60)
    with pytest.raises(RuntimeError, match="failed 3 times"):
        vast.Machine("host", 22, tmp_path / "key", tmp_path).upload(folder, 60)


def test_folder_state_follows_the_content(vast: ModuleType, tmp_path: Path) -> None:
    model = tmp_path / "models" / "model.safetensors"
    model.parent.mkdir()
    model.write_bytes(b"one")
    earlier = model.stat()
    state = vast.folder_state(model.parent)
    model.write_bytes(b"two")
    os.utime(model, ns=(earlier.st_atime_ns, earlier.st_mtime_ns))
    assert vast.folder_state(model.parent) != state
    model.write_bytes(b"one")
    assert vast.folder_state(model.parent) == state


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
        ["bash", VAST_SCRIPT.with_name("fetch_dataset.sh"), link, digest, target],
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
def test_interrupted_upload_is_not_published(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    for name in ("a.txt", "b.txt"):
        (folder / name).write_text(name)
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)

    def add_one_file(self: tarfile.TarFile, name: Path, arcname: str) -> None:
        with (folder / "a.txt").open("rb") as file:
            self.addfile(self.gettarinfo(arcname="./a.txt", fileobj=file), file)
        raise OSError("cannot read the next file")

    with monkeypatch.context() as patch:
        patch.setattr(tarfile.TarFile, "add", add_one_file)
        with pytest.raises(OSError, match="next file"):
            machine.upload(folder, 60)
    assert not list(tmp_path.glob("upload.*.part"))
    assert not (tmp_path / "upload").exists()

    assert machine.upload(folder, 60)
    assert sorted(path.name for path in (tmp_path / "upload").iterdir()) == ["a.txt", "b.txt"]
    assert not list(tmp_path.glob("upload.*.part"))


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_replaced_folder_is_not_sent(vast: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "a.txt").write_text("selected")
    (tmp_path / "upload.other.part").mkdir()
    selected = vast.folder_state(folder)
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)
    folder.rename(tmp_path / "old")
    folder.mkdir()
    (folder / "a.txt").write_text("something else")
    with pytest.raises(OSError, match="changed since the machine was rented"):
        machine.upload(folder, 60, selected)
    assert not (tmp_path / "upload").exists()

    (tmp_path / "old").rename(tmp_path / "moved")
    assert machine.upload(tmp_path / "moved", 60, selected)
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
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)
    assert not machine.upload(folder, 60)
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
        vast.Machine("host", 22, tmp_path / "key", tmp_path).upload(folder, 60)
    assert [path.name for path in (tmp_path / "upload").iterdir()] == ["b.txt"]


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_changed_folder_is_not_published(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    add = tarfile.TarFile.add

    def add_then_change(self: tarfile.TarFile, *args: Any, **options: Any) -> None:
        add(self, *args, **options)
        (folder / "config.json").write_text('{"depth": 6}')

    monkeypatch.setattr(tarfile.TarFile, "add", add_then_change)
    with pytest.raises(OSError, match="changed while it was sent"):
        vast.Machine("host", 22, tmp_path / "key", tmp_path).upload(folder, 60)
    assert not (tmp_path / "upload").exists()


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
        vast.Machine("host", 22, tmp_path / "key", tmp_path).upload(folder, 0.5)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_full_disk_is_reported_with_its_exit_code(vast: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(bytes(5_000_000))
    (tmp_path / "bin" / "tar").write_text("#!/bin/bash\nexit 2\n")
    (tmp_path / "bin" / "tar").chmod(0o755)
    with pytest.raises(subprocess.CalledProcessError) as error:
        vast.Machine("host", 22, tmp_path / "key", tmp_path).upload(folder, 60)
    assert error.value.returncode == 2
    assert not (tmp_path / "upload").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
@pytest.mark.usefixtures("local_ssh")
def test_upload_arrives_completely(vast: ModuleType, tmp_path: Path) -> None:
    model = tmp_path / "models" / "seed0" / "last" / "model.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(bytes(range(256)) * 1000)
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)
    original = model.read_bytes()
    machine.upload(tmp_path / "models", 60)
    model.write_bytes(b"changed after the first upload")
    (tmp_path / "models" / "new.txt").touch()
    machine.upload(tmp_path / "models", 60)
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
        (
            ["run", "--name", "job", "--exploratory", "--upload", "file", "--", "job.sh"],
            "file is not a folder",
        ),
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
        "--exploratory",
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
        assert saved.upload == str(tmp_path / "models")
        assert saved.upload_state == vast.folder_state(tmp_path / "models")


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
    argv = [
        "--output",
        str(tmp_path),
        "run",
        "--name",
        "run",
        "--exploratory",
        "--commit",
        "abc",
        "--max_cost",
        "5",
    ]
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
        upload=str(tmp_path / "models"),
        upload_state="state",
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    saved.save(run_dir / "rental.json")
    machine = Mock()
    machine.exit_code.return_value = 4
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "connect", lambda *args: machine)
    monkeypatch.setattr(vast.time, "time", lambda: 99)

    assert vast.main(["--output", str(tmp_path), "watch", "run"]) == 4
    assert [call[0] for call in machine.mock_calls[:3]] == ["send_link", "upload", "exit_code"]
    machine.send_link.assert_called_once_with(saved.dataset)
    machine.upload.assert_called_once_with(tmp_path / "models", 1, "state")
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
        upload=str(tmp_path / "models"),
    )
    machine = Mock()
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
        upload=str(tmp_path / "models"),
    )
    outage = 2 * vast.TRANSFER_TRIES
    machine = Mock()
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
        ["bash", VAST_SCRIPT.with_name("fetch_dataset.sh"), link, "unused", target],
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
        ["bash", VAST_SCRIPT.with_name("fetch_dataset.sh"), link, SHA256, tmp_path / "dataset"],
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
        ["bash", VAST_SCRIPT.with_name("fetch_dataset.sh"), link, digest, target],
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
    assert saved.upload is None


@pytest.mark.parametrize(
    ("flags", "problem"),
    [
        (["--study", "a"], "--study needs --step"),
        (["--study", "a", "--step", "short", "--", "job.sh"], "--study needs --step"),
        (["--study", "a", "--step", "rescore"], "rescore needs --upload"),
        (["--exploratory"], "--exploratory needs a command"),
        (["--exploratory", "--step", "short", "--", "job.sh"], "--exploratory needs a command"),
    ],
)
def test_purpose_and_command_have_to_fit(
    vast: ModuleType, capsys: pytest.CaptureFixture[str], flags: list[str], problem: str
) -> None:
    with pytest.raises(SystemExit):
        vast.main(["run", "--name", "a", *flags])
    assert problem in capsys.readouterr().err


@pytest.mark.parametrize("claimed", ["before", "meanwhile", "unknown", "never"])
def test_a_step_runs_on_one_machine_only(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claimed: str
) -> None:
    def allow(args: Any) -> None:
        args.command, args.claim = ["job.sh"], "1a2b"

    other = {"id": 3, "label": "jepalib-a/short/1a2b"}
    ours = {"id": 7, "label": "jepalib-a/short/1a2b"}
    answers = {
        "before": [[other]],
        "meanwhile": [[], [other, ours], [other]],
        "unknown": [[], ConnectionError("no network"), []],
        "never": [[{"id": 2, "label": "jepalib-a/short/ffff"}, {"id": 1}], [ours]],
    }
    client = Mock(wraps=FakeVast())
    client.show_user = lambda: {"credit": 5.0}
    client.attach_ssh = Mock()
    client.show_instances = Mock(side_effect=answers[claimed])
    watch = Mock(return_value=0)
    monkeypatch.setattr(vast, "apply_study", allow)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast, "find_commit", lambda ref, path: ref)
    monkeypatch.setattr(vast, "watch", watch)
    argv = ["--output", str(tmp_path), "run", "--name", "x", "--commit", "abc"]
    argv += ["--study", str(tmp_path / "a"), "--step", "short"]
    if claimed == "unknown":
        with pytest.raises(ConnectionError):
            vast.main(argv)
    else:
        assert vast.main(argv) == (0 if claimed == "never" else 1)
    assert client.create_instance.called == (claimed != "before")
    if client.create_instance.called:
        script = client.create_instance.call_args.kwargs["onstart_cmd"]
        assert script.index("\nsleep 60\n") < script.index("job.sh\nJOB")
    assert client.destroy_instance.called == (claimed in ("meanwhile", "unknown"))
    assert watch.called == (claimed == "never")
    if claimed == "never":
        assert client.create_instance.call_args.kwargs["label"] == "jepalib-a/short/1a2b"
        assert vast.Rental.load(tmp_path / "x" / "rental.json").purpose == "a/short"


def test_links_in_the_upload_are_refused_before_renting(
    vast: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    upload = tmp_path / "upload"
    upload.mkdir()
    (tmp_path / "weights").touch()
    try:
        (upload / "a.safetensors").symlink_to(tmp_path / "weights")
    except OSError:
        pytest.skip("this account may not create links")
    argv = ["run", "--name", "a", "--upload", str(upload), "--exploratory", "--", "job.sh"]
    with pytest.raises(SystemExit):
        vast.main(argv)
    assert "is a link" in capsys.readouterr().err
