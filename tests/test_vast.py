import hashlib
import importlib.util
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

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
    return vast.Rental(instance_id=7, ends_at=vast.time.time() + seconds, hourly=0.4)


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
        vast.rent(client, offer, "", "key", 40, "run", 1.0)
    assert not client.rented


@pytest.mark.parametrize("status", [400, 404, 410])
def test_gone_offer_is_told_apart(
    vast: ModuleType, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    def create_instance(id: int, **options: Any) -> dict[str, Any]:
        error = ConnectionError("refused")
        error.__dict__["response"] = SimpleNamespace(status_code=status, text="no")
        raise error

    client = FakeVast()
    limits = vast.Limits(max_price=1, max_hours=1, max_cost=9)
    offer = vast.find_offers(client, "RTX_4090", 40, limits)[0]
    monkeypatch.setattr(client, "create_instance", create_instance)
    with pytest.raises(vast.OfferGoneError):
        vast.rent(client, offer, "", "key", 40, "run", 1.0)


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
    monkeypatch.setattr(vast, "watch", lambda *args: 0)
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

    def rent(client: Any, offer: Any, *args: Any) -> Any:
        tried.append(offer.id)
        return rental(vast, 60)

    def watch(*args: Any) -> int:
        if len(tried) == 1:
            raise vast.StartError("no image")
        return 0

    client = FakeVast()
    monkeypatch.setattr(client, "show_user", lambda: {"credit": 5.0}, raising=False)
    monkeypatch.setattr(vast, "connect_to_vast", lambda: client)
    monkeypatch.setattr(vast, "ensure_key", lambda path: "key")
    monkeypatch.setattr(vast, "rent", rent)
    monkeypatch.setattr(vast, "watch", watch)
    argv = ["--output", str(tmp_path), "run", "--name", "a", "--commit", "abc", "--", "job.sh"]
    assert vast.main(argv) == 0
    assert tried == [2, 1]


def dataset(vast: ModuleType) -> Any:
    return vast.Dataset(uri="s3://bucket/folder/images.tar", sha256="abc", profile="r2")


def test_rental_survives_a_restart(vast: ModuleType, tmp_path: Path) -> None:
    for archive in (None, dataset(vast)):
        saved = vast.Rental(instance_id=7, ends_at=1.0, hourly=0.4, dataset=archive)
        saved.save(tmp_path / "rental.json")
        assert vast.Rental.load(tmp_path / "rental.json") == saved


def test_dataset_link_is_only_sent_over_ssh(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    sent: list[tuple[str, str]] = []

    def run(self: Any, command: str, text: str = "") -> str:
        sent.append((command, text))
        return ""

    monkeypatch.setattr(vast.Dataset, "link", lambda self: "https://secret")
    monkeypatch.setattr(vast.Machine, "run", run)
    caplog.set_level("INFO")
    vast.Machine("host", 22, tmp_path / "key", tmp_path).send_link(dataset(vast))
    assert sent[-1][1] == 'url = "https://secret"'
    assert all("secret" not in command for command, _ in sent)
    assert "secret" not in caplog.text
    assert "secret" not in vast.startup_script("abc", ["job.sh"], 1.0, dataset(vast))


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


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell as fake ssh")
def test_upload_arrives_completely(
    vast: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ssh = tmp_path / "bin" / "ssh"
    ssh.parent.mkdir()
    ssh.write_text('#!/bin/bash\nexec bash -c "${@: -1}"\n')
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ssh.parent}:/usr/bin:/bin")
    monkeypatch.setattr(vast, "UPLOAD_DIR", str(tmp_path / "upload"))
    model = tmp_path / "models" / "seed0" / "last" / "model.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(bytes(range(256)) * 1000)
    machine = vast.Machine("host", 22, tmp_path / "key", tmp_path)
    for _ in range(2):
        machine.upload(tmp_path / "models")
    copy = tmp_path / "upload" / "seed0" / "last" / "model.safetensors"
    assert copy.read_bytes() == model.read_bytes()
