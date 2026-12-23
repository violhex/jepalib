# /// script
# requires-python = ">=3.12"
# dependencies = ["boto3==1.45.7", "filelock==4.7.0", "vastai==1.15.1"]
# ///
"""Run a script of this repository on a rented Vast.ai GPU, then destroy the machine.

Save an API key once with `uvx vastai set api-key`. If Vast.ai asks for two-factor authentication,
also run `uvx vastai tfa login`. Then:

    uv run scripts/vast.py offers
    uv run scripts/vast.py run --name timing --exploratory -- scripts/imagenette.sh 3 0
    uv run scripts/vast.py run --name tune --study studies/lejepa-imagenette --step sweep
    uv run scripts/vast.py run --name again --study studies/lejepa-imagenette --step rescore \
        --upload vast_runs/models
    uv run scripts/vast.py watch timing

The machine is destroyed when the script ends, fails, or runs out of time. It also destroys itself
at the time limit, in case this computer is off by then. If `run` is interrupted, `watch` picks it
up again. Needs ssh, scp, and ssh-keygen.

A run belongs to a step of a study or is marked as exploratory. For a step, nothing is rented before
the earlier steps have passed, and the command, hours, and cost come from the plan of the study.

With `--dataset` the machine first unpacks a tar archive from an S3 bucket. This computer signs a
link that expires, so no storage key ever reaches the machine. The key comes from a profile
in `~/.aws`. `--upload` sends a local folder over SSH.

Vast.ai does not tell which SSH host key a machine has. The startup script therefore carries a
random secret, and a machine only counts as the rented one if it proves its host key with it.
"""

import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import secrets
import shlex
import subprocess
import sys
import tarfile
import time
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from importlib import import_module
from pathlib import Path, PurePosixPath
from posixpath import normpath
from tempfile import TemporaryDirectory
from threading import Timer
from typing import Any, Protocol, Self
from uuid import uuid4

from filelock import FileLock, Timeout

logger = logging.getLogger("vast")

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "src" / "jepalib" / "study" / "gate.py"
REPOSITORY = "https://github.com/violhex/jepalib"
IMAGE = "ghcr.io/astral-sh/uv:python3.14-bookworm"
WORKSPACE = "/workspace"
DOWNLOAD_GB = 12.0
START_TIMEOUT = 12 * 60
LINK_SECONDS = 6 * 3600
LINK_FILE = f"{WORKSPACE}/dataset_link"
DATASET_DIR = f"{WORKSPACE}/dataset"
UPLOAD_DIR = f"{WORKSPACE}/upload"
WAITING_SUFFIX = ".waiting"
MAX_TRIES = 3
TRANSFER_TRIES = 5
INPUT_TRIES = 3
CLAIM_SECONDS = 60
UPLOADS_NAME = "upload_tries"
GIT_TIMEOUT = 300
SSH_FAILED = 255
RECORD_NAME = "rental.json"
LABEL_PREFIX = "jepalib-"
FETCHER = "scripts/fetch_dataset.sh"
REFUSED_STATUSES = frozenset({400, 404, 410})
FAILED_STATES = frozenset({"exited", "offline", "stopped", "unknown"})
PROVE_HOST_KEYS = (
    f"cd {WORKSPACE} && test -f started && for file in /etc/ssh/ssh_host_*_key.pub; do "
    "{ cut -d' ' -f1,2 \"$file\"; cat host_secret; } | sha256sum; done"
)

ONSTART = """\
touch ~/.no_auto_tmux
mkdir -p {workspace}/results
cd {workspace}
(umask 077; echo {host_secret} > host_secret)
[ -f deadline ] || echo $(( $(date +%s) + {seconds} )) > deadline
cat > guard.sh <<'GUARD'
while [ "$(date +%s)" -lt "$(cat {workspace}/deadline)" ]; do sleep 20; done
until curl -fsS -X DELETE -H "Authorization: Bearer $CONTAINER_API_KEY" \\
    "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"; do sleep 30; done
GUARD
cat > job.sh <<'JOB'
set -e
git init -q jepalib
cd jepalib
git fetch -q --depth 1 {repository} {commit}
git checkout -q FETCH_HEAD
uv sync --frozen --no-dev --no-progress
{fetch}RESULTS_DIR={workspace}/results bash {command}
JOB
setsid nohup bash guard.sh > guard.log 2>&1 &
if [ ! -f started ]; then
    touch started
    setsid nohup bash -c 'bash job.sh > job.log 2>&1; echo $? > exit_code' > /dev/null 2>&1 &
fi
"""


class VastClient(Protocol):
    """The part of the Vast.ai SDK that this script uses."""

    def show_user(self) -> dict[str, Any]:
        """Return the account, with its remaining credit."""

    def search_offers(self, query: str, order: str, storage: float) -> list[dict[str, Any]]:
        """Return the machines for rent that match a query."""

    def create_instance(self, id: int, **options: Any) -> dict[str, Any]:
        """Rent a machine."""

    def attach_ssh(self, instance_id: int, ssh_key: str) -> dict[str, Any]:
        """Let a public key sign in to a machine."""

    def show_instances(self) -> list[dict[str, Any]]:
        """Return every machine of the account."""

    def destroy_instance(self, id: int) -> dict[str, Any]:
        """Delete a machine and its disk, which ends all charges."""


class StartError(RuntimeError):
    """A machine that did not get ready to run the job."""


class HostKeyError(RuntimeError):
    """A server that did not prove to be the rented machine."""


class OfferGoneError(RuntimeError):
    """An offer that Vast.ai refused to rent out, usually because it is gone."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    """What a rental may cost, and what it needs.

    Attributes:
        max_price: Highest hourly price in dollars.
        max_hours: Hours after which the machine is destroyed.
        max_cost: Highest total in dollars, for the full time and the expected downloads.
        download_gb: Highest expected downloads in GB, with the tries that may repeat.
        min_cores: Lowest number of virtual CPUs.
        min_ghz: Lowest CPU clock rate in GHz.
    """

    max_price: float
    max_hours: float
    max_cost: float
    download_gb: float = DOWNLOAD_GB
    min_cores: int = 12
    min_ghz: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Dataset:
    """A tar archive in an S3 bucket.

    Attributes:
        uri: Location, such as s3://bucket/folder/images.tar.
        sha256: Digest of the archive in hexadecimal.
        profile: Profile in ~/.aws that can read it.
        etag: Version of the archive that links are signed for, from pinned.
    """

    uri: str
    sha256: str
    profile: str
    etag: str | None = None

    def pinned(self) -> tuple[Self, float]:
        """Look up the archive as it is now.

        Returns:
            The dataset with the version of the archive, and its size in GB.
        """
        found = self._client().head_object(**self._location())
        return replace(self, etag=found["ETag"]), found["ContentLength"] / 1e9

    def link(self) -> str:
        """Sign a link that anyone can download the archive with until it expires.

        Returns:
            A curl config with the link, which must stay out of logs and files on this computer. It
            stops working if another archive takes the place of the pinned one.
        """
        version = {"IfMatch": self.etag} if self.etag else {}
        link: str = self._client().generate_presigned_url(
            "get_object", Params=self._location() | version, ExpiresIn=LINK_SECONDS
        )
        header = f"If-Match: {self.etag}".replace('"', '\\"')
        return f'url = "{link}"\n' + (f'header = "{header}"\n' if self.etag else "")

    def _location(self) -> dict[str, str]:
        """Split the location into the names that S3 uses.

        Returns:
            The bucket and the key.
        """
        bucket, _, key = self.uri.removeprefix("s3://").partition("/")
        return {"Bucket": bucket, "Key": key}

    def _client(self) -> Any:
        """Connect to the storage with the profile, including its endpoint.

        Returns:
            The S3 client.

        Raises:
            ValueError: If the endpoint is not encrypted, because links would travel in the open.
        """
        session = import_module("boto3").Session(profile_name=self.profile)
        config = import_module("botocore.config").Config(signature_version="s3v4")
        client = session.client("s3", config=config)
        if not client.meta.endpoint_url.startswith("https://"):
            raise ValueError(f"the endpoint of profile {self.profile} must use https")
        return client


@dataclass(frozen=True, slots=True, kw_only=True)
class Offer:
    """A machine for rent.

    Attributes:
        id: Identifier of the offer.
        machine_id: Identifier of the physical machine, which can have several offers.
        gpu: Name of the GPU.
        cores: Number of virtual CPUs.
        cpu: Name of the CPU.
        country: Location of the machine.
        hourly: Price per hour in dollars, with storage.
        download_price: Price per downloaded GB in dollars.
    """

    id: int
    machine_id: int
    gpu: str
    cores: float
    cpu: str
    country: str
    hourly: float
    download_price: float

    def cost(self, limits: Limits) -> float:
        """Estimate the highest total price of a rental.

        Args:
            limits: Length and downloads of the rental.

        Returns:
            The price in dollars.
        """
        return self.hourly * limits.max_hours + self.download_price * limits.download_gb


@dataclass(frozen=True, slots=True, kw_only=True)
class Rental:
    """A rented machine, saved to disk so that another process can take over.

    Attributes:
        instance_id: Identifier of the machine.
        ends_at: Unix time after which this computer destroys the machine.
        hourly: Price per hour in dollars.
        host_secret: Secret of the startup script, with which the machine proves its host key.
        dataset: Archive that the job waits for, if any.
        upload: Local folder that the job waits for, if any.
        upload_state: State of that folder when the machine was rented, from folder_state.
        purpose: Study and step of the run, or exploratory.
    """

    instance_id: int
    ends_at: float
    hourly: float
    host_secret: str = ""
    dataset: Dataset | None = None
    upload: str | None = None
    upload_state: str | None = None
    purpose: str = "exploratory"

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a saved rental.

        Args:
            path: File to read.

        Returns:
            The rental.
        """
        record = json.loads(path.read_text(encoding="utf-8"))
        dataset = record.pop("dataset", None)
        return cls(**record, dataset=Dataset(**dataset) if dataset else None)

    def save(self, path: Path) -> None:
        """Write the rental to a file that only this user can read.

        Args:
            path: File to write.
        """
        part = path.with_name(f"{path.name}.{uuid4().hex}.part")
        try:
            handle = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with open(handle, "w", encoding="utf-8") as file:
                file.write(json.dumps(asdict(self), indent=2))
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)


def ssh_addresses(row: dict[str, Any]) -> list[tuple[str, int]]:
    """List the addresses where a machine may accept SSH connections.

    Args:
        row: State of the machine.

    Returns:
        Hosts and ports: the machine itself if it has an open port, then the relay of Vast.ai.
    """
    addresses = []
    open_ports = (row.get("ports") or {}).get("22/tcp")
    if row.get("public_ipaddr") and open_ports:
        addresses.append((row["public_ipaddr"].strip(), int(open_ports[0]["HostPort"])))
    if row.get("ssh_host") and row.get("ssh_port"):
        addresses.append((row["ssh_host"], int(row["ssh_port"])))
    return addresses


class Machine:
    """SSH access to a rented machine."""

    def __init__(self, host: str, port: int, key: Path, run_dir: Path) -> None:
        """Remember how to connect.

        Args:
            host: Address of the machine.
            port: SSH port.
            key: Private key.
            run_dir: Folder that receives the host key and the downloaded files.
        """
        self.host = host
        self.port = port
        self.run_dir = run_dir
        self.linked = False
        self.options = [
            "-i",
            str(key.resolve()),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "UserKnownHostsFile=known_hosts",
            "-o",
            "HashKnownHosts=no",
        ]

    def run(self, command: str, text: str = "") -> str:
        """Run a shell command.

        Args:
            command: Command to run.
            text: What the command reads from its standard input.

        Returns:
            What it printed.
        """
        return subprocess.run(
            ["ssh", *self.options, "-p", str(self.port), f"root@{self.host}", command],
            check=True,
            input=text,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            cwd=self.run_dir,
        ).stdout

    def verify_host(self, secret: str) -> None:
        """Check that this is the rented machine, and accept no other host key from then on.

        Args:
            secret: Secret that the startup script put on the machine.

        Raises:
            CalledProcessError: If the machine cannot be reached or has not started the job.
            HostKeyError: If the machine does not prove the host key that it showed.
        """
        proofs = set(self.run(PROVE_HOST_KEYS).split())
        name = self.host if self.port == 22 else f"[{self.host}]:{self.port}"
        known = (self.run_dir / "known_hosts").read_text(encoding="utf-8").splitlines()
        keys = [
            line.split(maxsplit=1)[1].strip()
            for line in known
            if name.lower() in line.split(maxsplit=1)[0].lower().split(",")
        ]
        digests = {hashlib.sha256(f"{key}\n{secret}\n".encode()).hexdigest() for key in keys}
        if not digests or not digests <= proofs:
            raise HostKeyError(f"{name} did not prove its host key")
        self.options[self.options.index("StrictHostKeyChecking=accept-new")] = (
            "StrictHostKeyChecking=yes"
        )

    def download(self, source: str, target: Path) -> None:
        """Copy one file to this computer, where it only gets its name once it is complete.

        Args:
            source: Path on the machine.
            target: Path inside the run folder.
        """
        target.parent.mkdir(parents=True, exist_ok=True)
        part = self.run_dir / f"{uuid4().hex}.part"
        try:
            subprocess.run(
                [
                    "scp",
                    "-q",
                    *self.options,
                    "-P",
                    str(self.port),
                    f"root@{self.host}:{source}",
                    f"./{part.name}",
                ],
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=1800,
                cwd=self.run_dir,
            )
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)

    def send_link(self, dataset: Dataset) -> None:
        """Give the job a link to its dataset once, unless it has unpacked it or ended already.

        Args:
            dataset: Archive to link to.
        """
        done = f"[ -d {DATASET_DIR} ] || [ -f {WORKSPACE}/exit_code ]"
        if self.linked or self.run(f"if {done}; then echo done; fi").strip():
            return
        self.run(
            f"umask 077 && cat > {LINK_FILE}.part && mv {LINK_FILE}.part {LINK_FILE}",
            text=dataset.link(),
        )
        self.linked = True
        logger.info("sent the link to %s", dataset.uri)

    def upload(self, folder: Path, seconds: float, state: str | None = None) -> bool:
        """Send a folder to the machine once the job waits for it, unless it is there already.

        A job that failed earlier never waits, so its machine never gets the folder. The archive
        ends with an empty file of a random name, and the folder only gets its final name when that
        file has arrived, so an interrupted transfer never looks complete. Every try unpacks into a
        folder of its own, so a stalled earlier try cannot publish a later one.

        Args:
            folder: Folder whose content the job finds in UPLOAD_DIR.
            seconds: Time after which the transfer is given up.
            state: What folder_state must return for the folder, or None to accept any.

        Returns:
            Whether the folder is on the machine. If not, the job does not wait for it yet.

        Raises:
            CalledProcessError: If the folder does not arrive completely.
            TimeoutExpired: If the transfer takes too long.
            RuntimeError: If earlier tries, also of an earlier watch, used up the traffic that the
                cost limit allows for.
            OSError: If a file cannot be read, or if the folder is not in the expected state or
                changes in the meantime.
        """
        ends_at = time.monotonic() + seconds
        answer = self.run(
            f"if [ -d {UPLOAD_DIR} ]; then echo ready; "
            f"elif [ -f {UPLOAD_DIR}{WAITING_SUFFIX} ] && [ ! -f {WORKSPACE}/exit_code ]; "
            "then echo waiting; fi"
        ).strip()
        if answer != "waiting":
            return answer == "ready"
        record = self.run_dir / UPLOADS_NAME
        tries = int(record.read_text(encoding="utf-8")) if record.exists() else 0
        if tries >= INPUT_TRIES:
            raise RuntimeError(f"sending {folder} failed {INPUT_TRIES} times")
        before = folder_state(folder)
        if state is not None and before != state:
            raise OSError(f"{folder} changed since the machine was rented")
        token = uuid4().hex
        part = f"{UPLOAD_DIR}.{token}.part"
        last = f".complete-{token}"
        command = (
            f"mkdir {part} && tar -x -C {part} && rm {part}/{last} && mv -T {part} {UPLOAD_DIR} || "
            f"{{ code=$?; rm -rf {part}; exit $code; }}"
        )
        record.write_text(str(tries + 1), encoding="utf-8")
        process = subprocess.Popen(
            ["ssh", *self.options, "-p", str(self.port), f"root@{self.host}", command],
            stdin=subprocess.PIPE,
            cwd=self.run_dir,
        )
        assert process.stdin is not None
        timer = Timer(max(0.0, ends_at - time.monotonic()), process.kill)
        timer.start()
        try:
            with process.stdin, tarfile.open(fileobj=process.stdin, mode="w|") as archive:
                archive.add(folder, ".")
                if folder_state(folder) != before:
                    raise OSError(f"{folder} changed while it was sent")
                archive.addfile(tarfile.TarInfo(last))
        except BrokenPipeError:
            logger.warning("the machine stopped reading %s", folder)
        finally:
            code = process.wait()
            timer.cancel()
        if code and time.monotonic() >= ends_at:
            raise subprocess.TimeoutExpired("ssh", seconds)
        if code:
            raise subprocess.CalledProcessError(code, "ssh")
        logger.info("sent %s", folder)
        return True

    def exit_code(self) -> int | None:
        """Read how the job ended.

        Returns:
            The exit code of the job, or None while it is running.
        """
        text = self.run(f"cat {WORKSPACE}/exit_code 2>/dev/null || true").strip()
        return int(text) if text else None

    def sync_results(self) -> None:
        """Download the job log and every result file that is new or has changed."""
        self.download(f"{WORKSPACE}/job.log", self.run_dir / "job.log")
        listing = self.run(f"cd {WORKSPACE}/results && find . -type f -exec sha256sum {{}} +")
        for line in listing.splitlines():
            digest, _, name = line.partition("  ")
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unexpected file name on the machine: {name!r}")
            target = self.run_dir / "results" / relative
            if target.is_file() and _sha256(target) == digest:
                continue
            self.download(f"{WORKSPACE}/results/{relative}", target)
            logger.info("copied %s", relative)

    def verify_results(self) -> None:
        """Check that every result file arrived intact.

        Raises:
            RuntimeError: If a file is missing or differs.
        """
        listing = self.run(f"cd {WORKSPACE}/results && find . -type f -exec sha256sum {{}} +")
        for line in listing.splitlines():
            digest, _, name = line.partition("  ")
            target = self.run_dir / "results" / PurePosixPath(name)
            if not target.is_file() or _sha256(target) != digest:
                raise RuntimeError(f"{name} did not arrive intact")


def apply_study(args: Namespace) -> None:
    """Take the command and the limits of a run from a study, if the study allows the step.

    Args:
        args: Parsed flags of the run command, changed in place.

    Raises:
        SystemExit: If the step may not start, or if the machine would not see the same files.
    """
    spec = importlib.util.spec_from_file_location("jepalib_study_gate", GATE)
    assert spec is not None and spec.loader is not None
    gate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gate
    spec.loader.exec_module(gate)

    root = args.study.resolve()
    commit = _git("rev-parse", "HEAD")
    try:
        study = gate.Study(root)
        study.require_ready(gate.Step(args.step))
        args.claim = study.before(gate.Step(args.step))[:8]
        if args.step == gate.Step.RESCORE:
            study.find_models(args.upload)
    except gate.StudyError as error:
        raise SystemExit(f"error: {error}") from error
    if not root.is_relative_to(ROOT):
        raise SystemExit(f"error: {root} is outside this repository")
    planned = Path(study.plan.script)
    script = (ROOT / planned).resolve()
    if planned.is_absolute() or not script.is_relative_to(ROOT):
        raise SystemExit(f"error: {study.plan.script} must be relative to this repository")
    if not script.is_file():
        raise SystemExit(f"error: {study.plan.script} does not exist")
    relative = script.relative_to(ROOT).as_posix()
    untracked = ["."]
    if args.upload and (upload := args.upload.resolve()).is_relative_to(ROOT):
        untracked.append(f":(exclude,literal){upload.relative_to(ROOT).as_posix()}")
    dirty = "error: commit and push first, the machine runs the current commit"
    if (
        _git("status", "--porcelain", "--untracked-files=no")
        or _git("ls-files", "--others", "--exclude-standard", "--", *untracked)
        or any(
            name.endswith(".json")
            for name in _git("ls-files", "--others", "--", f":(literal){root}").splitlines()
        )
        or not _git("branch", "--remotes", "--contains", commit)
        or _git("rev-parse", "HEAD") != commit
    ):
        raise SystemExit(dirty)
    if args.commit:
        try:
            named = _git("rev-parse", "--verify", "--end-of-options", f"{args.commit}^{{commit}}")
        except subprocess.CalledProcessError as error:
            raise SystemExit(dirty) from error
        if named != commit:
            raise SystemExit(dirty)
    mode = _git("--literal-pathspecs", "ls-tree", "--format=%(objectmode)", commit, "--", relative)
    if mode not in ("100644", "100755"):
        raise SystemExit(f"error: {relative} is not a regular file in the selected commit")

    args.max_hours = study.plan.max_hours[args.step]
    args.max_cost = study.plan.max_cost[args.step]
    args.commit = commit
    args.command = [
        f"./{relative}" if relative.startswith("-") else relative,
        root.relative_to(ROOT).as_posix(),
        args.step,
    ]


def _git(*command: str) -> str:
    """Run git in this repository.

    Args:
        *command: Arguments of git.

    Returns:
        What it printed.
    """
    return subprocess.check_output(["git", *command], text=True, cwd=ROOT).strip()


def connect_to_vast() -> VastClient:
    """Sign in to Vast.ai with the login of its command line.

    The SDK only knows the API key. Like the command line, this prefers the session of
    `vastai tfa login`, which accounts with two-factor authentication need.

    Returns:
        The client.
    """
    session = Path(import_module("vastai.cli.util").TFAKEY_FILE)
    key = session.read_text(encoding="utf-8").strip() if session.exists() else None
    client: VastClient = import_module("vastai").VastAI(api_key=key or None)
    return client


def find_offers(client: VastClient, gpu: str, disk: int, limits: Limits) -> list[Offer]:
    """Search for machines that fit the job and the limits.

    Machines in China are left out, since GitHub and PyPI are often slow or blocked there.

    Args:
        client: Vast.ai client.
        gpu: Name of the GPU, such as RTX_4090.
        disk: Disk space in GB.
        limits: What the rental may cost.

    Returns:
        The best offer of every machine, cheapest first.
    """
    query = (
        f"gpu_name={gpu} num_gpus=1 cpu_arch=amd64 cuda_vers>=13.0 reliability>0.98 "
        f"cpu_cores_effective>={limits.min_cores} cpu_ram>=32 inet_down>=300 direct_port_count>=1 "
        f"disk_space>={disk} duration>={limits.max_hours / 24 + 0.1:.2f} "
        f"dph_total<={limits.max_price} geolocation notin [CN]"
    )
    if limits.min_ghz:
        query += f" cpu_ghz>={limits.min_ghz}"
    offers = [
        Offer(
            id=row["id"],
            machine_id=row["machine_id"],
            gpu=row["gpu_name"],
            cores=row["cpu_cores_effective"],
            cpu=row.get("cpu_name") or "unknown CPU",
            country=row.get("geolocation") or "unknown",
            hourly=row["dph_total"],
            download_price=row["inet_down_cost"],
        )
        for row in client.search_offers(query=query, order="dph_total", storage=float(disk))
    ]
    best: dict[int, Offer] = {}
    for offer in sorted(offers, key=lambda offer: offer.cost(limits)):
        if offer.cost(limits) <= limits.max_cost:
            best.setdefault(offer.machine_id, offer)
    return list(best.values())


def find_instance(client: VastClient, instance_id: int) -> dict[str, Any] | None:
    """Look up a rented machine in the list of all machines.

    Vast.ai does not let every login ask for a single machine.

    Args:
        client: Vast.ai client.
        instance_id: Machine to look up.

    Returns:
        The state of the machine, or None if it is not listed.
    """
    return next((row for row in client.show_instances() if row["id"] == instance_id), None)


def rent(
    client: VastClient,
    offer: Offer,
    script: str,
    public_key: str,
    disk: int,
    name: str,
    hours: float,
    host_secret: str,
    dataset: Dataset | None = None,
    upload: Path | None = None,
) -> Rental:
    """Rent a machine and start the job on it.

    Args:
        client: Vast.ai client.
        offer: Machine to rent.
        script: Startup script.
        public_key: SSH key that may sign in.
        disk: Disk space in GB.
        name: Name of the run.
        hours: Hours after which the machine is destroyed.
        host_secret: Secret in the startup script.
        dataset: Archive that the job waits for, if any.
        upload: Local folder that the job waits for, if any.

    Returns:
        The rental.

    Raises:
        OfferGoneError: If Vast.ai refuses, for example because the machine is already taken.
    """
    upload_state = folder_state(upload) if upload else None
    try:
        created = client.create_instance(
            offer.id,
            image=IMAGE,
            disk=disk,
            label=f"{LABEL_PREFIX}{name}",
            onstart_cmd=script,
            ssh=True,
            direct=True,
            cancel_unavail=True,
        )
    except Exception as error:
        response = getattr(error, "response", None)
        if response is not None and response.status_code in REFUSED_STATUSES:
            raise OfferGoneError(f"offer {offer.id} was refused: {response.text[:300]}") from error
        raise
    rental = Rental(
        instance_id=int(created["new_contract"]),
        ends_at=time.time() + hours * 3600,
        hourly=offer.hourly,
        host_secret=host_secret,
        dataset=dataset,
        upload=str(upload.resolve()) if upload else None,
        upload_state=upload_state,
    )
    try:
        client.attach_ssh(rental.instance_id, public_key)
    except BaseException:
        destroy(client, rental.instance_id)
        raise
    return rental


def find_claim(client: VastClient, name: str, before: int | None = None) -> int | None:
    """Look for a machine of the account that already works on a run.

    Args:
        client: Vast.ai client.
        name: Name of the run, which every machine carries as its label.
        before: Only count machines that were rented before this one.

    Returns:
        The identifier of the oldest such machine, or None.
    """
    label = f"{LABEL_PREFIX}{name}"
    machines = [int(item["id"]) for item in client.show_instances() if item.get("label") == label]
    return min((id for id in machines if before is None or id < before), default=None)


def destroy(client: VastClient, instance_id: int, attempts: int = 10, wait: float = 15.0) -> None:
    """Destroy a machine and check that it is gone.

    Args:
        client: Vast.ai client.
        instance_id: Machine to destroy.
        attempts: Number of tries.
        wait: Seconds between tries.

    Raises:
        RuntimeError: If the machine still exists after the last try.
    """
    for _ in range(attempts):
        try:
            client.destroy_instance(instance_id)
        except Exception as error:
            logger.warning("could not destroy machine %d yet: %s", instance_id, error)
        try:
            if find_instance(client, instance_id) is None:
                logger.info("machine %d is destroyed", instance_id)
                return
        except Exception as error:
            logger.warning("could not list the machines: %s", error)
        time.sleep(wait)
    raise RuntimeError(
        f"machine {instance_id} may still be running, destroy it on "
        "https://cloud.vast.ai/instances/"
    )


def connect(client: VastClient, rental: Rental, key: Path, run_dir: Path, wait: float) -> Machine:
    """Wait until a machine runs and accepts SSH connections.

    Args:
        client: Vast.ai client.
        rental: Machine to connect to.
        key: Private key.
        run_dir: Folder of the run.
        wait: Seconds between tries.

    Returns:
        The connected machine.

    Raises:
        StartError: If the machine fails to start or takes too long.
    """
    give_up_at = min(time.time() + START_TIMEOUT, rental.ends_at)
    status = None
    problem: object = "it was never listed"
    while time.time() < give_up_at:
        try:
            row = find_instance(client, rental.instance_id)
        except OSError as error:
            logger.warning("could not reach Vast.ai: %s", error)
            row = None
        if row is None:
            time.sleep(wait)
            continue
        if row.get("actual_status") != status:
            status = row.get("actual_status")
            logger.info("machine %d is %s", rental.instance_id, status or "being set up")
        if status in FAILED_STATES:
            raise StartError(f"the machine is {status}: {row.get('status_msg')}")
        problem = row.get("status_msg")
        for host, port in ssh_addresses(row) if status == "running" else ():
            machine = Machine(host, port, key, run_dir)
            try:
                machine.verify_host(rental.host_secret)
            except subprocess.CalledProcessError as error:
                problem = error.stderr
            except (subprocess.TimeoutExpired, HostKeyError) as error:
                problem = error
            else:
                return machine
        time.sleep(wait)
    raise StartError(f"machine {rental.instance_id} did not start in time: {problem}")


def send_inputs(machine: Machine, rental: Rental) -> bool:
    """Send what the job waits for, unless it is there already.

    Args:
        machine: Machine that runs the job.
        rental: Rental that names the dataset and the folder to send.

    Returns:
        Whether everything arrived. If not, the job does not wait for the folder yet or the
        connection was lost, and a later try may work.

    Raises:
        CalledProcessError: If the machine itself refuses the inputs.
        OSError: If the folder cannot be read or changes in the meantime.
    """
    try:
        if rental.dataset:
            machine.send_link(rental.dataset)
        if rental.upload:
            seconds = rental.ends_at - time.time()
            return machine.upload(Path(rental.upload), seconds, rental.upload_state)
    except subprocess.TimeoutExpired as error:
        logger.warning("could not send the inputs, trying again: %s", error)
        return False
    except subprocess.CalledProcessError as error:
        if error.returncode != SSH_FAILED:
            raise
        logger.warning("could not send the inputs, trying again: %s", error)
        return False
    return True


def watch(client: VastClient, rental: Rental, key: Path, run_dir: Path, wait: float = 30.0) -> int:
    """Watch a machine, unless another process does so already.

    Args:
        client: Vast.ai client.
        rental: Machine to watch.
        key: Private key.
        run_dir: Folder that receives the results.
        wait: Seconds between checks.

    Returns:
        The exit code of the job.

    Raises:
        BlockingIOError: If another process watches the run. The machine is left running.
        ValueError: If the machine has no secret to prove its host key with. It is left running.
    """
    if not rental.host_secret:
        raise ValueError(
            f"machine {rental.instance_id} was rented by an older version of this script, which "
            "can still watch it; destroy works with this one"
        )
    lock = FileLock(run_dir / "watch.lock", blocking=False)
    try:
        lock.acquire()
    except Timeout as error:
        raise BlockingIOError(f"another process is watching {run_dir}") from error
    try:
        return _watch(client, rental, key, run_dir, wait)
    finally:
        lock.release()


def _watch(client: VastClient, rental: Rental, key: Path, run_dir: Path, wait: float) -> int:
    """Copy results while the job runs, then destroy the machine.

    Every check also asks Vast.ai about the machine. That notices when it is gone, and keeps a
    two-factor session from expiring. A lost connection does not end the run. An interruption with
    Ctrl+C leaves the machine running, so that watch can be called again.

    Args:
        client: Vast.ai client.
        rental: Machine to watch.
        key: Private key.
        run_dir: Folder that receives the results.
        wait: Seconds between checks.

    Returns:
        The exit code of the job.

    Raises:
        StartError: If the machine does not get ready.
        LookupError: If the machine disappears.
        TimeoutError: If the job runs out of time.
        CalledProcessError: If the machine keeps refusing the inputs of the job.
        OSError: If the folder to upload stays unreadable.
    """
    try:
        machine = connect(client, rental, key, run_dir, wait)
        logger.info("the job is running")
        delivered = False
        failures = 0
        while time.time() < rental.ends_at:
            try:
                if find_instance(client, rental.instance_id) is None:
                    raise LookupError(f"machine {rental.instance_id} no longer exists")
            except OSError as error:
                logger.warning("could not reach Vast.ai: %s", error)
            if not delivered:
                try:
                    delivered = send_inputs(machine, rental)
                except (subprocess.CalledProcessError, OSError) as error:
                    failures += 1
                    if failures == TRANSFER_TRIES:
                        raise
                    logger.warning("sending the inputs failed, trying again: %s", error)
            try:
                code = machine.exit_code()
                machine.sync_results()
                if code is not None:
                    machine.verify_results()
                    logger.info("the job ended with exit code %d", code)
                    break
            except (subprocess.SubprocessError, RuntimeError) as error:
                logger.warning("lost contact, trying again: %s", error)
            time.sleep(wait)
        else:
            raise TimeoutError("the job ran out of time")
    except Exception:
        destroy(client, rental.instance_id)
        raise
    destroy(client, rental.instance_id)
    return code


def ensure_key(path: Path) -> str:
    """Create an SSH key for rented machines, unless it exists.

    Args:
        path: Path of the private key.

    Returns:
        The public key.
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "jepalib-vast", "-f", str(path)],
            check=True,
            stdin=subprocess.DEVNULL,
        )
    return path.with_name(f"{path.name}.pub").read_text(encoding="utf-8").strip()


def startup_script(
    commit: str,
    command: Sequence[str],
    hours: float,
    host_secret: str,
    dataset: Dataset | None = None,
    wait_for_upload: bool = False,
    delay: int = 0,
) -> str:
    """Build the script that a machine runs when it starts.

    Args:
        commit: Commit to check out, which must be on GitHub.
        command: Script of the repository and its arguments.
        hours: Hours after which the machine destroys itself.
        host_secret: Secret with which the machine proves its SSH host key.
        dataset: Archive to unpack before the command, which finds it in DATASET_DIR.
        wait_for_upload: Whether the command needs an uploaded folder, which it finds in
            UPLOAD_DIR.
        delay: Seconds before the command starts, so that a machine that turns out to be a
            duplicate is destroyed first.

    Returns:
        The script.
    """
    fetch = f"sleep {delay}\n" if delay else ""
    if dataset:
        digest = shlex.quote(dataset.sha256)
        fetch += f"bash {FETCHER} {LINK_FILE} {digest} {DATASET_DIR}\n"
        fetch += f"export DATASET_DIR={DATASET_DIR}\n"
    if wait_for_upload:
        fetch += f"touch {UPLOAD_DIR}{WAITING_SUFFIX}\n"
        fetch += f"until [ -d {UPLOAD_DIR} ]; do sleep 5; done\nexport UPLOAD_DIR={UPLOAD_DIR}\n"
    return ONSTART.format(
        workspace=WORKSPACE,
        repository=REPOSITORY,
        commit=shlex.quote(commit),
        command=shlex.join(command),
        fetch=fetch,
        host_secret=shlex.quote(host_secret),
        seconds=round(hours * 3600),
    )


def _sha256(path: Path) -> str:
    """Hash a file.

    Args:
        path: File to hash.

    Returns:
        The digest in hexadecimal.
    """
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def folder_state(folder: Path) -> str:
    """Summarize the content of a folder.

    Args:
        folder: Folder to look at.

    Returns:
        A digest of the name and the content of every file, and of the names of all folders.
    """
    paths = sorted((path.relative_to(folder).as_posix(), path) for path in folder.rglob("*"))
    lines = [[name, _sha256(path) if path.is_file() else ""] for name, path in paths]
    return hashlib.sha256(json.dumps(lines).encode()).hexdigest()


def find_commit(ref: str, path: str) -> str:
    """Find the commit that a rented machine should run.

    Fetches into an empty repository, as the machine does, so a commit that only exists here fails
    and one that only exists on GitHub does not.

    Args:
        ref: Full hash, branch, or tag to fetch from REPOSITORY.
        path: Path of a file that the commit must have, from the root of the repository.

    Returns:
        The full hash, which keeps naming the same code when a branch moves on.

    Raises:
        LookupError: If the commit cannot be fetched or does not have the file.
    """
    with TemporaryDirectory(ignore_cleanup_errors=True) as folder:

        def git(*args: str) -> str:
            """Run Git in the empty repository and return what it prints."""
            return subprocess.run(
                ["git", *args],
                cwd=folder,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                text=True,
                timeout=GIT_TIMEOUT,
            ).stdout.strip()

        try:
            git("init", "-q")
            git("fetch", "-q", "--depth", "1", REPOSITORY, ref)
            commit = git("rev-parse", "FETCH_HEAD^{commit}")
        except subprocess.CalledProcessError as error:
            raise LookupError(f"could not fetch {ref}: {error.stderr.strip()}") from error
        except subprocess.TimeoutExpired as error:
            raise LookupError(f"{REPOSITORY} did not answer in time") from error
        try:
            git("cat-file", "-e", f"{commit}:{normpath(path)}")
        except subprocess.CalledProcessError as error:
            raise LookupError(f"{ref} has no {path}") from error
    return commit


def _folder_gigabytes(folder: Path) -> float:
    """Add up the files of a folder.

    Args:
        folder: Folder to measure.

    Returns:
        The size in GB.
    """
    return sum(path.lstat().st_size for path in folder.rglob("*") if path.is_file()) / 1e9


def _parse_args(argv: Sequence[str] | None) -> Namespace:
    """Parse the command line.

    Args:
        argv: Arguments, or None to read them from the process.

    Returns:
        The parsed flags.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("vast_runs"), help="Folder of all runs")
    parser.add_argument("--key", type=Path, default=Path.home() / ".ssh" / "jepalib_vast")
    commands = parser.add_subparsers(dest="action", required=True)

    search = ArgumentParser(add_help=False)
    search.add_argument("--gpu", default="RTX_4090", help="GPU name, with underscores")
    search.add_argument(
        "--disk", type=int, default=40, help="Disk space in GB, without --dataset and --upload"
    )
    search.add_argument("--min_cores", type=int, default=12, help="Fewest virtual CPUs")
    search.add_argument("--min_ghz", type=float, default=0.0, help="Lowest CPU clock rate")
    search.add_argument("--max_price", type=float, default=0.7, help="Dollars per hour")
    search.add_argument("--max_hours", type=float, default=1.0, help="Hours until destruction")
    search.add_argument("--max_cost", type=float, default=2.0, help="Dollars for the whole run")
    search.add_argument("--dataset", help="Tar archive to unpack first, as s3://bucket/key")
    search.add_argument("--dataset_sha256", help="SHA-256 of that archive")
    search.add_argument("--aws_profile", default="r2", help="AWS profile that can read it")
    commands.add_parser("offers", parents=[search], help="List machines that fit")

    run = commands.add_parser("run", parents=[search], help="Rent a machine and run a script")
    run.add_argument("--name", required=True, help="Name of the run and of its folder")
    run.add_argument("--commit", help="Commit to run, the current one by default")
    run.add_argument("--upload", type=Path, help="Local folder to send to the machine")
    purpose = run.add_mutually_exclusive_group(required=True)
    purpose.add_argument("--study", type=Path, help="Study folder that decides what may run")
    purpose.add_argument(
        "--exploratory", action="store_true", help="Not a step of a study, so not a result either"
    )
    run.add_argument("--step", choices=("short", "sweep", "confirm", "rescore"), help="Study step")
    run.add_argument("command", nargs="*", help="Script and its arguments, after --")

    for name, text in (("watch", "Pick up a run again"), ("destroy", "End a run now")):
        commands.add_parser(name, help=text).add_argument("name")
    args = parser.parse_args(argv)
    if getattr(args, "dataset", None) and not args.dataset_sha256:
        parser.error("--dataset needs --dataset_sha256")
    if getattr(args, "dataset_sha256", None):
        if not re.fullmatch(r"[0-9a-fA-F]{64}", args.dataset_sha256):
            parser.error("--dataset_sha256 must have 64 hexadecimal digits")
        args.dataset_sha256 = args.dataset_sha256.lower()
    if args.action == "run" and args.study and (args.command or not args.step):
        parser.error("--study needs --step, and takes the command from the plan")
    if args.action == "run" and args.step == "rescore" and not args.upload:
        parser.error("rescore needs --upload with the models of the sweep and the confirmation")
    if args.action == "run" and args.exploratory and (args.step or not args.command):
        parser.error("--exploratory needs a command and no --step")
    if getattr(args, "upload", None) and not args.upload.is_dir():
        parser.error(f"{args.upload} is not a folder")
    if getattr(args, "upload", None):
        links = [path for path in args.upload.rglob("*") if path.is_symlink()]
        if links:
            parser.error(f"{links[0]} is a link, the machine would not get the file behind it")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments, or None to read them from the process.

    Returns:
        The exit code.
    """
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    if args.action == "run" and args.study:
        apply_study(args)
    client = connect_to_vast()

    if args.action in ("watch", "destroy"):
        run_dir = args.output / args.name
        rental = Rental.load(run_dir / RECORD_NAME)
        if args.action == "destroy":
            destroy(client, rental.instance_id)
            return 0
        return watch(client, rental, args.key, run_dir)

    dataset, dataset_gb = None, 0.0
    if args.dataset:
        dataset = Dataset(uri=args.dataset, sha256=args.dataset_sha256, profile=args.aws_profile)
        dataset, dataset_gb = dataset.pinned()
        logger.info("dataset: %.1f GB", dataset_gb)
    upload = getattr(args, "upload", None)
    upload_gb = _folder_gigabytes(upload) if upload else 0.0
    if upload:
        logger.info("upload: %.1f GB", upload_gb)
    limits = Limits(
        max_price=args.max_price,
        max_hours=args.max_hours,
        max_cost=args.max_cost,
        download_gb=DOWNLOAD_GB + INPUT_TRIES * (dataset_gb + upload_gb),
        min_cores=args.min_cores,
        min_ghz=args.min_ghz,
    )
    disk = args.disk + math.ceil((dataset_gb + upload_gb) * 1.1)
    offers = find_offers(client, args.gpu, disk, limits)
    for offer in offers[:10]:
        logger.info(
            "offer %d: %s, %.0f cores, %s, %s, $%.3f/h, at most $%.2f",
            offer.id,
            offer.gpu,
            offer.cores,
            offer.cpu,
            offer.country,
            offer.hourly,
            offer.cost(limits),
        )
    if not offers:
        logger.error("no machine fits the limits")
        return 1
    if args.action == "offers":
        return 0

    credit = float(client.show_user()["credit"])
    logger.info("credit: $%.2f", credit)
    if credit < offers[0].cost(limits):
        logger.error("not enough credit for the full time")
        return 1

    ref = args.commit or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).parent
    )
    try:
        commit = find_commit(ref.strip(), FETCHER if dataset else args.command[0])
    except LookupError as error:
        logger.error("%s", error)
        return 1
    purpose = f"{args.study.resolve().name}/{args.step}" if args.study else "exploratory"
    label = f"{purpose}/{args.claim}" if args.study else args.name
    if args.study and (claim := find_claim(client, label)) is not None:
        logger.error("machine %d already works on %s", claim, purpose)
        return 1
    run_dir = args.output / args.name
    run_dir.mkdir(parents=True)
    public_key = ensure_key(args.key)
    tries = 0
    spent = 0.0
    for offer in offers:
        if tries == MAX_TRIES:
            break
        if spent + offer.cost(limits) > limits.max_cost:
            logger.warning("offer %d does not fit what is left of the limit", offer.id)
            continue
        host_secret = secrets.token_hex(32)
        script = startup_script(
            commit,
            args.command,
            limits.max_hours,
            host_secret,
            dataset,
            args.upload is not None,
            CLAIM_SECONDS if args.study else 0,
        )
        try:
            rental = rent(
                client,
                offer,
                script,
                public_key,
                disk,
                label,
                limits.max_hours,
                host_secret,
                dataset,
                args.upload,
            )
        except OfferGoneError as error:
            logger.warning("%s", error)
            continue
        tries += 1
        rental = replace(rental, purpose=purpose)
        rental.save(run_dir / RECORD_NAME)
        logger.info("rented machine %d with offer %d", rental.instance_id, offer.id)
        if args.study:
            try:
                claim = find_claim(client, label, rental.instance_id)
            except BaseException:
                destroy(client, rental.instance_id)
                raise
            if claim is not None:
                logger.error("machine %d started on %s at the same time", claim, purpose)
                destroy(client, rental.instance_id)
                return 1
        try:
            return watch(client, rental, args.key, run_dir)
        except StartError as error:
            started = rental.ends_at - 3600 * limits.max_hours
            spent += (time.time() - started) / 3600 * offer.hourly
            spent += offer.download_price * limits.download_gb
            logger.warning("%s; $%.2f counted against the budget", error, spent)
    logger.error("no machine started")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
