"""Crash-recoverable storage for imitation-learning demonstrations.

Invariants this module exists to uphold:
1. The manifest alone defines committed episodes - unreferenced files are
   never promoted; a missing referenced file raises.
2. Locks/journals/staging/backups live under ``<root>/.zerorl-internal/``
   keyed by canonical store path, so stores can never see each other's artifacts.
3. Overwrite phases are journaled BEFORE each mutation; recovery decides from
   journal + live-store identity, never from directory existence.
4. store_id/generation identify the store; a stale handle raises
   StoreIdentityError instead of reading a successor's tensors.
5. Writers serialize on a per-store FileLock; an ambiguous append commit is
   resolved explicitly, never blind-rolled-back.

Legacy (protocol v1) stores need explicit offline ``migrate()`` - old
writers cannot be fenced by the lock.
"""
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from filelock import FileLock
from torch import Tensor
from torch.utils.data import Dataset
from zerorl.errors import (DemonstrationIntegrityError, StoreRecoveryError,
                           LegacyMigrationRequiredError, CommitOutcomeUnknownError,
                           StoreIdentityError)


# done_type encoding, shared with both collectors in zerorl.functions.
STEP, TERMINATED, TRUNCATED = 0, 1, 2
_INTERNAL_KEYS = {"episode_id", "file", "num_steps", "obs_dim",
                  "action_dtype", "action_dim", "created_at", "idempotency_key"}
_TMP_SUFFIX = ".tmp"
_INTERNAL_DIR = ".zerorl-internal"
_JOURNAL_FIELDS = frozenset({"transaction_id", "store_key", "store_name", "old_store_id",
    "new_store_id", "old_generation", "new_generation", "phase"})
_TX_PHASES = frozenset({"prepared", "old_moved", "new_installed", "committed", "cleaned"})


def _dump(obj: Any) -> str:
    """Serialise to JSON, preserving the historical error wording."""
    try:
        return json.dumps(obj)
    except TypeError as e:
        raise TypeError(f"Metadata can't serialized {e}") from e


def _atomic_write(path: Path, write) -> None:
    """Publish ``write(fh)`` at ``path`` via a unique temp file, fsync, rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=_TMP_SUFFIX)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        with open(tmp_path, "wb") as fh:
            write(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write(path, lambda fh: fh.write(text.encode("utf-8")))


def _fsync_dir(path: Path) -> None:
    """fsync: make a completed rename durable in the
    parent directory (spec section 5, steps 12/16: "where supported").

    Platforms/filesystems without directory fsync are tolerated - the rename
    itself always holds within the page cache, so a process crash (the case
    these transactions defend against) never loses it.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@dataclass
class Episode:
    episode_id: str
    observations: Tensor
    actions: Tensor
    done_type: Tensor
    metadata: dict[str, Any]

@dataclass(frozen=True)
class ActionSpec:
    kind: Literal["continuous", "discrete"]
    shape: tuple[int, ...]
    n: int | None = None

@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype

class DemonstrationStore:
    FORMAT_VERSION = 1
    # Storage protocol (separate from the manifest SCHEMA version): locked
    # writers, journaled overwrites, identity-bearing manifests
    # (store_id/generation/next_episode_index). A manifest without this
    # field is legacy and requires an explicit migration (spec section 8).
    PROTOCOL_VERSION = 2
    # Set on every construction path (_open_or_create / _replace_store).
    _store_id: str
    _generation: int

    @staticmethod
    def _store_key(demo_root: Path) -> str:
        """Stable key from the RESOLVED path (spec 4): two handles reaching
        the same real directory share one lock/transaction namespace, and
        two distinct stores can never collide."""
        return hashlib.sha256(os.path.realpath(str(demo_root)).encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _validate_demo_name(demo_name: str) -> None:
        """``demo_name`` must be ONE path component under ``root`` (spec 5):
        recovery, locks and transactions address a store by its canonical
        single-component location, so a nested or absolute name would be
        silently unrecoverable - express nesting through ``root=`` instead.
        """
        if not isinstance(demo_name, str) or not demo_name.strip():
            raise ValueError(
                "demo_name must be a non-empty single path component, "
                f"got {demo_name!r}; express nesting through root=")
        if demo_name in (".", ".."):
            raise ValueError(f"demo_name {demo_name!r} is not a valid store name")
        if demo_name == ".zerorl-internal":
            raise ValueError(
                "demo_name '.zerorl-internal' is reserved for zeroRL's "
                "internal locks and transactions")
        # Separators imply absolute paths, so one guard covers both.
        if "/" in demo_name or "\\" in demo_name or os.sep in demo_name:
            raise ValueError(
                f"demo_name {demo_name!r} must be a single relative path "
                "component without separators; express nesting through "
                "root= (e.g. root='demonstrations/robot', demo_name='pusher')")

    def _setup(self, root: str | Path, state_spec: TensorSpec,
               action_spec: ActionSpec, demo_name: str, device) -> None:
        """Bind paths and the per-store lock. ``demo_name`` is validated
        BEFORE any mkdir, so an invalid name leaves no partial directory
        creation behind (spec section 9H)."""
        self._validate_demo_name(demo_name)
        self.root = Path(root)
        self.demo_name = demo_name
        self.demo_root = self.root / demo_name
        self.state_spec = state_spec
        self.action_spec = action_spec
        self.episodes_dir = self.demo_root / "episodes"
        self.manifest_path = self.demo_root / "manifest.json"
        self.device = device
        self._key = self._store_key(self.demo_root)
        # Reserved namespace keyed by canonical store location (spec 4); the
        # lock sits OUTSIDE the dir an overwrite swaps out, so it survives it.
        self.root.mkdir(parents=True, exist_ok=True)
        self._internal = self.root / _INTERNAL_DIR
        (self._internal / "locks").mkdir(parents=True, exist_ok=True)
        (self._internal / "transactions").mkdir(parents=True, exist_ok=True)
        self._lock = FileLock(
            str(self._internal / "locks" / f"{self._key}.lock"))

    def __init__(self, root: str | Path,
                 state_spec: TensorSpec,
                 action_spec: ActionSpec,
                 demo_name: str,
                 device = torch.device("cpu"),
                 normalize: bool = False,
                 overwrite: bool = False) -> None:
        """``normalize`` declares whether ``observations`` are already
        normalized (what the agent acted on) or raw env output. It is recorded
        in the manifest so DemonstrationDataset can refuse a scale mismatch.

        ``overwrite=True`` replaces any existing store with a fresh one via a
        journaled two-phase swap; the previous store stays recoverable until
        the swap has fully succeeded.
        """
        self._setup(root, state_spec, action_spec, demo_name, device)
        with self._lock:
            self._reject_unsafe_paths()
            self._recover_transactions()
            if overwrite and self.demo_root.exists():
                self._replace_store(normalize)
            else:
                self._open_or_create(normalize)

    # -- helpers ------------------------------------------------------------

    def _now(self): return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())

    def _read_manifest(self) -> dict:
        try:
            text = self.manifest_path.read_text()
        except FileNotFoundError:
            raise DemonstrationIntegrityError(
                f"manifest {self.manifest_path} is gone; the store was deleted "
                "or replaced while this handle was open") from None
        try:
            disk = json.loads(text)
        except ValueError as e:
            # Never guess which files were meant to be committed (spec 12).
            raise DemonstrationIntegrityError(
                f"manifest {self.manifest_path} is not valid JSON ({e}); "
                "refusing to guess the committed episodes") from e
        if isinstance(disk, dict) and "protocol_version" not in disk:
            # Never silently adopt a legacy store an old writer may still
            # be using (spec 8): adoption is explicit.
            raise LegacyMigrationRequiredError(
                f"store {self.demo_root} uses the legacy storage protocol "
                "(manifest has no protocol_version); legacy writers cannot "
                "be fenced by the new lock - STOP all legacy writers, then "
                "run DemonstrationStore.migrate(root, state_spec, "
                "action_spec, demo_name=...) to migrate it explicitly")
        self._validate_manifest(disk)
        return disk

    def _validate_manifest(self, disk: Any) -> None:
        """Full structural validation of a parsed manifest (spec 12).
        Post-migration fields are validated when PRESENT; requiring their
        presence is the legacy gate's job."""
        def bad(reason: str) -> None:
            raise DemonstrationIntegrityError(
                f"manifest {self.manifest_path} failed validation: {reason}")

        if not isinstance(disk, dict):
            bad(f"top level must be an object, got {type(disk).__name__}")
        if disk.get("format_version") != self.FORMAT_VERSION:
            bad(f"unsupported format_version {disk.get('format_version')!r} "
                f"(supported: {self.FORMAT_VERSION})")
        # Once protocol_version is declared the store is v2: identity and
        # index fields are MANDATORY (legacy manifests: checked when present).
        has_v2 = "protocol_version" in disk
        if has_v2 and disk["protocol_version"] != self.PROTOCOL_VERSION:
            bad(f"unsupported protocol_version "
                f"{disk['protocol_version']!r} (supported: "
                f"{self.PROTOCOL_VERSION}); an offline migration may be "
                "required")
        if has_v2 or "store_id" in disk:
            sid = disk.get("store_id")
            if not isinstance(sid, str) or not sid:
                bad(f"store_id must be a non-empty string, got {sid!r}")
        if has_v2 or "generation" in disk:
            gen = disk.get("generation")
            if (not isinstance(gen, int) or isinstance(gen, bool)
                    or gen < 0):
                bad(f"generation must be a non-negative int, got {gen!r}")
        episodes = disk.get("episodes")
        if not isinstance(episodes, list):
            bad(f"episodes must be a list, got {type(episodes).__name__}")
        if has_v2 or "next_episode_index" in disk:
            idx = disk.get("next_episode_index")
            if (not isinstance(idx, int) or isinstance(idx, bool)
                    or idx != len(episodes) + 1):
                bad(f"next_episode_index {idx!r} != len(episodes)+1 = "
                    f"{len(episodes) + 1}")
        seen: set[str] = set()
        required = ("episode_id", "file", "num_steps", "obs_dim",
                    "action_dtype", "action_dim", "created_at")
        for i, e in enumerate(episodes):
            where = f"episodes[{i}]"
            if not isinstance(e, dict):
                bad(f"{where} must be an object")
            missing = [k for k in required if k not in e]
            if missing:
                bad(f"{where} is missing required field(s) "
                    f"{missing} (first: {missing[0]})")
            eid = e["episode_id"]
            if not isinstance(eid, str) or not eid:
                bad(f"{where}.episode_id must be a non-empty string")
            if eid in seen:
                bad(f"duplicate episode_id {eid!r}")
            seen.add(eid)
            f = e["file"]
            # A manifest entry must address exactly one file inside the
            # episodes directory - no absolute paths, no traversal.
            if (not isinstance(f, str) or not f.startswith("episodes/")
                    or "/" in f[len("episodes/"):]
                    or "\\" in f[len("episodes/"):]
                    or f[len("episodes/"):] in ("", ".", "..")):
                bad(f"{where}.file {f!r} must be a single component under "
                    "episodes/")
            if (not isinstance(e["num_steps"], int) or isinstance(e["num_steps"], bool) or e["num_steps"] <= 0):
                bad(f"{where}.num_steps must be a positive int, got "
                    f"{e['num_steps']!r}")
            for k in ("obs_dim", "action_dim"):
                v = e[k]
                if (not isinstance(v, (list, tuple)) or any(not isinstance(d, int) for d in v)):
                    bad(f"{where}.{k} must be a list of ints, got {v!r}")
            for k in ("action_dtype", "created_at"):
                if not isinstance(e[k], str):
                    bad(f"{where}.{k} must be a string, got {e[k]!r}")

    def _sync_manifest(self) -> dict:
        """Refresh the in-memory manifest under the lock, refusing a store
        replaced underneath this handle. A peer's ordinary append leaves
        store_id/generation untouched, so it only refreshes the view."""
        disk = self._read_manifest()
        if (disk.get("store_id") != self._store_id
                or disk.get("generation") != self._generation):
            raise StoreIdentityError(
                f"store {self.demo_root} was replaced while this handle was "
                f"open (handle store_id={self._store_id} "
                f"generation={self._generation}, disk store_id="
                f"{disk.get('store_id')} generation="
                f"{disk.get('generation')}); reopen it to continue")
        self.manifest = disk
        return disk

    @property
    def normalize(self) -> bool:
        """The store's declared normalization, read under the lock."""
        with self._lock:
            return bool(self._sync_manifest().get("normalize", False))

    @property
    def _tx_root(self) -> Path:
        """This store's transaction dir - only scanned by its own recovery
        (structural isolation, spec 4)."""
        return self._internal / "transactions" / self._key

    def _reject_unsafe_paths(self) -> None:
        """Refuse layouts where store files could alias another location
        (spec 4: unsafe symlinks)."""
        if self.demo_root.is_symlink():
            raise ValueError(
                f"store directory {self.demo_root} is a symlink; a store must "
                "be a real directory so two logical stores cannot overlap")
        for path in (self.manifest_path, self.episodes_dir):
            if path.is_symlink():
                raise DemonstrationIntegrityError(
                    f"{path} is a symlink; store files must live inside "
                    "the store directory")

    def _write_journal(self, tx: Path, journal: dict) -> None:
        """Persist a transaction phase durably BEFORE the next mutation, so
        recovery can always trust the last phase."""
        _atomic_write_text(tx / "transaction.json", _dump(journal))
        _fsync_dir(tx)

    def _read_journal(self, tx: Path) -> dict:
        """Parse and authenticate a journal; anything unreadable, incomplete
        or belonging to another store fails closed with artifacts preserved."""
        try:
            journal = json.loads((tx / "transaction.json").read_text())
        except (OSError, ValueError) as e:
            raise StoreRecoveryError(
                f"transaction journal in {tx} is unreadable ({e}); artifacts "
                "preserved - inspect and remove that directory manually "
                "before reopening") from e
        if not isinstance(journal, dict) or not _JOURNAL_FIELDS.issubset(
                journal):
            got = (sorted(journal) if isinstance(journal, dict)
                   else type(journal).__name__)
            raise StoreRecoveryError(
                f"transaction journal in {tx} is incomplete "
                f"(fields: {got}); artifacts preserved")
        if (journal["store_key"] != self._key
                or journal["store_name"] != self.demo_name):
            raise StoreRecoveryError(
                f"transaction {journal['transaction_id']} in {tx} belongs to "
                f"store {journal['store_name']!r} (key {journal['store_key']}), "
                f"not {self.demo_name!r} (key {self._key}); refusing to "
                "recover or delete it")
        if journal["phase"] not in _TX_PHASES:
            raise StoreRecoveryError(
                f"transaction {journal['transaction_id']} in {tx} has "
                f"unknown phase {journal['phase']!r}; artifacts preserved")
        return journal

    @staticmethod
    def _inspect_store(path: Path) -> tuple[str, dict | None]:
        """``("absent"|"invalid"|"ok", manifest)`` for a store directory.
        "ok" = readable manifest with an ``episodes`` list: the minimum to
        trust a directory as a store COPY during recovery; full structural
        validation happens when the store opens."""
        if not path.is_dir():
            return "absent", None
        try:
            manifest = json.loads((path / "manifest.json").read_text())
        except (OSError, ValueError):
            return "invalid", None
        if (not isinstance(manifest, dict)
                or not isinstance(manifest.get("episodes"), list)):
            return "invalid", None
        return "ok", manifest

    def _finish_tx(self, tx: Path) -> None:
        """Remove a RESOLVED transaction's artifacts. Never ignore_errors:
        a failure surfaces and the next open re-resolves it just as safely
        (resolution is idempotent)."""
        for name in ("backup", "staging"):
            part = tx / name
            if part.is_dir():
                shutil.rmtree(part)
            elif part.exists():
                part.unlink()
        shutil.rmtree(tx)

    def _resolve_transaction(self, tx: Path, journal: dict) -> None:
        """Decide one transaction's fate from the journal PLUS the live
        store's IDENTITY - never directory existence alone (spec §6):
        successor id -> finish cleanup;  old id -> old store stands (drop the
        pre-move duplicate backup);  absent -> restore the validated backup;
        anything else -> fail closed, preserving all artifacts."""
        old_id, new_id = journal["old_store_id"], journal["new_store_id"]
        state, live = self._inspect_store(self.demo_root)
        if state == "ok" and live is not None:
            sid = live.get("store_id")
            if sid in (old_id, new_id):
                self._finish_tx(tx)
                return
            raise StoreRecoveryError(
                f"live store {self.demo_root} has unexpected store_id="
                f"{sid!r} (transaction expects old={old_id!r} or new="
                f"{new_id!r}); refusing to overwrite or delete it - "
                f"artifacts preserved in {tx}")
        if state == "invalid":
            raise StoreRecoveryError(
                f"live store {self.demo_root} has an unreadable manifest; "
                "refusing to overwrite or delete it - artifacts preserved "
                f"in {tx}")
        # Live store absent: only a validated old backup may be restored.
        bstate, backup = self._inspect_store(tx / "backup")
        if (bstate == "ok" and backup is not None
                and backup.get("store_id") == old_id):
            os.replace(tx / "backup", self.demo_root)
            _fsync_dir(self.root)
            self._finish_tx(tx)
            return
        if bstate == "absent":
            raise StoreRecoveryError(
                f"store {self.demo_root} and its backup are both absent; "
                f"transaction {journal['transaction_id']} preserved in "
                f"{tx} - manual inspection required")
        raise StoreRecoveryError(
            f"backup in {tx} is unusable (state={bstate}, store_id="
            f"{backup.get('store_id') if backup else None!r}, expected "
            f"old={old_id!r}); artifacts preserved")

    def _recover_transactions(self) -> None:
        """Resolve every overwrite transaction of THIS store (lock held);
        each journal re-records the store identity, so other stores'
        transactions are never even scanned (spec 4)."""
        tx_root = self._tx_root
        if not tx_root.exists():
            return
        for tx in sorted(tx_root.iterdir()):
            if not tx.is_dir():
                raise StoreRecoveryError(
                    f"unexpected file {tx} in this store's transaction "
                    "namespace; preserved - inspect it manually")
            if not (tx / "transaction.json").exists():
                # Journal durable before any mutation: no journal -> nothing
                # changed -> discard the staging leftovers (spec 6).
                shutil.rmtree(tx)
                continue
            self._resolve_transaction(tx, self._read_journal(tx))

    @classmethod
    def migrate(cls, root: str | Path, state_spec: TensorSpec,
                action_spec: ActionSpec, demo_name: str,
                *, device=torch.device("cpu"),
                normalize: bool = False) -> None:
        """Explicit OFFLINE migration of a legacy store to protocol v2.

        Stop every legacy writer first (the old protocol cannot be fenced by
        the new lock), then call this once. Non-destructive by construction
        (spec 8): validate the manifest and EVERY referenced episode before
        writing anything, back up the original to ``manifest.json.v1-backup``,
        atomically publish v2 (identity fields only ADDED), then re-read and
        verify. Any refusal happens before the backup and leaves the store
        untouched.
        """
        store = cls.__new__(cls)
        store._setup(root, state_spec, action_spec, demo_name, device)

        with store._lock:
            store._reject_unsafe_paths()
            store._recover_transactions()
            if not store.manifest_path.exists():
                raise DemonstrationIntegrityError(f"no store at {store.demo_root} to migrate")
            try:
                manifest = json.loads(store.manifest_path.read_text())
            except ValueError as e:
                raise DemonstrationIntegrityError(
                    f"cannot migrate {store.demo_root}: manifest is not "
                    f"valid JSON ({e}); nothing was modified") from e
            if not isinstance(manifest, dict):
                raise DemonstrationIntegrityError(
                    f"cannot migrate {store.demo_root}: manifest is not an "
                    "object; nothing was modified")
            if "protocol_version" in manifest:
                return                      # already v2: idempotent no-op
            store._validate_manifest(manifest)
            # Validate every episode BEFORE touching anything - a store that
            # cannot be fully validated is refused, never partially migrated.
            store.manifest = manifest
            store._recover_files()
            # All episodes valid: back up the original, then publish v2.
            backup = store.demo_root / "manifest.json.v1-backup"
            if not backup.exists():
                backup.write_text(store.manifest_path.read_text())
                _fsync_dir(store.demo_root)
            migrated = dict(manifest)
            migrated.update(store_id=manifest.get("store_id")
                            or uuid.uuid4().hex,
                            generation=int(manifest.get("generation", 0)),
                            protocol_version=cls.PROTOCOL_VERSION,
                            next_episode_index=len(manifest["episodes"]) + 1,
                            normalize=bool(manifest.get("normalize",
                                                        normalize)))
            _atomic_write_text(store.manifest_path, _dump(migrated))
            _fsync_dir(store.demo_root)
            # Full re-validation is built into _read_manifest; confirm identity.
            if store._read_manifest().get("store_id") != migrated["store_id"]:
                raise DemonstrationIntegrityError(
                    f"post-migration verification of {store.demo_root} "
                    "failed; inspect manifest.json.v1-backup and retry")

    def _fresh_manifest(self, normalize: bool, generation: int = 0) -> dict:
        """Complete protocol-v2 manifest for a new store/overwrite successor
        (identity fields are only ever ADDED to existing manifests)."""
        return {"format_version": self.FORMAT_VERSION,
                "protocol_version": self.PROTOCOL_VERSION,
                "created_at": self._now(), "episodes": [],
                "normalize": bool(normalize), "store_id": uuid.uuid4().hex,
                "generation": generation, "next_episode_index": 1}

    def _replace_store(self, normalize: bool) -> None:
        """Deterministic overwrite as a journaled transaction (spec §6).
        Each boundary persists its phase to the journal BEFORE the next
        filesystem mutation, so start-up recovery decides - from journal plus
        live-store IDENTITY, never directory existence - to finish or roll
        back. On in-process failure the artifacts stay for that same recovery
        path (one testable decision procedure)."""
        previous = (json.loads(self.manifest_path.read_text())
                    if self.manifest_path.exists() else {})
        prev_gen = int(previous.get("generation", 0))
        fresh = self._fresh_manifest(normalize, prev_gen + 1)
        tx = self._tx_root / uuid.uuid4().hex
        staging = tx / "staging"
        journal = {"transaction_id": tx.name,
                   "store_key": self._key,
                   "store_name": self.demo_name,
                   "old_store_id": previous.get("store_id"),
                   "new_store_id": fresh["store_id"],
                   "old_generation": prev_gen,
                   "new_generation": fresh["generation"],
                   "phase": "prepared"}
        # Journal durable BEFORE the live store is touched: a transaction
        # found without a journal provably changed nothing -> discard it.
        (staging / "episodes").mkdir(parents=True)
        _fsync_dir(self._tx_root.parent)
        _atomic_write_text(staging / "manifest.json", _dump(fresh))
        self._write_journal(tx, journal)
        os.replace(self.demo_root, tx / "backup")
        journal["phase"] = "old_moved"
        self._write_journal(tx, journal)
        os.replace(staging, self.demo_root)
        _fsync_dir(self.root)
        journal["phase"] = "new_installed"
        self._write_journal(tx, journal)
        state, installed = self._inspect_store(self.demo_root)
        if (state != "ok" or installed is None
                or installed.get("store_id") != fresh["store_id"]):
            # Unreachable (one atomic rename); leave everything for recovery.
            raise StoreRecoveryError(
                f"overwrite of {self.demo_root} installed an unexpected "
                f"store (state={state}); transaction {tx} preserved")
        journal["phase"] = "committed"
        self._write_journal(tx, journal)
        # Swap committed: only now is the previous store disposable.
        shutil.rmtree(tx / "backup")
        shutil.rmtree(tx)
        self.manifest = fresh
        self._store_id = fresh["store_id"]
        self._generation = fresh["generation"]
        self._recover_files()

    def _open_or_create(self, normalize: bool) -> None:
        if self.manifest_path.exists():
            # gates legacy stores + fully validates v2 (no implicit adoption)
            manifest = self._read_manifest()
            # keep the RECORDED normalize, never the constructor's value
            manifest.setdefault("normalize", normalize)
        else:
            manifest = self._fresh_manifest(normalize)
            _atomic_write_text(self.manifest_path, _dump(manifest))
        self._store_id = manifest["store_id"]
        self._generation = manifest["generation"]
        self.manifest = manifest
        self._recover_files()

    def _recover_files(self) -> None:
        """Reconcile the episodes directory with the manifest (lock held):
        unreferenced files are interrupted-append leftovers and are deleted
        (never promoted); a missing referenced file is corruption and raises."""
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        referenced = {Path(e["file"]).name for e in self.manifest["episodes"]}
        missing = sorted(n for n in referenced
                         if not (self.episodes_dir / n).is_file())
        if missing:
            raise DemonstrationIntegrityError(
                f"manifest in {self.demo_root} references {len(missing)} "
                f"missing episode file(s) of {len(referenced)}; first: "
                f"{missing[0]!r}")
        for entry in sorted(self.episodes_dir.iterdir()):
            if entry.name in referenced:
                continue
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()                      # orphan or temp episode
        for entry in sorted(self.demo_root.iterdir()):
            if entry.is_file() and entry.name.endswith(_TMP_SUFFIX):
                entry.unlink()                      # half-written manifest

    def _save_episode(self, path: Path, blob: dict[str, Tensor]) -> None:
        _atomic_write(path, lambda fh: torch.save(blob, fh))

    def _default_done(self, t: int) -> Tensor:
        """Placeholder ending when the caller passes no ``done_type``: the
        final step is TERMINATED (1). A step-limit cut MUST pass TRUNCATED
        (2) explicitly - this default cannot tell the two apart."""
        dt = torch.full((t,), STEP, dtype=torch.uint8)
        dt[-1] = TERMINATED
        return dt

    def _validate_episode(self, observation: Tensor, actions: Tensor,
                          done_type: Tensor | None,
                          metadata: dict[str, Any] | None
                          ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        reserved = _INTERNAL_KEYS.intersection(metadata or {})
        obs = observation
        act = actions
        t = obs.shape[0]

        if reserved:
            raise ValueError(f"Metadata contains reserved keys: {sorted(reserved)}")
        if t <= 0:
            raise ValueError("An episode must contain at least one step")
        if obs.ndim < 2 or tuple(obs.shape[1:]) != self.state_spec.shape:
            raise ValueError(
                f"Expected observations with shape (T, {self.state_spec.shape}), "
                f"got {tuple(obs.shape)}")
        if act.shape[0] != t:
            raise ValueError(f"Observation/action length mismatch: {t} != {act.shape[0]}")
        if self.action_spec.kind == "discrete":
            if act.ndim != 1:
                raise TypeError(f"discrete: expected (T,), got {tuple(act.shape)}")
            if act.dtype.is_floating_point:
                raise TypeError(f"actions type is {act.dtype}")
            act = act.to(torch.int64).clone()
            if self.action_spec.n is not None and act.max().item() >= self.action_spec.n:
                raise ValueError(f"action >= n={self.action_spec.n}")
        else:
            if act.ndim != 2 or tuple(act.shape[1:]) != self.action_spec.shape:
                raise TypeError(f"continuous: expected (T, {self.action_spec.shape})")
            act = act.to(torch.float32).clone()

        dt = (torch.as_tensor(done_type, dtype=torch.uint8, device = self.device) if done_type is not None else self._default_done(t))
        if dt.shape != (t, ):
            raise ValueError(f"Expected done_type shape ({t},), got {tuple(dt.shape)}")
        return obs, act, dt, dict(metadata or {})

    def _resolve_append_commit(self, candidate: dict, entry: dict,
                               path: Path, exc: BaseException) -> None:
        """Resolve an exception from publishing the manifest (lock held):
        the atomic rename may already have COMMITTED (spec 5).
        committed+referenced+file present -> adopt disk state and succeed
        (only KeyboardInterrupt/SystemExit/GeneratorExit re-raised);
        definitely not referenced -> delete the episode file and re-raise;
        anything else -> CommitOutcomeUnknownError, preserving everything."""
        try:
            disk = json.loads(self.manifest_path.read_text())
        except (OSError, ValueError) as e:
            raise CommitOutcomeUnknownError(
                f"cannot determine whether append of "
                f"{entry['episode_id']} committed: manifest "
                f"{self.manifest_path} is unreadable ({e}); episode file "
                f"{path} preserved - reconcile by reopening the store, then "
                "retry with the same idempotency_key if needed") from exc
        episodes = disk.get("episodes") if isinstance(disk, dict) else None
        if (not isinstance(disk, dict) or not isinstance(episodes, list)
                or disk.get("store_id") != self._store_id
                or disk.get("generation") != self._generation):
            raise CommitOutcomeUnknownError(
                f"cannot determine whether append of "
                f"{entry['episode_id']} committed: manifest identity is "
                f"missing or changed (expected store_id={self._store_id} "
                f"generation={self._generation}); episode file {path} "
                "preserved - reopen the store to reconcile") from exc
        if any(e.get("episode_id") == entry["episode_id"] for e in episodes):
            if not path.is_file():
                raise CommitOutcomeUnknownError(
                    f"manifest references {entry['episode_id']} but {path} "
                    "is missing; artifacts preserved - manual inspection "
                    "required") from exc
            # COMMITTED: durable + referenced - never delete; only a process
            # interrupt (KI/SystemExit/GeneratorExit) is re-raised.
            self.manifest = disk
            if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                raise
            return
        # Valid manifest that definitely does not reference it: the publish
        # did not happen - clean up the unpublished file.
        path.unlink(missing_ok=True)
        raise exc

    def add_episode(self, observation: Tensor,
                    actions: Tensor, done_type: Tensor|None = None,
                    metadata: dict[str, Any]|None = None,
                    *,
                    idempotency_key: str | None = None) -> str:
        """Append one episode; returns its id.

        ``idempotency_key`` makes retries safe after an uncertain outcome:
        re-submitting the same key returns the already-committed id instead
        of writing a duplicate episode.
        """
        with self._lock:
            # 1-3: locked; latest manifest from disk, identity-validated.
            disk = self._sync_manifest()
            # Idempotent retry after CommitOutcomeUnknownError.
            if idempotency_key is not None:
                for e in disk["episodes"]:
                    if e.get("idempotency_key") == idempotency_key:
                        return e["episode_id"]
            self._recover_files()             # 4: drop interrupted leftovers
            # 5: validate tensors/metadata before any shared state is touched.
            obs, act, dt, meta = self._validate_episode(observation, actions,
                                                        done_type, metadata)
            # 6: allocate the monotonic index from the manifest (never an
            # unlocked len() guess); build the candidate without mutating memory.
            idx = int(disk.get("next_episode_index",
                               len(disk["episodes"]) + 1))
            entry = {"episode_id": f"episode_{idx:06d}",
                    "file": f"episodes/episode_{idx:06d}.pt",
                    "num_steps": obs.shape[0],
                    "obs_dim": tuple(obs.shape[1:]),
                    "action_dtype": str(act.dtype).removeprefix("torch."),
                     "action_dim": tuple(act.shape[1:]),
                     **meta,
                     "created_at": self._now()}
            if idempotency_key is not None:
                entry["idempotency_key"] = idempotency_key
            candidate = dict(disk)
            candidate["episodes"] = [*disk["episodes"], entry]
            candidate["next_episode_index"] = idx + 1
            payload = _dump(candidate)        # 7: prove it serialises first
            # 8-12: publish the episode atomically, then make it durable.
            path = self.episodes_dir / Path(entry["file"]).name
            self._save_episode(path, {"observations": obs, "actions": act,
                                      "done_type": dt})
            _fsync_dir(self.episodes_dir)
            # 13-16: publish the manifest + sync its directory. A failure is
            # AMBIGUOUS (the rename may have completed), so it is resolved
            # explicitly - never a blind rollback (spec §5).
            try:
                _atomic_write_text(self.manifest_path, payload)
                _fsync_dir(self.demo_root)
            except BaseException as exc:
                self._resolve_append_commit(candidate, entry, path, exc)
                return entry["episode_id"]   # committed: the append succeeded
            self.manifest = candidate         # 17: memory sees it only now
            return entry["episode_id"]        # 18: lock released by with-block

    def list_episodes(self, source: str | None = None,
                      dagger_round: int | None = None) -> list[str]:
        with self._lock:
            disk = self._sync_manifest()
        out = []
        for e in disk["episodes"]:
            if source is not None and e.get("source") != source: continue
            if dagger_round is not None and e.get("dagger_round") != dagger_round: continue
            out.append(e["episode_id"])
        return out

    def get_episode(self, episode_id: str) -> Episode:
        with self._lock:
            disk = self._sync_manifest()
            for e in disk["episodes"]:
                if e["episode_id"] == episode_id:
                    path = self.episodes_dir / Path(e["file"]).name
                    if not path.is_file():
                        raise DemonstrationIntegrityError(
                            f"manifest references {e['episode_id']} at "
                            f"{path} but the file is missing")
                    # the lock is held until the tensors are fully loaded, so a
                    # concurrent overwrite cannot swap them out mid-read.
                    blob = torch.load(path, map_location="cpu", weights_only=True)
                    self._check_blob_matches_entry(blob, e, path)
                    return Episode(
                            episode_id = episode_id,
                            observations = blob["observations"],
                            actions = blob["actions"],
                            done_type = blob["done_type"],
                            metadata = {k: v for k, v in e.items()
                                        if k not in _INTERNAL_KEYS})
        raise KeyError(f"{episode_id} not in {self.root} "
                       f"({len(disk['episodes'])} episodes)")

    @staticmethod
    def _check_blob_matches_entry(blob: Any, e: dict, path: Path) -> None:
        """Loaded tensors must agree with their manifest record (spec §12)."""
        def bad(reason: str) -> None:
            raise DemonstrationIntegrityError(
                f"episode file {path} disagrees with its manifest entry "
                f"{e['episode_id']!r}: {reason}")

        if not isinstance(blob, dict):
            bad(f"expected a dict of tensors, got {type(blob).__name__}")
        for k in ("observations", "actions", "done_type"):
            if k not in blob:
                bad(f"missing tensor {k!r}")
        t = e["num_steps"]
        if tuple(blob["observations"].shape) != (t, *e["obs_dim"]):
            bad(f"observations shape {tuple(blob['observations'].shape)} != "
                f"({t}, {tuple(e['obs_dim'])})")
        if (tuple(blob["actions"].shape[:1]) != (t,)
                or tuple(blob["actions"].shape[1:]) != tuple(e["action_dim"])):
            bad(f"actions shape {tuple(blob['actions'].shape)} does not "
                f"match num_steps={t}, action_dim="
                f"{tuple(e['action_dim'])}")
        if (str(blob["actions"].dtype).removeprefix("torch.")
                != e["action_dtype"]):
            bad(f"actions dtype {blob['actions'].dtype} != recorded "
                f"{e['action_dtype']}")
        if tuple(blob["done_type"].shape) != (t,):
            bad(f"done_type shape {tuple(blob['done_type'].shape)} != ({t},)")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            disk = self._sync_manifest()
        eps = disk["episodes"]
        return {"episodes": len(eps),
                "steps": sum(e["num_steps"] for e in eps),
                "sources": sorted({e.get("source", "?") for e in eps})}

    def split_episode_ids(self, val_frac: float = 0.1, seed: int = 0) -> tuple[list[str], list[str]]:
        ids = sorted(self.list_episodes())
        if len(ids) < 2: return ids, []
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(ids), generator=g).tolist()
        n_val = max(1, int(round(val_frac * len(ids))))
        val = sorted(ids[i] for i in perm[:n_val])
        train = sorted(ids[i] for i in perm[n_val:])
        return train, val

    def compute_obs_stats(self, episode_ids: list[str]) -> dict[str, Tensor]:
        obs = torch.cat([self.get_episode(e).observations for e in  episode_ids])
        return {"obs_mean": obs.mean(dim=0),
                "obs_std": obs.std(dim=0, correction=0)}


class DemonstrationDataset(Dataset):
    def __init__(self, store: DemonstrationStore, episode_ids: list[str],
                 *, normalize: bool = False):
        """``normalize`` must describe how the AGENT will consume these states.
        A mismatch is a silent-wrong-answer bug: BC would fit to a different
        input scale than the one the expert acted on and still report a
        plausible loss, so we fail loudly instead
        """
        if not episode_ids: raise ValueError("DemonstrationDataset: no episodes selected")
        stored = store.normalize
        if stored != normalize:
            raise ValueError(
                f"normalization mismatch: demonstrations in {store.root} were "
                f"collected with normalize={stored}, but this dataset is being "
                f"built with normalize={normalize}. BC must train on exactly "
                "the inputs the agent sees at rollout time.")
        obs, act = [], []
        for eid in episode_ids:
            ep = store.get_episode(eid)
            obs.append(ep.observations)
            act.append(ep.actions)
        self.obs = torch.cat(obs, dim = 0)
        self.act = torch.cat(act, dim = 0)

    def __len__(self): return len(self.obs)

    def __getitem__(self, index: int) -> dict:
        # Keys are bc_loss()'s contract: data["states"], data["actions"].
        return {"states": self.obs[index], "actions": self.act[index]}
