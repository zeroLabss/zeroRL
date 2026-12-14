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


# done_type encoding, shared with both collectors in zerorl.functions.
STEP, TERMINATED, TRUNCATED = 0, 1, 2

_INTERNAL_KEYS = {"episode_id", "file", "num_steps", "obs_dim",
                  "action_dtype", "action_dim", "created_at",
                  "idempotency_key"}

# Every file this module writes appears under a unique name ending in _TMP_SUFFIX
# and is renamed into place only once it is complete and fsynced. Anything still
# carrying the suffix at start-up is by definition incomplete.
_TMP_SUFFIX = ".tmp"

# Reserved namespace (spec section 4): every lock, journal, staging and
# backup directory this module creates lives HERE, keyed by store identity -
# never as prefix-named siblings among user-visible store directories, so no
# store can scan, adopt or delete another store's files by name.
_INTERNAL_DIR = ".zerorl-internal"

# A transaction journal must carry every field below and a known phase;
# anything incomplete, unreadable or foreign fails closed with all artifacts
# preserved (spec sections 4, 6 and 12).
_JOURNAL_FIELDS = frozenset({
    "transaction_id", "store_key", "store_name", "old_store_id",
    "new_store_id", "old_generation", "new_generation", "phase"})
_TX_PHASES = frozenset({
    "prepared", "old_moved", "new_installed", "committed", "cleaned"})


class DemonstrationIntegrityError(RuntimeError):
    """The manifest and the files on disk disagree.

    The manifest is authoritative: an episode it references must exist on disk,
    and a file it does not reference is never promoted into an episode.
    """


class StoreRecoveryError(DemonstrationIntegrityError):
    """An overwrite transaction could not be resolved safely.

    Every artifact is preserved exactly as found: recovery never guesses,
    never overwrites an unexpected live store and never deletes the last
    known valid copy (spec section 6).
    """


class LegacyMigrationRequiredError(DemonstrationIntegrityError):
    """The store's manifest carries no ``protocol_version``: it was written
    by the legacy writer protocol, which the new interprocess lock CANNOT
    fence (an old writer would keep publishing without taking it).

    Stop every legacy writer against this store, then run the explicit
    ``DemonstrationStore.migrate(...)`` procedure. Nothing is changed until
    that succeeds.
    """


class CommitOutcomeUnknownError(RuntimeError):
    """The manifest publish raised and it cannot be determined whether the
    episode was committed (spec section 5).

    Nothing was deleted: the episode file and all transaction artifacts are
    preserved. Reopen the store to reconcile, or retry the append with the
    same ``idempotency_key`` once the manifest is readable again.
    """


class StoreIdentityError(RuntimeError):
    """This handle was opened on a store that has since been replaced."""


def _dump(obj: Any) -> str:
    """Serialise to JSON, preserving the historical error wording."""
    try:
        return json.dumps(obj)
    except TypeError as e:
        raise TypeError(f"Metadata can't serialized {e}") from e


def _atomic_write_text(path: Path, text: str) -> None:
    """Publish ``text`` at ``path`` via a unique temp file, fsync, rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.",
                               suffix=_TMP_SUFFIX)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _fsync_dir(path: Path) -> None:
    """Best-effort directory fsync: make a completed rename durable in the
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

    @staticmethod
    def _store_key(demo_root: Path) -> str:
        """Stable key for a store's canonical location (spec section 4).

        Derived from the RESOLVED path, so two handles that reach the same
        real directory - even through different symlinks - share one lock and
        one transaction namespace, and two distinct stores can never collide.
        """
        return hashlib.sha256(
            os.path.realpath(str(demo_root)).encode("utf-8")
        ).hexdigest()[:16]

    @staticmethod
    def _validate_demo_name(demo_name: str) -> None:
        """``demo_name`` must be ONE path component under ``root`` (spec section 5).

        Recovery, locks and transactions address a store by its canonical
        single-component location, so a nested or absolute name would be
        silently unrecoverable. Express nesting through ``root`` instead:
        DemonstrationStore(root="demonstrations/robot", demo_name="pusher").
        ".zerorl-internal" is reserved for this module's locks/transactions.
        """
        if not isinstance(demo_name, str) or not demo_name.strip():
            raise ValueError(
                "demo_name must be a non-empty single path component, "
                f"got {demo_name!r}; express nesting through root=")
        if demo_name in (".", ".."):
            raise ValueError(
                f"demo_name {demo_name!r} is not a valid store name")
        if "/" in demo_name or "\\" in demo_name or os.sep in demo_name:
            raise ValueError(
                f"demo_name {demo_name!r} must be a single path component "
                "without separators; express nesting through root= "
                "(e.g. root='demonstrations/robot', demo_name='pusher')")
        if Path(demo_name).is_absolute() or os.path.isabs(demo_name):
            raise ValueError(
                f"demo_name {demo_name!r} must be relative, not absolute; "
                "express nesting through root=")
        if demo_name == ".zerorl-internal":
            raise ValueError(
                "demo_name '.zerorl-internal' is reserved for zeroRL's "
                "internal locks and transactions")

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

        ``overwrite=True`` replaces any existing store with a fresh one using a
        two-phase swap; the previous store stays recoverable until the swap has
        fully succeeded.
        """
        # Validate BEFORE any mkdir: an invalid name must leave no partial
        # directory creation behind (spec section 9H).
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

        # All zeroRL-owned artifacts live in the reserved namespace, keyed by
        # the canonical store location (spec section 4). The lock sits OUTSIDE
        # the directory an overwrite swaps out, so it survives the replacement
        # and excludes other processes from both halves of the swap.
        self.root.mkdir(parents=True, exist_ok=True)
        self._internal = self.root / _INTERNAL_DIR
        (self._internal / "locks").mkdir(parents=True, exist_ok=True)
        (self._internal / "transactions").mkdir(parents=True, exist_ok=True)
        self._lock = FileLock(
            str(self._internal / "locks" / f"{self._key}.lock"))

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
            # Never reconstruct a corrupted manifest by guessing which files
            # were meant to be committed (spec section 12).
            raise DemonstrationIntegrityError(
                f"manifest {self.manifest_path} is not valid JSON ({e}); "
                "refusing to guess the committed episodes") from e
        if isinstance(disk, dict) and "protocol_version" not in disk:
            # Do not silently adopt a legacy store while an older writer may
            # still be active (spec section 8): adoption is explicit.
            raise LegacyMigrationRequiredError(
                f"store {self.demo_root} uses the legacy storage protocol "
                "(manifest has no protocol_version); legacy writers cannot "
                "be fenced by the new lock - STOP all legacy writers, then "
                "run DemonstrationStore.migrate(root, state_spec, "
                "action_spec, demo_name=...) to migrate it explicitly")
        self._validate_manifest(disk)
        return disk

    def _validate_manifest(self, disk: Any) -> None:
        """Full structural validation of a parsed manifest (spec section 12).

        Fields that only exist after the legacy migration (store_id,
        generation, protocol_version, next_episode_index) are validated when
        PRESENT; requiring their presence is the legacy gate's job.
        """
        def bad(reason: str) -> None:
            raise DemonstrationIntegrityError(
                f"manifest {self.manifest_path} failed validation: {reason}")

        if not isinstance(disk, dict):
            bad(f"top level must be an object, got {type(disk).__name__}")
        if disk.get("format_version") != self.FORMAT_VERSION:
            bad(f"unsupported format_version {disk.get('format_version')!r} "
                f"(supported: {self.FORMAT_VERSION})")
        # Once protocol_version is declared the store is v2: identity and
        # index fields are MANDATORY (legacy manifests are checked only when
        # present - requiring them is the legacy gate's job).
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
            if (not isinstance(e["num_steps"], int)
                    or isinstance(e["num_steps"], bool)
                    or e["num_steps"] <= 0):
                bad(f"{where}.num_steps must be a positive int, got "
                    f"{e['num_steps']!r}")
            for k in ("obs_dim", "action_dim"):
                v = e[k]
                if (not isinstance(v, (list, tuple))
                        or any(not isinstance(d, int) for d in v)):
                    bad(f"{where}.{k} must be a list of ints, got {v!r}")
            if not isinstance(e["action_dtype"], str):
                bad(f"{where}.action_dtype must be a string, got "
                    f"{e['action_dtype']!r}")
            if not isinstance(e["created_at"], str):
                bad(f"{where}.created_at must be a string, got "
                    f"{e['created_at']!r}")

    def _validate_identity(self, disk: dict) -> None:
        sid, gen = disk.get("store_id"), disk.get("generation")
        if sid != self._store_id or gen != self._generation:
            raise StoreIdentityError(
                f"store {self.demo_root} was replaced while this handle was "
                f"open (handle store_id={self._store_id} "
                f"generation={self._generation}, disk store_id={sid} "
                f"generation={gen}); reopen it to continue")

    def _sync_manifest(self) -> dict:
        """Refresh the in-memory manifest under the lock, refusing a store that
        has been replaced underneath this handle.

        A peer's ordinary append leaves store_id/generation untouched, so it
        only refreshes the view here; it never invalidates this handle.
        """
        disk = self._read_manifest()
        self._validate_identity(disk)
        self.manifest = disk
        return disk

    @property
    def normalize(self) -> bool:
        """The store's declared normalization, read under the lock."""
        with self._lock:
            return bool(self._sync_manifest().get("normalize", False))

    @property
    def _tx_root(self) -> Path:
        """This store's transaction directory (only ever scanned by this
        store's own recovery - ownership is structural, spec section 4)."""
        return self._internal / "transactions" / self._key

    def _reject_unsafe_paths(self) -> None:
        """Refuse layouts where store files could alias another location
        (spec section 4: reject unsafe symlink configurations)."""
        if self.demo_root.is_symlink():
            raise ValueError(
                f"store directory {self.demo_root} is a symlink; a store must "
                "be a real directory so two logical stores cannot overlap")
        if self.manifest_path.is_symlink():
            raise DemonstrationIntegrityError(
                f"manifest {self.manifest_path} is a symlink; store files "
                "must live inside the store directory")
        if self.episodes_dir.is_symlink():
            raise DemonstrationIntegrityError(
                f"episodes directory {self.episodes_dir} is a symlink; store "
                "files must live inside the store directory")

    def _write_journal(self, tx: Path, journal: dict) -> None:
        """Persist a transaction phase atomically and durably BEFORE the next
        filesystem mutation, so recovery can always trust the last phase."""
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

        "ok" means a readable manifest whose ``episodes`` field is a list -
        the minimum needed to trust a directory as a store COPY during
        recovery. Full structural validation happens when the store opens.
        """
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
        """Remove a RESOLVED transaction's artifacts. Never uses
        ignore_errors: a failure surfaces, and the next open re-resolves the
        same state just as safely (the resolution is idempotent)."""
        for name in ("backup", "staging"):
            part = tx / name
            if part.is_dir():
                shutil.rmtree(part)
            elif part.exists():
                part.unlink()
        shutil.rmtree(tx)

    def _resolve_transaction(self, tx: Path, journal: dict) -> None:
        """Decide the fate of one transaction from the journal PLUS the live
        store's IDENTITY - never from directory existence alone (spec §6).

        - live store carries the successor id  -> finish cleanup
        - live store carries the old id        -> old store stands; the backup
          is a pre-move duplicate, drop it with the transaction
        - live store absent                    -> restore the validated old
          backup (the last valid copy), discard the uninstalled successor
        - anything else                        -> fail closed, preserve all
        """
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
        """Resolve every overwrite transaction belonging to THIS store
        (lock held). Transactions live under this store's own ``store_key``
        directory and each journal re-records that identity, so another
        store's transactions are never even scanned (spec section 4)."""
        tx_root = self._tx_root
        if not tx_root.exists():
            return
        for tx in sorted(tx_root.iterdir()):
            if not tx.is_dir():
                raise StoreRecoveryError(
                    f"unexpected file {tx} in this store's transaction "
                    "namespace; preserved - inspect it manually")
            if not (tx / "transaction.json").exists():
                # The journal is persisted BEFORE the live store is touched,
                # so a transaction without one provably changed nothing:
                # discard its staging leftovers (spec section 6).
                shutil.rmtree(tx)
                continue
            self._resolve_transaction(tx, self._read_journal(tx))

    @classmethod
    def migrate(cls, root: str | Path, state_spec: TensorSpec,
                action_spec: ActionSpec, demo_name: str,
                *, device=torch.device("cpu"),
                normalize: bool = False) -> None:
        """Explicit OFFLINE migration of a legacy store to protocol v2.

        The legacy writer protocol cannot be fenced by the new lock, so this
        is deliberately NOT part of opening a store: stop every legacy writer
        against this store first, then call this once.

        Non-destructive by construction (spec section 8):
        1. validate the legacy manifest structurally;
        2. validate EVERY referenced episode (present, loadable, shapes
           match their metadata) BEFORE writing anything;
        3. back up the original manifest to ``manifest.json.v1-backup``;
        4. atomically publish the v2 manifest (identity fields are only ever
           ADDED, never removed);
        5. re-read and validate the migrated store before returning.

        Any refusal happens before step 3 and leaves the store untouched.
        """
        store = cls.__new__(cls)
        store._validate_demo_name(demo_name)
        store.root = Path(root)
        store.demo_name = demo_name
        store.demo_root = store.root / demo_name
        store.state_spec = state_spec
        store.action_spec = action_spec
        store.episodes_dir = store.demo_root / "episodes"
        store.manifest_path = store.demo_root / "manifest.json"
        store.device = device
        store._key = store._store_key(store.demo_root)
        store.root.mkdir(parents=True, exist_ok=True)
        store._internal = store.root / _INTERNAL_DIR
        (store._internal / "locks").mkdir(parents=True, exist_ok=True)
        (store._internal / "transactions").mkdir(parents=True, exist_ok=True)
        store._lock = FileLock(
            str(store._internal / "locks" / f"{store._key}.lock"))

        with store._lock:
            store._reject_unsafe_paths()
            store._recover_transactions()
            if not store.manifest_path.exists():
                raise DemonstrationIntegrityError(
                    f"no store at {store.demo_root} to migrate")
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
            # Validate every episode BEFORE touching anything: a store that
            # cannot be fully validated is refused, never partially migrated.
            entries = {Path(e["file"]).name: e for e in manifest["episodes"]}
            for name, entry in entries.items():
                path = store.episodes_dir / name
                if not path.is_file():
                    raise DemonstrationIntegrityError(
                        f"cannot migrate {store.demo_root}: referenced "
                        f"episode file {name!r} is missing; nothing was "
                        "modified - repair the store (with legacy writers "
                        "stopped) before migrating")
                try:
                    blob = torch.load(path, map_location="cpu",
                                      weights_only=True)
                except Exception as e:
                    raise DemonstrationIntegrityError(
                        f"cannot migrate {store.demo_root}: {name!r} is "
                        f"unreadable ({e}); nothing was modified") from e
                store._check_blob_matches_entry(blob, entry, path)
            # All episodes valid: back up the original, then publish v2.
            backup = store.demo_root / "manifest.json.v1-backup"
            if not backup.exists():
                backup.write_text(store.manifest_path.read_text())
                _fsync_dir(store.demo_root)
            migrated = dict(manifest)
            migrated.setdefault("store_id", uuid.uuid4().hex)
            migrated.setdefault("generation", 0)
            migrated["protocol_version"] = cls.PROTOCOL_VERSION
            migrated["next_episode_index"] = len(manifest["episodes"]) + 1
            migrated.setdefault("normalize", bool(normalize))
            payload = _dump(migrated)        # prove it serialises first
            _atomic_write_text(store.manifest_path, payload)
            _fsync_dir(store.demo_root)
            # Verify the complete migrated store before it becomes active.
            verify = store._read_manifest()
            if (verify.get("protocol_version") != cls.PROTOCOL_VERSION
                    or verify.get("store_id") != migrated["store_id"]
                    or verify.get("next_episode_index")
                    != len(manifest["episodes"]) + 1):
                raise DemonstrationIntegrityError(
                    f"post-migration verification of {store.demo_root} "
                    "failed; inspect manifest.json.v1-backup and retry")

    def _replace_store(self, normalize: bool) -> None:
        """Deterministic overwrite as a journaled transaction (spec §6).

        Each boundary persists an explicit phase to the journal BEFORE the
        next filesystem mutation, so start-up recovery can always decide -
        from the journal plus the live store's IDENTITY, never from
        directory existence alone - whether to finish the swap or roll back.
        On any in-process failure the artifacts are left for that same
        recovery path (a single, testable decision procedure).
        """
        previous = (json.loads(self.manifest_path.read_text())
                    if self.manifest_path.exists() else {})
        fresh = {"format_version": self.FORMAT_VERSION,
                 "protocol_version": self.PROTOCOL_VERSION,
                 "created_at": self._now(), "episodes": [],
                 "normalize": bool(normalize),
                 "store_id": uuid.uuid4().hex,
                 "generation": int(previous.get("generation", 0)) + 1,
                 "next_episode_index": 1}
        tx = self._tx_root / uuid.uuid4().hex
        staging = tx / "staging"
        journal = {"transaction_id": tx.name,
                   "store_key": self._key,
                   "store_name": self.demo_name,
                   "old_store_id": previous.get("store_id"),
                   "new_store_id": fresh["store_id"],
                   "old_generation": int(previous.get("generation", 0)),
                   "new_generation": fresh["generation"],
                   "phase": "prepared"}
        # Staging first, then the journal: phase=prepared is durable BEFORE
        # the live store is touched, so any transaction found without a
        # journal provably changed nothing and can be discarded.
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
            # Unreachable through this protocol (the install is one atomic
            # rename); leave everything for recovery to decide.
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
            # _read_manifest gates legacy stores (LegacyMigrationRequiredError)
            # and fully validates v2 manifests - no implicit adoption.
            manifest = self._read_manifest()
            # legacy manifests (pre-normalize) carry no key; keep the recorded
            # value rather than the argument so re-opening never rewrites it.
            manifest.setdefault("normalize", normalize)
            self._store_id = manifest["store_id"]
            self._generation = manifest["generation"]
        else:
            manifest = {"format_version": self.FORMAT_VERSION,
                        "protocol_version": self.PROTOCOL_VERSION,
                        "created_at": self._now(), "episodes": [],
                        "normalize": bool(normalize),
                        "store_id": uuid.uuid4().hex, "generation": 0,
                        "next_episode_index": 1}
            _atomic_write_text(self.manifest_path, _dump(manifest))
            self._store_id = manifest["store_id"]
            self._generation = manifest["generation"]
        self.manifest = manifest
        self._recover_files()

    def _recover_files(self) -> None:
        """Reconcile the episodes directory with the manifest (lock held).

        The manifest is authoritative: files it does not reference are leftovers
        from an interrupted append and are deleted (never promoted), while a
        file it does reference but that is absent is corruption and raises.
        """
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
        fd, tmp = tempfile.mkstemp(dir=self.episodes_dir,
                                   prefix=f".{path.name}.",
                                   suffix=_TMP_SUFFIX)
        os.close(fd)
        tmp_path = Path(tmp)
        try:
            with open(tmp_path, "wb") as fh:
                torch.save(blob, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    # -- public API ---------------------------------------------------------

    def _default_done(self, t: int) -> Tensor:
        """Placeholder ending for an episode with no caller-supplied ``done_type``.

        The final step is marked TERMINATED (1). A caller that knows the
        episode was cut by a step limit MUST pass ``done_type`` explicitly
        with TRUNCATED (2) — this default cannot tell the two apart.
        """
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
            raise ValueError(f"Expected observations with shape (T, self.state_spec.shape), "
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
        """Resolve an exception raised while publishing the manifest (lock
        held). An exception does NOT mean the publish failed: the atomic
        rename may already have committed (spec section 5).

        - manifest valid, references this episode, file present -> COMMITTED:
          adopt the disk state in memory and let the append succeed (a
          process-level interrupt is still re-raised, after the sync).
        - manifest valid and definitely does NOT reference it -> the episode
          was never published: delete it and re-raise the original error.
        - anything else -> CommitOutcomeUnknownError, preserving everything.
        """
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
            # COMMITTED: the episode is durable and referenced - never delete
            # it; only a process-level interrupt is re-raised.
            self.manifest = disk
            if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                raise
            return
        # Valid manifest that definitely does not reference the episode:
        # the publish did not happen - clean up the unpublished file.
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
            # 1-3. exclusive lock; latest manifest from disk, validated
            # against this handle's identity.
            disk = self._sync_manifest()
            # Idempotent retry: a caller that survived
            # CommitOutcomeUnknownError can re-submit with the same key.
            if idempotency_key is not None:
                for e in disk["episodes"]:
                    if e.get("idempotency_key") == idempotency_key:
                        return e["episode_id"]
            # 4. drop anything an interrupted earlier append left behind.
            self._recover_files()
            # 5. validate tensors and metadata (no shared state touched yet).
            obs, act, dt, meta = self._validate_episode(observation, actions,
                                                        done_type, metadata)
            # 6. allocate from the monotonic index stored in the manifest
            # (never an unlocked len() guess) and build a candidate manifest
            # without mutating live memory.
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
            # 7. prove it serialises before a single episode byte hits disk.
            payload = _dump(candidate)
            # 8-11. publish the episode atomically.
            path = self.episodes_dir / Path(entry["file"]).name
            self._save_episode(path, {"observations": obs, "actions": act,
                                      "done_type": dt})
            # 12. make the published file durable in its directory.
            _fsync_dir(self.episodes_dir)
            # 13-16. publish the manifest atomically + sync its directory.
            # A failure here is AMBIGUOUS (the rename may have completed), so
            # it is resolved explicitly - never a blind rollback (spec §5).
            try:
                _atomic_write_text(self.manifest_path, payload)
                _fsync_dir(self.demo_root)
            except BaseException as exc:
                self._resolve_append_commit(candidate, entry, path, exc)
                return entry["episode_id"]   # committed: the append succeeded
            # 17. only now does live memory see the new episode.
            self.manifest = candidate
            # 18. lock released by the with-block.
            return entry["episode_id"]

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
        raise KeyError(f"{episode_id} not in {self.root}"
                       f"{len(disk['episodes'])} episodes")

    @staticmethod
    def _check_blob_matches_entry(blob: Any, e: dict, path: Path) -> None:
        """Loaded tensors must agree with the manifest record (spec §12:
        consistency between metadata and loaded tensor shapes)."""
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
