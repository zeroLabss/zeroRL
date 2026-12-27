"""Custom exceptions for the zerorl project."""

from zerorl.helpers.agent import BaseAgent
from zerorl.demonstration import DemonstrationStore
from zerorl.processing import NormMeanStd


def assert_agent_contract(agent: BaseAgent, attr_search: dict[str, str]):
    """Verify agent has required attributes. Raises NotImplementedError if missing.

    Args:
        agent: Agent to check.
        attr_search: Mapping of {attribute_name: error_message}.
    """
    for attr, message in attr_search.items():
        if not hasattr(agent, attr):
            raise NotImplementedError(message)


def _check_store_scale(store: DemonstrationStore, normalizer: NormMeanStd | None) -> None:
    """Refuse to mix normalized and raw observations in one store.

    A mismatch is a silent-wrong-answer bug: BC would fit to a different input
    scale than the one the demonstrator acted on and still report a plausible
    loss, so fail loudly instead.
    """
    uses_norm = normalizer is not None
    stored = store.normalize          # locked manifest read
    if bool(stored) != uses_norm:
        raise ValueError(
            f"store {store.root} declares normalize="
            f"{stored} but this call passed "
            f"normalizer={'set' if uses_norm else 'None'}; mixing scales in "
            "one store would make BC train on inputs the expert never saw.")


class EmptyBufferError(Exception):
    """Raised when an update is attempted on an insufficiently filled buffer.

    Attributes:
        current_size: Number of entries currently in the buffer.
        require_buffer_size: Minimum entries required for an update.
    """

    def __init__(self, current_size: int, require_buffer_size: int):
        self.current_size = current_size
        self.require_buffer_size = require_buffer_size

        self.message = "Training agent flow is incorrect: the buffer is empty"
        super().__init__(self.message)

    def __str__(self) -> str:
        """Return a detailed error message with context and suggestion."""
        suggestion = "Call rollout_phase() before update_weights()"
        details = f"[Crash Workflow] {self.message}\n"
        details += f"the current buffer size: {self.current_size}\n"
        details += f" the minimum size required is: {self.require_buffer_size}\n"
        details += f"{suggestion}"
        return details


class KeyBufferError(Exception):
    """Raised when the argument name does not exist in the data buffer.

    Attributes:
        arg_name: the argument name.
        data_buffer: the data buffer
    """

    def __init__(self, arg_name: str, data_buffer: dict[str, object]):
        self.arg_name = arg_name
        self.data_buffer = data_buffer

    def __str__(self) -> str:
        details = f"Key '{self.arg_name}' (returned by agent.get_action) does not exist in the Buffer.\n"
        details += f"Please ensure your Buffer is initialized with the key '{self.arg_name}'\n"
        details += f"Current valid keys are: {list(self.data_buffer.keys())}"
        return details

class CheckpointError(Exception):
    """Raised when the model type is not same."""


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
