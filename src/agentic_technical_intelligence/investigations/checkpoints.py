"""LangGraph workflow checkpoints in PostgreSQL, fenced by job leases.

Checkpoints are stored by LangGraph's official ``PostgresSaver`` in the
``investigations`` schema. Each investigation's workflow is one checkpoint
thread, identified by the investigation's ID. Checkpoints record workflow
progress so an interrupted investigation can resume; they never decide job
ownership: the job's lease does.

``LeaseFencedCheckpointSaver`` adds one rule to the official saver: every
checkpoint write runs in one transaction, on the saver's own connection, that
first share-locks the job row and checks that the writer still holds the job's
lease. The official ``put()`` and ``put_writes()`` write through that same
connection without committing, so the check and the write commit or roll back
together, and the job cannot be reclaimed in between. A stale worker whose job
was reclaimed can therefore neither overwrite nor advance the current owner's
workflow. PostgreSQL bounds every checkpoint transaction, so a stalled writer
cannot hold the job row and block lease renewal or recovery indefinitely.

Evidence and activity a step records are stored in the evidence and activity
tables in the same fenced transaction as the step's writes, evidence first.
Only the writes the official saver retains are stored, so the tables match the
checkpoints; see ``evidence`` and ``activity``.
"""

import logging
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import psycopg
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
)
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import DictRow, dict_row
from sqlalchemy import Engine

from agentic_technical_intelligence.database import CONNECT_TIMEOUT_SECONDS
from agentic_technical_intelligence.investigations.activity import (
    ACTIVITY_CHANNEL,
    store_activity,
)
from agentic_technical_intelligence.investigations.evidence import (
    EVIDENCE_CHANNEL,
    store_evidence,
)
from agentic_technical_intelligence.investigations.job_queue import (
    LEASE_DURATION_SECONDS,
    JobLeaseLostError,
    lease_timings,
)

logger = logging.getLogger(__name__)

CHECKPOINT_SCHEMA = "investigations"
# The tables the official saver's setup() creates. Named here only so migrations
# can drop them and schema comparisons can skip them; the saver owns their structure.
CHECKPOINT_TABLES = (
    "checkpoint_writes",
    "checkpoint_blobs",
    "checkpoints",
    "checkpoint_migrations",
)

# Checkpoint connections bound their transactions with transaction_timeout, which
# PostgreSQL added in version 17.
MIN_POSTGRESQL_VERSION = 17


class UnsupportedDatabaseError(RuntimeError):
    """Raised when the PostgreSQL server is too old for checkpoint transaction timeouts."""


def require_supported_postgresql(server_version_num: int, server_version: str) -> None:
    """Ensure the server supports the transaction timeouts checkpoint writes rely on.

    Args:
        server_version_num: The server's ``server_version_num``, such as ``180006``.
        server_version: The server's ``server_version``, for the error message.

    Raises:
        UnsupportedDatabaseError: If the server is older than ``MIN_POSTGRESQL_VERSION``.
    """
    if server_version_num < MIN_POSTGRESQL_VERSION * 10_000:
        raise UnsupportedDatabaseError(
            f"PostgreSQL {MIN_POSTGRESQL_VERSION} or later is required, because checkpoint "
            f"writes rely on transaction_timeout; the server runs PostgreSQL {server_version}. "
            "Upgrade the database server."
        )


# Share-locks the job row until the transaction ends. Claiming a job skips locked
# rows, so the job cannot be reclaimed between this check and the checkpoint write.
_LEASE_CHECK_SQL = """
SELECT 1 FROM investigations.jobs
WHERE id = %s AND investigation_id = %s AND status = 'running' AND lease_token = %s
FOR SHARE
"""


# A channel's writes the official saver retains for a task of a checkpoint. It keys each
# write by the task and the write's index, its position in the task's writes, and keeps
# the first write at each index; see ``PostgresSaver.put_writes``.
_RETAINED_WRITES_SQL = """
SELECT type, blob FROM investigations.checkpoint_writes
WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s AND task_id = %s
    AND channel = %s
ORDER BY idx
"""


def connect_checkpoint_database(
    engine: Engine,
    *,
    transaction_timeout_ms: int = lease_timings(
        LEASE_DURATION_SECONDS
    ).checkpoint_transaction_timeout_ms,
) -> psycopg.Connection[DictRow]:
    """Open a dedicated connection for one job's checkpoint saver.

    The connection uses the settings the official saver requires and resolves
    its tables in the checkpoint schema. PostgreSQL ends any of its
    transactions, including one stalled between statements, after
    ``transaction_timeout_ms``: it rolls the transaction back, releases its
    locks, and closes the connection, so later checkpoint operations fail. The
    timeout keeps a checkpoint write from holding the job row longer than the
    lease protocol allows; see ``queue.LeaseTimings``. Close the connection when
    the job's workflow ends.

    Args:
        engine: The application engine, whose database the connection opens.
        transaction_timeout_ms: The longest a transaction may last, from the
            job's ``LeaseTimings``.

    Returns:
        A new connection.
    """
    conninfo = engine.url.set(drivername="postgresql").render_as_string(hide_password=False)
    return psycopg.Connection[DictRow].connect(
        conninfo,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
        connect_timeout=CONNECT_TIMEOUT_SECONDS,
        options=(
            f"-c search_path={CHECKPOINT_SCHEMA} -c transaction_timeout={transaction_timeout_ms}"
        ),
    )


class LeaseFencedCheckpointSaver(PostgresSaver):
    """The official saver, restricted to one job's investigation and lease.

    Reads and writes are refused for any thread other than the investigation's.
    Writes succeed only while the job is ``running`` under the saver's lease
    token; otherwise they raise ``JobLeaseLostError`` and store nothing.
    Deleting or pruning checkpoints is not a job's business and is refused.
    """

    def __init__(
        self,
        conn: psycopg.Connection[DictRow],
        *,
        investigation_id: uuid.UUID,
        job_id: int,
        lease_token: uuid.UUID,
    ) -> None:
        # A single connection, never a pool: the lease check and the official
        # write must use the same connection to share one transaction.
        super().__init__(conn)
        self._connection = conn
        self._investigation_id = investigation_id
        self._job_id = job_id
        self._lease_token = lease_token
        # Serializes fenced writes; LangGraph may store writes from several threads.
        self._fence_lock = threading.Lock()

    def __repr__(self) -> str:
        # The lease token is a credential, so it is never part of the representation.
        return (
            f"LeaseFencedCheckpointSaver(investigation_id={self._investigation_id}, "
            f"job_id={self._job_id})"
        )

    @property
    def thread_id(self) -> str:
        """The checkpoint thread ID of the saver's investigation."""
        return str(self._investigation_id)

    def _check_thread(self, config: RunnableConfig | None) -> None:
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        if thread_id != self.thread_id:
            raise ValueError("Checkpoint access outside the job's investigation.")

    def _require_lease(self) -> None:
        owned = self._connection.execute(
            _LEASE_CHECK_SQL, (self._job_id, self._investigation_id, self._lease_token)
        ).fetchone()
        if owned is None:
            raise JobLeaseLostError(f"Job {self._job_id} is not running under this lease.")

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Return a checkpoint of the investigation's thread; see ``PostgresSaver``."""
        self._check_thread(config)
        return super().get_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints of the investigation's thread; see ``PostgresSaver``."""
        self._check_thread(config)
        return super().list(config, filter=filter, before=before, limit=limit)

    def get_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        """Read channel history of the investigation's thread; see ``PostgresSaver``."""
        self._check_thread(config)
        return super().get_delta_channel_history(config=config, channels=channels)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store a checkpoint if the job still holds its lease; see ``PostgresSaver``.

        Raises:
            JobLeaseLostError: If the job is no longer running under the saver's lease.
            ValueError: If the config is for another investigation's thread.
        """
        self._check_thread(config)
        with self._fence_lock, self._connection.transaction():
            self._require_lease()
            return super().put(config, checkpoint, metadata, new_versions)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Store a task's writes if the job still holds its lease; see ``PostgresSaver``.

        If the writes include evidence or activity, the writes of each that the
        official saver retains for the task are then stored in the evidence
        and activity tables, in the same transaction, evidence first. A
        repeated write that conflicts by index with a retained write is ignored
        by the official saver, so its records are not stored; records already
        stored are skipped.

        Raises:
            ActivityStorageError: If the investigation has no verified customer
                to store activity for.
            EvidenceStorageError: If the investigation has no verified customer
                to store evidence for.
            JobLeaseLostError: If the job is no longer running under the saver's lease.
            ValueError: If the config is for another investigation's thread.
        """
        self._check_thread(config)
        with self._fence_lock, self._connection.transaction():
            self._require_lease()
            super().put_writes(config, writes, task_id, task_path)
            channels = {channel for channel, _ in writes}
            if EVIDENCE_CHANNEL in channels:
                self._store_retained_evidence(config, task_id)
            if ACTIVITY_CHANNEL in channels:
                self._store_retained_activity(config, task_id)

    def _retained(self, config: RunnableConfig, task_id: str, channel: str) -> Sequence[Any]:
        """Return the records of a list channel's retained writes for a task, in order."""
        configurable = config["configurable"]
        rows = self._connection.execute(
            _RETAINED_WRITES_SQL,
            (
                configurable["thread_id"],
                configurable["checkpoint_ns"],
                configurable["checkpoint_id"],
                task_id,
                channel,
            ),
        ).fetchall()
        values = (self.serde.loads_typed((row["type"], row["blob"])) for row in rows)
        return [record for value in values if isinstance(value, list) for record in value]

    def _store_retained_evidence(self, config: RunnableConfig, task_id: str) -> None:
        records = self._retained(config, task_id, EVIDENCE_CHANNEL)
        if not records:
            return
        stored = store_evidence(self._connection, self._investigation_id, records)
        logger.info(
            "Evidence stored: investigation_id=%s job_id=%s retained=%d stored=%d",
            self._investigation_id,
            self._job_id,
            len(records),
            stored,
        )

    def _store_retained_activity(self, config: RunnableConfig, task_id: str) -> None:
        records = self._retained(config, task_id, ACTIVITY_CHANNEL)
        if not records:
            return
        stored = store_activity(self._connection, self._investigation_id, records)
        logger.info(
            "Activity stored: investigation_id=%s job_id=%s kinds=%s retained=%d stored=%d",
            self._investigation_id,
            self._job_id,
            ",".join(record["kind"] for record in records),
            len(records),
            stored,
        )

    def delete_thread(self, thread_id: str) -> None:
        """Refuse to delete checkpoints during job execution."""
        raise NotImplementedError("Checkpoints are not deleted during job execution.")

    def prune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        """Refuse to prune checkpoints during job execution."""
        raise NotImplementedError("Checkpoints are not pruned during job execution.")
