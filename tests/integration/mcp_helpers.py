"""Helpers that run the MCP server as a separate process, as in deployment."""

import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass

import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult
from sqlalchemy import URL
from sqlalchemy.orm import Session, sessionmaker

from agentic_technical_intelligence.investigations.job_queue import claim_next_job, enqueue_job
from agentic_technical_intelligence.investigations.models import Investigation

from .access_helpers import grant_customer_access

SERVER_COMMAND = [sys.executable, "-m", "agentic_technical_intelligence.mcp_server"]
HOST = "127.0.0.1"
TIMEOUT_SECONDS = 30

# The engineer who starts the investigations created by start_job.
ENGINEER_ID = uuid.UUID("00000000-0000-0000-0000-00000000a0a0")


@dataclass
class RunningServer:
    process: subprocess.Popen[str]
    url: str

    def stop(self) -> str:
        """Stop the server and return everything it logged."""
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
        try:
            return self.process.communicate(timeout=TIMEOUT_SECONDS)[1]
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()


def free_port() -> int:
    """Return a loopback port that is currently free."""
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


@contextmanager
def running_mcp_server(database_url: URL, allowed_hosts: str = "") -> Generator[RunningServer]:
    """Start the MCP server on a free loopback port and stop it on exit.

    ``allowed_hosts`` is passed as ``MCP_SERVER_ALLOWED_HOSTS``.
    """
    port = free_port()
    env = {key: value for key, value in os.environ.items() if not key.startswith("MCP_SERVER_")}
    env |= {
        "MCP_SERVER_HOST": HOST,
        "MCP_SERVER_PORT": str(port),
        "MCP_SERVER_ALLOWED_HOSTS": allowed_hosts,
        "DATABASE_URL": database_url.render_as_string(hide_password=False),
    }
    process = subprocess.Popen(SERVER_COMMAND, env=env, stderr=subprocess.PIPE, text=True)
    server = RunningServer(process, f"http://{HOST}:{port}/mcp")
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while True:
        if process.poll() is not None:
            pytest.fail(f"MCP server exited during startup:\n{server.stop()}")
        try:
            socket.create_connection((HOST, port), timeout=1).close()
            break
        except OSError:
            if time.monotonic() > deadline:
                server.stop()
                pytest.fail("MCP server did not start listening in time.")
            time.sleep(0.1)
    try:
        yield server
    finally:
        server.stop()


@asynccontextmanager
async def mcp_client(server: RunningServer, authorization: str | None) -> AsyncGenerator[Client]:
    """Connect to the server over HTTP, sending ``authorization`` as the Authorization header."""
    headers = {} if authorization is None else {"Authorization": authorization}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=TIMEOUT_SECONDS) as http_client,
        Client(streamable_http_client(server.url, http_client=http_client)) as client,
    ):
        yield client


def error_text(result: CallToolResult) -> str:
    """Return the text of a tool error result."""
    assert result.is_error is True
    [content] = result.content
    assert content.type == "text"
    return content.text


@dataclass(frozen=True)
class RunningJob:
    job_id: int
    lease_token: uuid.UUID
    customer_id: uuid.UUID

    @property
    def bearer(self) -> str:
        return f"Bearer {self.lease_token}"


def start_job(
    session_factory: sessionmaker[Session],
    engineer_id: uuid.UUID | None = ENGINEER_ID,
    customer_reference: str = "CUST-1001",
) -> RunningJob:
    """Create an investigation started by ``engineer_id`` and claim its job, like a worker.

    ``ENGINEER_ID`` is granted access to the customer.
    """
    customer_id = grant_customer_access(session_factory, ENGINEER_ID, customer_reference)
    with session_factory.begin() as session:
        investigation = Investigation(
            customer_id=customer_id,
            customer_reference=customer_reference,
            created_by_engineer_id=engineer_id,
            problem_description="API requests return 401.",
        )
        session.add(investigation)
        session.flush()
        enqueue_job(session, investigation.id)
    with session_factory.begin() as session:
        job = claim_next_job(session)
        assert job is not None and job.lease_token is not None
        return RunningJob(job.id, job.lease_token, customer_id)
