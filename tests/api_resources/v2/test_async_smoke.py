from __future__ import annotations

import json
from typing import Any, Dict

import httpx2
import pytest

from landingai_ade import AsyncLandingAIADE
from tests.mock_api import MockAPI
from landingai_ade.types.v2 import Job, JobStatus, V2ExtractResult, V2ParseResponse

APIKEY = "My Apikey"

EXTRACT_BODY: Dict[str, Any] = {
    "extraction": {},
    "extraction_metadata": {},
    "markdown": "m",
    "metadata": {"job_id": "e1", "version": "v", "duration_ms": 1},
}


@pytest.mark.asyncio
async def test_async_parse_and_jobs(mock_api: MockAPI) -> None:
    client = AsyncLandingAIADE(apikey=APIKEY)
    mock_api.post("https://api.ade.landing.ai/v2/parse").mock(
        return_value=httpx2.Response(200, json={"markdown": "# a", "metadata": {"job_id": "j"}})
    )
    assert isinstance(await client.v2.parse(document=b"x"), V2ParseResponse)

    mock_api.post("https://api.ade.landing.ai/v2/parse/jobs").mock(
        return_value=httpx2.Response(202, json={"job_id": "p1", "status": "pending"})
    )
    job = await client.v2.parse_jobs.create(document=b"x")
    assert isinstance(job, Job) and job.status is JobStatus.PENDING


@pytest.mark.asyncio
async def test_async_extract(mock_api: MockAPI) -> None:
    client = AsyncLandingAIADE(apikey=APIKEY)
    mock_api.post("https://api.ade.landing.ai/v2/extract").mock(return_value=httpx2.Response(200, json=EXTRACT_BODY))
    r = await client.v2.extract(schema={"type": "object"}, markdown="m")
    assert isinstance(r, V2ExtractResult)


@pytest.mark.asyncio
async def test_async_extract_folds_both_option_shorthands(mock_api: MockAPI) -> None:
    # The async mirrors share `_build_extract_body` with the sync methods, but the
    # kwargs are declared four times over (sync/async x run/create) -- a shorthand
    # added to only some of them is exactly the kind of drift that reads fine in a
    # diff. Pin both async entry points.
    client = AsyncLandingAIADE(apikey=APIKEY)

    sync_route = mock_api.post("https://api.ade.landing.ai/v2/extract").mock(
        return_value=httpx2.Response(200, json=EXTRACT_BODY)
    )
    await client.v2.extract(schema={"type": "object"}, markdown="m", strict=True, grounding=False)
    assert json.loads(sync_route.calls.last.request.content)["options"] == {"strict": True, "grounding": False}

    job_route = mock_api.post("https://api.ade.landing.ai/v2/extract/jobs").mock(
        return_value=httpx2.Response(202, json={"job_id": "e1", "status": "pending"})
    )
    await client.v2.extract_jobs.create(schema={"type": "object"}, markdown="m", grounding=False)
    assert json.loads(job_route.calls.last.request.content)["options"] == {"grounding": False}


@pytest.mark.asyncio
async def test_async_extract_jobs_create_get_and_wait(mock_api: MockAPI) -> None:
    """AsyncExtractJobsResource had zero coverage prior to this test: exercise
    create/get/wait end to end on the async client with a fake clock so no real
    time passes while polling."""
    client = AsyncLandingAIADE(apikey=APIKEY)

    mock_api.post("https://api.ade.landing.ai/v2/extract/jobs").mock(
        return_value=httpx2.Response(202, json={"job_id": "e1", "status": "pending"})
    )
    created = await client.v2.extract_jobs.create(schema={"type": "object"}, markdown="x")
    assert isinstance(created, Job)
    assert created.job_id == "e1" and created.status is JobStatus.PENDING

    responses = [
        httpx2.Response(200, json={"job_id": "e1", "status": "processing", "progress": 0.5}),
        httpx2.Response(200, json={"job_id": "e1", "status": "completed", "result": EXTRACT_BODY}),
    ]
    mock_api.get("https://api.ade.landing.ai/v2/extract/jobs/e1").mock(side_effect=responses)

    fetched = await client.v2.extract_jobs.get("e1")
    assert fetched.status is JobStatus.PROCESSING

    ticks = iter([0.0, 0.0, 0.1, 0.2, 0.3])
    waited = await client.v2.extract_jobs.wait("e1", timeout=30, poll_interval=0.01, _monotonic=lambda: next(ticks))
    assert waited.status is JobStatus.COMPLETED
    assert isinstance(waited.result, V2ExtractResult)


@pytest.mark.asyncio
async def test_async_job_lists_send_page_size_as_camel_case(mock_api: MockAPI) -> None:
    # The async `list` mirrors carry the renamed `pageSize` query parameter too.
    client = AsyncLandingAIADE(apikey=APIKEY)
    empty: Dict[str, Any] = {"jobs": [], "has_more": False}

    parse_route = mock_api.get("https://api.ade.landing.ai/v2/parse/jobs").mock(
        return_value=httpx2.Response(200, json=empty)
    )
    await client.v2.parse_jobs.list(page_size=5)
    assert parse_route.calls.last.request.url.params["pageSize"] == "5"
    assert "page_size" not in parse_route.calls.last.request.url.params

    extract_route = mock_api.get("https://api.ade.landing.ai/v2/extract/jobs").mock(
        return_value=httpx2.Response(200, json=empty)
    )
    await client.v2.extract_jobs.list(page_size=25)
    assert extract_route.calls.last.request.url.params["pageSize"] == "25"
    assert "page_size" not in extract_route.calls.last.request.url.params
