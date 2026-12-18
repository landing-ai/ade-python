from __future__ import annotations

import re
import json
from typing import Any, Dict, List
from pathlib import Path

import httpx2
import pytest

from landingai_ade import LandingAIADE, NotFoundError, AsyncLandingAIADE
from tests.mock_api import MockAPI
from landingai_ade.types.v2 import Job, JobStatus, V2RecipeRunResult
from landingai_ade.lib.v2_errors import JobFailedError

APIKEY = "My Apikey"
BASE = "https://api.ade.landing.ai"

RECIPE_RESULT: Dict[str, Any] = {
    "status": "needs_attention",
    "output": {"patient": {"name": "Ada", "date_of_birth": None}},
    "review": [
        {
            "field": "/patient/date_of_birth",
            "reason": "The date of birth is not legible.",
            "sources": [
                {
                    "document": "intake.pdf",
                    "page": 1,
                    "box": {"xmin": 0.1, "ymin": 0.2, "xmax": 0.5, "ymax": 0.25},
                }
            ],
        }
    ],
    "checks": [
        {
            "name": "has_name",
            "passed": True,
            "result": "passed",
            "by": "code",
            "sources": [{"document": "intake.pdf"}],
        },
        {
            "name": "dob_present",
            "passed": False,
            "result": "undetermined",
            "by": "agent",
            "reason": "Could not read the field.",
            "problems": ["date_of_birth is null"],
        },
    ],
    "highlights": {
        "headline": {"label": "Patient", "value": "Ada", "format": "text", "tone": "neutral"},
        "figures": [{"label": "Balance", "value": -120.5, "format": "money", "tone": "bad", "verdict": "OVERDUE"}],
        "tables": [
            {
                "label": "Visits",
                "columns": [{"label": "Date", "format": "date"}, {"label": "Paid", "format": "yesno"}],
                "rows": [["2026-01-02", True], ["2026-02-03", None]],
            }
        ],
        "watch": [{"label": "Missing pages", "items": ["page 3"]}],
    },
    "metadata": {
        "run_id": "run-1",
        "version": "recipe-run-20261210",
        "documents": 1,
        "pages": 2,
        "duration_ms": 1234,
        "openapi_spec": "https://example.com/openapi.json",
        "recipe": {"name": "intake", "digest": "abc123"},
        "reference": "case-42",
    },
}


def _multipart_names(body: bytes) -> List[str]:
    """The `name="..."` of every part in a multipart body, in order (not `filename="..."`)."""
    return [m.decode() for m in re.findall(rb'(?<!file)name="([^"]*)"', body)]


def test_recipe_job_create_with_files_sends_multipart(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY)
    route = mock_api.post(f"{BASE}/v2/recipes/jobs").mock(
        return_value=httpx2.Response(
            202, json={"job_id": "recipe-run-1", "status": "pending", "created_at": "2026-12-15T00:00:00Z"}
        )
    )
    job = client.v2.recipes_jobs.create(
        recipe=("recipe.zip", b"PK\x03\x04zip"),
        documents=[("a.pdf", b"%PDF-a"), ("b.pdf", b"%PDF-b")],
        reference="case-42",
        version="recipe-run-20261210",
    )
    assert isinstance(job, Job)
    assert job.job_id == "recipe-run-1" and job.status is JobStatus.PENDING
    assert job.created_at is not None
    request = route.calls.last.request
    assert request.headers["content-type"].startswith("multipart/form-data")
    names = _multipart_names(request.content)
    assert names.count("recipe") == 1
    assert names.count("documents") == 2
    assert "reference" in names and "version" in names
    assert b"case-42" in request.content
    assert b"recipe-run-20261210" in request.content


def test_recipe_job_create_accepts_path(mock_api: MockAPI, tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.zip"
    recipe.write_bytes(b"PK\x03\x04zip")
    doc = tmp_path / "intake.pdf"
    doc.write_bytes(b"%PDF-1.4")
    client = LandingAIADE(apikey=APIKEY)
    route = mock_api.post(f"{BASE}/v2/recipes/jobs").mock(
        return_value=httpx2.Response(202, json={"job_id": "recipe-run-2", "status": "pending"})
    )
    # A single document may be passed without wrapping it in a list.
    client.v2.recipes_jobs.create(recipe=recipe, documents=doc)
    request = route.calls.last.request
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'filename="recipe.zip"' in request.content
    assert b'filename="intake.pdf"' in request.content
    assert _multipart_names(request.content).count("documents") == 1


@pytest.mark.parametrize(
    "document",
    [("a.pdf", b"%PDF-a"), ("a.pdf", b"%PDF-a", "application/pdf"), ("a.pdf", Path(__file__))],
    ids=["2-tuple", "3-tuple", "path-content"],
)
def test_recipe_job_create_single_tuple_is_one_document(mock_api: MockAPI, document: Any) -> None:
    client = LandingAIADE(apikey=APIKEY)
    route = mock_api.post(f"{BASE}/v2/recipes/jobs").mock(
        return_value=httpx2.Response(202, json={"job_id": "recipe-run-3", "status": "pending"})
    )
    client.v2.recipes_jobs.create(recipe=("recipe.zip", b"PK\x03\x04zip"), documents=document)
    request = route.calls.last.request
    assert _multipart_names(request.content).count("documents") == 1
    assert b'filename="a.pdf"' in request.content


@pytest.mark.parametrize(
    "documents",
    [(Path("a.pdf"), Path("b.pdf")), (b"%PDF-a", b"%PDF-b"), ("a.pdf",), ("a", "b", "c", "d", "e")],
    ids=["paths", "bytes", "1-tuple", "5-tuple"],
)
def test_recipe_job_create_rejects_tuple_of_documents(documents: Any) -> None:
    client = LandingAIADE(apikey=APIKEY)
    with pytest.raises(TypeError, match="as a list"):
        client.v2.recipes_jobs.create(recipe=("recipe.zip", b"PK\x03\x04zip"), documents=documents)


def test_recipe_job_create_all_strings_sends_json(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY)
    route = mock_api.post(f"{BASE}/v2/recipes/jobs").mock(
        return_value=httpx2.Response(202, json={"job_id": "recipe-run-3", "status": "pending"})
    )
    client.v2.recipes_jobs.create(recipe="inline-recipe", documents=["inline doc"])
    request = route.calls.last.request
    assert request.headers["content-type"].startswith("application/json")
    assert json.loads(request.content) == {"recipe": "inline-recipe", "documents": ["inline doc"]}


def test_recipe_job_create_omits_unset_and_none_fields(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY)
    route = mock_api.post(f"{BASE}/v2/recipes/jobs").mock(
        return_value=httpx2.Response(202, json={"job_id": "recipe-run-4", "status": "pending"})
    )
    client.v2.recipes_jobs.create(recipe=b"PK", reference=None, version=None)
    names = _multipart_names(route.calls.last.request.content)
    assert names == ["recipe"]


def test_recipe_job_get_completed_has_typed_result(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY)
    mock_api.get(f"{BASE}/v2/recipes/jobs/recipe-run-1").mock(
        return_value=httpx2.Response(
            200,
            json={
                "job_id": "recipe-run-1",
                "status": "completed",
                "created_at": "2026-12-15T00:00:00Z",
                "completed_at": "2026-12-15T00:01:00Z",
                "result": RECIPE_RESULT,
            },
        )
    )
    job = client.v2.recipes_jobs.get("recipe-run-1")
    assert job.status is JobStatus.COMPLETED
    assert job.completed_at is not None
    assert isinstance(job.result, V2RecipeRunResult)
    result = job.result
    assert result.status == "needs_attention"
    assert result.output == {"patient": {"name": "Ada", "date_of_birth": None}}
    assert result.review is not None and result.review[0].field == "/patient/date_of_birth"
    sources = result.review[0].sources
    assert sources is not None and sources[0].page == 1
    assert sources[0].box is not None and sources[0].box.xmax == 0.5
    assert result.checks is not None and len(result.checks) == 2
    assert result.checks[0].passed is True and result.checks[0].by == "code"
    assert result.checks[1].result == "undetermined" and result.checks[1].problems == ["date_of_birth is null"]
    assert result.highlights is not None
    assert result.highlights.headline is not None and result.highlights.headline.value == "Ada"
    assert result.highlights.figures is not None and result.highlights.figures[0].verdict == "OVERDUE"
    assert result.highlights.tables is not None and result.highlights.tables[0].rows[1] == ["2026-02-03", None]
    assert result.highlights.watch is not None and result.highlights.watch[0].items == ["page 3"]
    assert result.metadata is not None
    assert result.metadata.run_id == "run-1" and result.metadata.reference == "case-42"
    assert result.metadata.recipe is not None and result.metadata.recipe.digest == "abc123"


def test_recipe_job_get_tolerates_missing_optional_result_fields(mock_api: MockAPI) -> None:
    # `highlights`, `metadata`, `review` and `checks` are optional: a missing key
    # and an explicit null both read as None.
    client = LandingAIADE(apikey=APIKEY)
    mock_api.get(f"{BASE}/v2/recipes/jobs/recipe-run-1").mock(
        return_value=httpx2.Response(
            200,
            json={"job_id": "recipe-run-1", "status": "completed", "result": {"status": "success", "highlights": None}},
        )
    )
    job = client.v2.recipes_jobs.get("recipe-run-1")
    assert isinstance(job.result, V2RecipeRunResult)
    assert job.result.status == "success"
    assert job.result.highlights is None
    assert job.result.metadata is None
    assert job.result.review is None


def test_recipe_job_get_failed_maps_error_object(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY)
    mock_api.get(f"{BASE}/v2/recipes/jobs/recipe-run-1").mock(
        return_value=httpx2.Response(
            200,
            json={
                "job_id": "recipe-run-1",
                "status": "failed",
                "error": {"code": "invalid_recipe", "message": "SKILL.md is missing"},
            },
        )
    )
    job = client.v2.recipes_jobs.get("recipe-run-1")
    assert job.status is JobStatus.FAILED
    assert job.error is not None
    assert job.error.code == "invalid_recipe" and job.error.message == "SKILL.md is missing"
    assert job.result is None


def test_recipe_job_get_404_raises_not_found(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY, max_retries=0)
    mock_api.get(f"{BASE}/v2/recipes/jobs/missing").mock(
        return_value=httpx2.Response(404, json={"code": "not_found", "message": "no such job"})
    )
    with pytest.raises(NotFoundError):
        client.v2.recipes_jobs.get("missing")


def test_recipe_job_get_empty_job_id_raises() -> None:
    client = LandingAIADE(apikey=APIKEY)
    with pytest.raises(ValueError):
        client.v2.recipes_jobs.get("")


def test_recipe_job_list_sends_query_and_carries_envelope(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY)
    route = mock_api.get(f"{BASE}/v2/recipes/jobs").mock(
        return_value=httpx2.Response(
            200,
            json={
                "jobs": [
                    {"job_id": "recipe-run-1", "status": "completed", "model_version": "recipe-run-20261210"},
                    {"job_id": "recipe-run-2", "status": "failed", "failure_reason": "bad zip"},
                    {"job_id": "recipe-run-3", "status": "cancelled"},
                ],
                "has_more": True,
                "page": 0,
                "page_size": 3,
            },
        )
    )
    jobs = client.v2.recipes_jobs.list(page=0, page_size=3, status=None)
    params = route.calls.last.request.url.params
    assert params.get("pageSize") == "3" and params.get("page") == "0"
    assert "status" not in params
    assert [j.job_id for j in jobs] == ["recipe-run-1", "recipe-run-2", "recipe-run-3"]
    assert jobs[1].error is not None and jobs[1].error.message == "bad zip"
    assert jobs[2].status is JobStatus.CANCELLED
    assert jobs.has_more is True and jobs.page == 0 and jobs.page_size == 3


def test_recipe_job_wait_polls_until_completed(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY)
    responses = [
        httpx2.Response(200, json={"job_id": "recipe-run-1", "status": "processing", "progress": 0.4}),
        httpx2.Response(200, json={"job_id": "recipe-run-1", "status": "completed", "result": RECIPE_RESULT}),
    ]
    mock_api.get(f"{BASE}/v2/recipes/jobs/recipe-run-1").mock(side_effect=responses)
    ticks = iter([0.0, 0.0, 0.1, 0.2, 0.3])
    job = client.v2.recipes_jobs.wait("recipe-run-1", timeout=30, poll_interval=0.01, _monotonic=lambda: next(ticks))
    assert job.status is JobStatus.COMPLETED
    assert isinstance(job.result, V2RecipeRunResult)


def test_recipe_job_wait_raise_on_failure(mock_api: MockAPI) -> None:
    client = LandingAIADE(apikey=APIKEY)
    mock_api.get(f"{BASE}/v2/recipes/jobs/recipe-run-1").mock(
        return_value=httpx2.Response(
            200, json={"job_id": "recipe-run-1", "status": "failed", "error": {"code": "internal_error"}}
        )
    )
    with pytest.raises(JobFailedError):
        client.v2.recipes_jobs.wait("recipe-run-1", timeout=30, poll_interval=0.01, raise_on_failure=True)


@pytest.mark.asyncio
async def test_async_recipe_job_create_get_and_wait(mock_api: MockAPI) -> None:
    client = AsyncLandingAIADE(apikey=APIKEY)
    create_route = mock_api.post(f"{BASE}/v2/recipes/jobs").mock(
        return_value=httpx2.Response(202, json={"job_id": "recipe-run-1", "status": "pending"})
    )
    mock_api.get(f"{BASE}/v2/recipes/jobs/recipe-run-1").mock(
        side_effect=[
            httpx2.Response(200, json={"job_id": "recipe-run-1", "status": "completed", "result": RECIPE_RESULT}),
            httpx2.Response(200, json={"job_id": "recipe-run-1", "status": "completed", "result": RECIPE_RESULT}),
        ]
    )
    created = await client.v2.recipes_jobs.create(recipe=b"PK", documents=[b"%PDF"])
    assert created.status is JobStatus.PENDING
    assert create_route.calls.last.request.headers["content-type"].startswith("multipart/form-data")
    fetched = await client.v2.recipes_jobs.get("recipe-run-1")
    assert isinstance(fetched.result, V2RecipeRunResult)
    ticks = iter([0.0, 0.0, 0.1])
    done = await client.v2.recipes_jobs.wait("recipe-run-1", timeout=30, _monotonic=lambda: next(ticks))
    assert done.status is JobStatus.COMPLETED


@pytest.mark.asyncio
async def test_async_recipe_job_list(mock_api: MockAPI) -> None:
    client = AsyncLandingAIADE(apikey=APIKEY)
    mock_api.get(f"{BASE}/v2/recipes/jobs").mock(
        return_value=httpx2.Response(200, json={"jobs": [{"job_id": "recipe-run-1", "status": "pending"}]})
    )
    jobs = await client.v2.recipes_jobs.list()
    assert len(jobs) == 1 and jobs[0].status is JobStatus.PENDING
    assert jobs.has_more is False
