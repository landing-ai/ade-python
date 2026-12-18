# tests/test_v2_normalize.py
from __future__ import annotations

from typing import Any, Dict
from datetime import datetime, timezone

from landingai_ade.types.v2 import (
    JobStatus,
    V2ExtractResult,
    V2ParseResponse,
    V2RecipeRunResult,
    V2BuildSchemaResponse,
)
from landingai_ade.resources.v2._normalize import (
    normalize_parse_job,
    normalize_recipe_job,
    normalize_extract_job,
    normalize_build_schema_job,
)


def test_normalize_parse_job_epoch_and_data() -> None:
    raw = {
        "job_id": "p1",
        "status": "completed",
        "received_at": 1_700_000_000,
        "created_at": 1_700_000_005,
        "progress": 1.0,
        "org_id": "o1",
        "output_url": None,
        "data": {"markdown": "# hi", "metadata": {"job_id": "p1", "page_count": 1}},
    }
    job = normalize_parse_job(raw)
    assert job.job_id == "p1"
    assert job.status is JobStatus.COMPLETED
    assert job.created_at is not None and job.created_at.year == 2023
    assert isinstance(job.result, V2ParseResponse)
    assert job.result.markdown == "# hi"
    assert job.error is None
    assert job.raw["org_id"] == "o1"  # envelope-only fields preserved


def test_normalize_parse_job_preserves_epoch_zero_created_at() -> None:
    # created_at == 0 (epoch) is falsy but must NOT be treated as missing;
    # it must not fall back to received_at. received_at=123 is also within
    # 1970, so we assert the exact instant (not just the year) to ensure the
    # received_at fallback (00:02:03) wasn't used instead of epoch (00:00:00).
    raw = {"job_id": "p", "status": "pending", "created_at": 0, "received_at": 123}
    job = normalize_parse_job(raw)
    assert job.created_at is not None
    assert job.created_at.year == 1970
    assert job.created_at == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_normalize_parse_job_failure_reason() -> None:
    raw = {"job_id": "p2", "status": "failed", "failure_reason": "bad pdf", "created_at": 1_700_000_000}
    job = normalize_parse_job(raw)
    assert job.status is JobStatus.FAILED
    assert job.error is not None and job.error.message == "bad pdf"
    assert job.result is None


def test_normalize_parse_job_result_envelope_and_iso_timestamps() -> None:
    # The current parse-job envelope carries the response under `result` (not the
    # legacy `data`) and uses ISO-8601 `created_at`/`completed_at` timestamps.
    raw = {
        "job_id": "parse-abc",
        "status": "completed",
        "created_at": "2026-01-02T03:04:05Z",
        "completed_at": "2026-01-02T03:04:09Z",
        "progress": 1.0,
        "result": {"markdown": "# hi", "metadata": {"job_id": "parse-abc", "page_count": 1}},
    }
    job = normalize_parse_job(raw)
    assert job.status is JobStatus.COMPLETED
    assert job.created_at is not None and job.created_at.year == 2026
    assert job.completed_at is not None and job.completed_at.year == 2026
    assert isinstance(job.result, V2ParseResponse)
    assert job.result.markdown == "# hi"
    assert job.error is None


def test_normalize_parse_job_error_object() -> None:
    # The current parse-job failure shape is a structured `error` {code, message}.
    raw = {"job_id": "parse-x", "status": "failed", "error": {"code": "bad_pdf", "message": "boom"}}
    job = normalize_parse_job(raw)
    assert job.status is JobStatus.FAILED
    assert job.error is not None and job.error.code == "bad_pdf" and job.error.message == "boom"
    assert job.result is None


def test_normalize_extract_job_iso_and_result() -> None:
    raw: Dict[str, Any] = {
        "job_id": "e1",
        "status": "completed",
        "created_at": "2026-01-02T03:04:05Z",
        "completed_at": "2026-01-02T03:04:09Z",
        "result": {
            "extraction": {"revenue": "1M"},
            "extraction_metadata": {"revenue": {"value": "1M", "spans": []}},
            "markdown": "# doc",
            "metadata": {"job_id": "e1", "version": "extract-1", "duration_ms": 10},
        },
    }
    job = normalize_extract_job(raw)
    assert job.status is JobStatus.COMPLETED
    assert job.created_at is not None and job.created_at.year == 2026
    assert job.completed_at is not None
    assert isinstance(job.result, V2ExtractResult)
    assert job.result.metadata.version == "extract-1"


def test_normalize_extract_job_error_object() -> None:
    raw = {"job_id": "e2", "status": "failed", "error": {"code": "internal_error", "message": "boom"}}
    job = normalize_extract_job(raw)
    assert job.status is JobStatus.FAILED
    assert job.error is not None and job.error.code == "internal_error"


def test_normalize_parse_job_output_save_url_surfaces_metadata() -> None:
    # When `output_save_url` was set, the completed job delivers the result to
    # `output_url` (no inline `result`) but still rides the metadata receipt back
    # top-level, where it's surfaced on `Job.metadata`.
    raw: Dict[str, Any] = {
        "job_id": "parse-osu",
        "status": "completed",
        "output_url": "https://example.com/out.json",
        "metadata": {"job_id": "parse-osu", "page_count": 3, "billing": {"total_credits": 2.0}},
    }
    job = normalize_parse_job(raw)
    assert job.status is JobStatus.COMPLETED
    assert job.result is None  # delivered out-of-band, not inline
    assert job.metadata is not None
    assert job.metadata["page_count"] == 3
    assert job.raw["output_url"] == "https://example.com/out.json"


def test_normalize_extract_job_output_save_url_surfaces_metadata() -> None:
    raw: Dict[str, Any] = {
        "job_id": "extract-osu",
        "status": "completed",
        "output_url": "https://example.com/out.json",
        "metadata": {"job_id": "extract-osu", "duration_ms": 42, "billing": {"total_credits": 1.0}},
    }
    job = normalize_extract_job(raw)
    assert job.status is JobStatus.COMPLETED
    assert job.result is None
    assert job.metadata is not None
    assert job.metadata["duration_ms"] == 42


def test_normalize_job_inline_result_leaves_metadata_none() -> None:
    # Inline jobs carry metadata inside `result.metadata`; the top-level
    # `Job.metadata` receipt is only populated for `output_save_url` deliveries.
    raw: Dict[str, Any] = {
        "job_id": "parse-inline",
        "status": "completed",
        "result": {"markdown": "# hi", "metadata": {"job_id": "parse-inline", "page_count": 1}},
    }
    job = normalize_parse_job(raw)
    assert job.metadata is None
    assert isinstance(job.result, V2ParseResponse)
    assert job.result.metadata is not None and job.result.metadata.page_count == 1


def test_normalize_parse_job_minimal_create_envelope_defaults_to_pending() -> None:
    # Live /v2/parse/jobs create (202) response is minimal: only job_id, no status.
    raw = {"job_id": "parse-api-x"}
    job = normalize_parse_job(raw)
    assert job.job_id == "parse-api-x"
    assert job.status is JobStatus.PENDING
    assert job.result is None
    assert job.error is None


def test_normalize_extract_job_minimal_create_envelope_defaults_to_pending() -> None:
    raw = {"job_id": "v2-extract-x"}
    job = normalize_extract_job(raw)
    assert job.job_id == "v2-extract-x"
    assert job.status is JobStatus.PENDING
    assert job.result is None
    assert job.error is None


def test_normalize_parse_job_unknown_status_defaults_to_pending() -> None:
    # A new/renamed status from the gateway must not crash the normalizer;
    # the original raw status is preserved in job.raw for inspection.
    raw = {"job_id": "p", "status": "some_brand_new_status"}
    job = normalize_parse_job(raw)
    assert job.status is JobStatus.PENDING
    assert job.raw["status"] == "some_brand_new_status"


def test_normalize_extract_job_unknown_status_defaults_to_pending() -> None:
    raw = {"job_id": "e", "status": "some_brand_new_status"}
    job = normalize_extract_job(raw)
    assert job.status is JobStatus.PENDING
    assert job.raw["status"] == "some_brand_new_status"


def test_normalize_build_schema_job_iso_and_result() -> None:
    raw: Dict[str, Any] = {
        "job_id": "extract-bs1",
        "status": "completed",
        "created_at": "2026-01-02T03:04:05Z",
        "completed_at": "2026-01-02T03:04:09Z",
        "result": {
            "extraction_schema": '{"type": "object", "properties": {}}',
            "metadata": {"job_id": "extract-bs1", "duration_ms": 10, "openapi_spec": "https://x/openapi.json"},
        },
    }
    job = normalize_build_schema_job(raw)
    assert job.status is JobStatus.COMPLETED
    assert job.created_at is not None and job.created_at.year == 2026
    assert isinstance(job.result, V2BuildSchemaResponse)
    assert job.result.metadata.job_id == "extract-bs1"
    assert job.result.extraction_schema.startswith("{")


def test_normalize_build_schema_job_error_object() -> None:
    raw = {"job_id": "bs2", "status": "failed", "error": {"code": "internal_error", "message": "boom"}}
    job = normalize_build_schema_job(raw)
    assert job.status is JobStatus.FAILED
    assert job.error is not None and job.error.code == "internal_error"


def test_normalize_build_schema_job_minimal_create_envelope_defaults_to_pending() -> None:
    raw = {"job_id": "extract-bs-x"}
    job = normalize_build_schema_job(raw)
    assert job.job_id == "extract-bs-x"
    assert job.status is JobStatus.PENDING
    assert job.result is None


def test_normalize_build_schema_job_smoke() -> None:
    raw = {"job_id": "bs-x", "status": "completed", "result": {"extraction_schema": "{}"}}
    job = normalize_build_schema_job(raw)
    assert job.job_id == "bs-x"
    assert job.status is JobStatus.COMPLETED


def test_normalize_recipe_job_iso_and_result() -> None:
    raw: Dict[str, Any] = {
        "job_id": "recipe-run-1",
        "status": "completed",
        "created_at": "2026-12-15T00:00:00Z",
        "completed_at": "2026-12-15T00:01:00Z",
        "result": {"status": "success", "output": {"a": 1}, "review": [], "checks": []},
    }
    job = normalize_recipe_job(raw)
    assert job.status is JobStatus.COMPLETED
    assert job.created_at == datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc)
    assert job.completed_at == datetime(2026, 12, 15, 0, 1, tzinfo=timezone.utc)
    assert isinstance(job.result, V2RecipeRunResult)
    assert job.result.status == "success" and job.result.output == {"a": 1}
    assert job.error is None and job.pending_reason is None


def test_normalize_recipe_job_error_object_and_failure_reason() -> None:
    failed = normalize_recipe_job(
        {"job_id": "r1", "status": "failed", "error": {"code": "internal_error", "message": "boom"}}
    )
    assert failed.status is JobStatus.FAILED
    assert failed.error is not None and failed.error.code == "internal_error"
    listed = normalize_recipe_job({"job_id": "r2", "status": "failed", "failure_reason": "bad zip"})
    assert listed.error is not None and listed.error.message == "bad zip"


def test_normalize_recipe_job_cancelled_and_unknown_status() -> None:
    assert normalize_recipe_job({"job_id": "r1", "status": "cancelled"}).status is JobStatus.CANCELLED
    assert normalize_recipe_job({"job_id": "r1", "status": "mystery"}).status is JobStatus.PENDING


def test_normalize_extract_job_pending_reason() -> None:
    job = normalize_extract_job({"job_id": "e1", "status": "processing", "pending_reason": "rate_limited"})
    assert job.pending_reason == "rate_limited"
    assert (
        normalize_extract_job({"job_id": "e1", "status": "processing", "pending_reason": None}).pending_reason is None
    )
    assert normalize_extract_job({"job_id": "e1", "status": "processing"}).pending_reason is None
