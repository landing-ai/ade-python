from __future__ import annotations

from enum import Enum
from typing import Dict, Optional
from datetime import datetime

from pydantic import Field

from ..._models import BaseModel

__all__ = ["JobStatus", "JobError", "Job"]


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobError(BaseModel):
    code: Optional[str] = None
    message: Optional[str] = None


class Job(BaseModel):
    """One normalized job shape across parse and extract (envelopes diverge upstream)."""

    job_id: str
    status: JobStatus
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: Optional[float] = None
    # Populated on completion: V2ParseResponse for parse jobs, V2ExtractResult for extract jobs,
    # V2RecipeRunResult for recipe jobs.
    result: Optional[object] = None
    # Why a `processing` job is waiting, when it is: `rate_limited` means the job is queued
    # until your plan's rate limit has room for it (this can appear up to a minute after the
    # wait starts). `None` when the job is not waiting. Reported on extract jobs.
    pending_reason: Optional[str] = None
    error: Optional[JobError] = None
    # The result's metadata block (billing included), surfaced top-level only when
    # `output_save_url` was set: the content was delivered to `output_url` instead of
    # inline, but the metadata receipt still rides back on the job. Same shape as the
    # inline result's `metadata`; for inline jobs it lives on `result.metadata` instead.
    metadata: Optional[Dict[str, object]] = None
    # Full original envelope for fields not surfaced above (org_id, output_url, version, ...).
    raw: Dict[str, object] = Field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)
