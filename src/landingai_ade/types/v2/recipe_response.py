from __future__ import annotations

from typing import Dict, List, Union, Optional

from pydantic import StrictInt, StrictStr, StrictBool, StrictFloat

from ..._models import BaseModel

__all__ = [
    "V2RecipeBox",
    "V2RecipeSource",
    "V2RecipeCheckResult",
    "V2RecipeReviewItem",
    "V2RecipeHighlightValue",
    "V2RecipeHighlightFigure",
    "V2RecipeHighlightColumn",
    "V2RecipeHighlightTable",
    "V2RecipeHighlightList",
    "V2RecipeHighlights",
    "V2RecipeInfo",
    "V2RecipeRunMetadata",
    "V2RecipeRunResult",
]

# A value shown in a recipe's highlights: a number, text, yes/no, a list of those,
# or `None`. The strict members keep each value's JSON type on Pydantic v1 too,
# which would otherwise coerce it to the first member that accepts it.
V2RecipeHighlightValue = Union[
    StrictBool,
    StrictInt,
    StrictFloat,
    StrictStr,
    List[Optional[Union[StrictBool, StrictInt, StrictFloat, StrictStr]]],
    None,
]


class V2RecipeBox(BaseModel):
    """A region of a page, as `[0, 1]` fractions of the page's width and height."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float


class V2RecipeSource(BaseModel):
    """A page or file a check or review item refers to."""

    # The file name.
    document: str
    # The 1-based page, or `None` for the whole file.
    page: Optional[int] = None
    # The region of the page the source is about, such as the line or table cell
    # that shows a value; `None` for the whole page.
    box: Optional[V2RecipeBox] = None


class V2RecipeCheckResult(BaseModel):
    """The result of one of the recipe's checks on the final output."""

    # The check function's name.
    name: str
    # `True` when `result` is `passed`.
    passed: bool
    # `passed`, `failed`, or `undetermined` (the check could not decide). Rely on
    # the output only where no check failed or is undetermined.
    result: Optional[str] = None
    # `agent` when a model looked at the case's pages, `code` when the check only
    # ran code.
    by: Optional[str] = None
    # Why the check decided what it did, when it says.
    reason: Optional[str] = None
    # What the check found.
    problems: Optional[List[str]] = None
    # The pages or files the check looked at.
    sources: Optional[List[V2RecipeSource]] = None


class V2RecipeReviewItem(BaseModel):
    """Something the run could not settle, for a person to look at."""

    # Why a person must look, in plain words.
    reason: str
    # A JSON pointer into `output`, such as `/patient/date_of_birth`, or `None`
    # for the whole case.
    field: Optional[str] = None
    # The pages it is about.
    sources: Optional[List[V2RecipeSource]] = None


class V2RecipeHighlightFigure(BaseModel):
    """One key fact from the output."""

    # What the value is, in the reader's words.
    label: str
    # The value, taken from the output.
    value: V2RecipeHighlightValue = None
    # How to show the value: `money`, `number`, `percent`, `date`, `text`,
    # `yesno`, or `list`.
    format: Optional[str] = None
    # `good`, `warn`, `bad`, or `neutral`.
    tone: Optional[str] = None
    # A short word that sums up the value, such as `NEGATIVE CASH FLOW`.
    verdict: Optional[str] = None


class V2RecipeHighlightColumn(BaseModel):
    # The column's heading.
    label: str
    # How to show the column's values (same values as `V2RecipeHighlightFigure.format`).
    format: Optional[str] = None


class V2RecipeHighlightTable(BaseModel):
    """A small table computed from the output."""

    # The table's title.
    label: str
    # The columns, in order.
    columns: List[V2RecipeHighlightColumn]
    # One cell per column in each row.
    rows: List[List[V2RecipeHighlightValue]]


class V2RecipeHighlightList(BaseModel):
    """A list of things a person should look at."""

    # What the items are, such as `Years with no K-1`.
    label: str
    # The things to look at.
    items: List[str]


class V2RecipeHighlights(BaseModel):
    """The recipe's summary of the output, to show first. Every part is optional."""

    # The one answer the reader waits for.
    headline: Optional[V2RecipeHighlightFigure] = None
    # Key facts, most important first.
    figures: Optional[List[V2RecipeHighlightFigure]] = None
    # Small tables.
    tables: Optional[List[V2RecipeHighlightTable]] = None
    # Lists of things a person should look at.
    watch: Optional[List[V2RecipeHighlightList]] = None


class V2RecipeInfo(BaseModel):
    """Which recipe produced the output."""

    # The recipe's name, from its `SKILL.md`.
    name: str
    # The sha256 digest of the recipe zip.
    digest: str


class V2RecipeRunMetadata(BaseModel):
    """Information about a recipe run."""

    # The run's ID. Include it when contacting support.
    run_id: str
    # The runtime version that ran, such as `recipe-run-20261210`.
    version: str
    # The number of documents.
    documents: int
    # The number of pages.
    pages: int
    # The time the run took, in milliseconds.
    duration_ms: int
    # URL of the OpenAPI spec covering this API.
    openapi_spec: str
    # Which recipe produced the output.
    recipe: Optional[V2RecipeInfo] = None
    # Your `reference` for the case, as sent.
    reference: Optional[str] = None


class V2RecipeRunResult(BaseModel):
    """The result of a completed recipe job."""

    # `success`: no check failed and nothing needs a person, so use the output.
    # `needs_attention`: no check failed, but `review` lists what a person must
    # look at. `checks_failed`: a check failed or could not decide, so do not rely
    # on the fields it names.
    status: Optional[str] = None
    # The output, valid against the recipe's `schema.json`.
    output: Optional[Dict[str, object]] = None
    # What a person must look at; empty when nothing.
    review: Optional[List[V2RecipeReviewItem]] = None
    # The result of each of the recipe's checks on the final output.
    checks: Optional[List[V2RecipeCheckResult]] = None
    # The recipe's summary of the output, to show first; `None` when the recipe
    # has none.
    highlights: Optional[V2RecipeHighlights] = None
    metadata: Optional[V2RecipeRunMetadata] = None
