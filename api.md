# Shared Types

```python
from landingai_ade.types import ParseGroundingBox, ParseMetadata
```

# LandingAIADE

Types:

```python
from landingai_ade.types import (
    ClassifyResponse,
    ExtractResponse,
    ExtractBuildSchemaResponse,
    ParseResponse,
    SectionResponse,
    SplitResponse,
)
```

Methods:

- <code title="post /v1/ade/classify">client.<a href="./src/landingai_ade/_client.py">classify</a>(\*\*<a href="src/landingai_ade/types/client_classify_params.py">params</a>) -> <a href="./src/landingai_ade/types/classify_response.py">ClassifyResponse</a></code>
- <code title="post /v1/ade/extract">client.<a href="./src/landingai_ade/_client.py">extract</a>(\*\*<a href="src/landingai_ade/types/client_extract_params.py">params</a>) -> <a href="./src/landingai_ade/types/extract_response.py">ExtractResponse</a></code>
- <code title="post /v1/ade/extract/build-schema">client.<a href="./src/landingai_ade/_client.py">extract_build_schema</a>(\*\*<a href="src/landingai_ade/types/client_extract_build_schema_params.py">params</a>) -> <a href="./src/landingai_ade/types/extract_build_schema_response.py">ExtractBuildSchemaResponse</a></code>
- <code title="post /v1/ade/parse">client.<a href="./src/landingai_ade/_client.py">parse</a>(\*\*<a href="src/landingai_ade/types/client_parse_params.py">params</a>) -> <a href="./src/landingai_ade/types/parse_response.py">ParseResponse</a></code>
- <code title="post /v1/ade/section">client.<a href="./src/landingai_ade/_client.py">section</a>(\*\*<a href="src/landingai_ade/types/client_section_params.py">params</a>) -> <a href="./src/landingai_ade/types/section_response.py">SectionResponse</a></code>
- <code title="post /v1/ade/split">client.<a href="./src/landingai_ade/_client.py">split</a>(\*\*<a href="src/landingai_ade/types/client_split_params.py">params</a>) -> <a href="./src/landingai_ade/types/split_response.py">SplitResponse</a></code>

# ParseJobs

Types:

```python
from landingai_ade.types import ParseJobCreateResponse, ParseJobListResponse, ParseJobGetResponse
```

Methods:

- <code title="post /v1/ade/parse/jobs">client.parse_jobs.<a href="./src/landingai_ade/resources/parse_jobs.py">create</a>(\*\*<a href="src/landingai_ade/types/parse_job_create_params.py">params</a>) -> <a href="./src/landingai_ade/types/parse_job_create_response.py">ParseJobCreateResponse</a></code>
- <code title="get /v1/ade/parse/jobs">client.parse_jobs.<a href="./src/landingai_ade/resources/parse_jobs.py">list</a>(\*\*<a href="src/landingai_ade/types/parse_job_list_params.py">params</a>) -> <a href="./src/landingai_ade/types/parse_job_list_response.py">ParseJobListResponse</a></code>
- <code title="get /v1/ade/parse/jobs/{job_id}">client.parse_jobs.<a href="./src/landingai_ade/resources/parse_jobs.py">get</a>(job_id) -> <a href="./src/landingai_ade/types/parse_job_get_response.py">ParseJobGetResponse</a></code>

# ExtractJobs

Types:

```python
from landingai_ade.types import (
    ExtractJobCreateResponse,
    ExtractJobListResponse,
    ExtractJobGetResponse,
)
```

Methods:

- <code title="post /v1/ade/extract/jobs">client.extract_jobs.<a href="./src/landingai_ade/resources/extract_jobs.py">create</a>(\*\*<a href="src/landingai_ade/types/extract_job_create_params.py">params</a>) -> <a href="./src/landingai_ade/types/extract_job_create_response.py">ExtractJobCreateResponse</a></code>
- <code title="get /v1/ade/extract/jobs">client.extract_jobs.<a href="./src/landingai_ade/resources/extract_jobs.py">list</a>(\*\*<a href="src/landingai_ade/types/extract_job_list_params.py">params</a>) -> <a href="./src/landingai_ade/types/extract_job_list_response.py">ExtractJobListResponse</a></code>
- <code title="get /v1/ade/extract/jobs/{job_id}">client.extract_jobs.<a href="./src/landingai_ade/resources/extract_jobs.py">get</a>(job_id) -> <a href="./src/landingai_ade/types/extract_job_get_response.py">ExtractJobGetResponse</a></code>

# V2

The `client.v2` sub-client targets LandingAI's next-generation ADE gateway, which lives on its own host (`api.ade.[env].landing.ai`) rather than the V1 host (`api.va.[env].landing.ai`). It is **additive**: `client.v2.*` is a separate surface from the top-level `client.*` (V1) methods documented above, and using it does not change any V1 behavior. See the [README](README.md#environments) for environment selection and usage examples.

`client.v2.parse_jobs`, `client.v2.extract_jobs` and `client.v2.recipes_jobs` all return a single, unified <a href="./src/landingai_ade/types/v2/job.py">`Job`</a> shape, even though the job responses of the three routes differ -- `Job.raw` retains the full original job response as an escape hatch for any field not surfaced on the typed model.

Types:

```python
from landingai_ade.types.v2 import (
    Job,
    JobError,
    JobStatus,
    V2BuildSchemaBilling,
    V2BuildSchemaMetadata,
    V2BuildSchemaResponse,
    V2BuildSchemaWarning,
    V2ExtractBilling,
    V2ExtractMetadata,
    V2ExtractResult,
    V2GroundBilling,
    V2GroundMetadata,
    V2GroundResult,
    V2ParseBilling,
    V2ParseBox,
    V2ParseElement,
    V2ParseGrounding,
    V2ParseGroundingElement,
    V2ParseGroundingEntry,
    V2ParseGroundingPage,
    V2ParseMetadata,
    V2ParseNodeGrounding,
    V2ParsePage,
    V2ParseRange,
    V2ParseResponse,
    V2ParseStructure,
    V2RecipeBox,
    V2RecipeCheckResult,
    V2RecipeHighlightColumn,
    V2RecipeHighlightFigure,
    V2RecipeHighlightList,
    V2RecipeHighlights,
    V2RecipeHighlightTable,
    V2RecipeHighlightValue,
    V2RecipeInfo,
    V2RecipeReviewItem,
    V2RecipeRunMetadata,
    V2RecipeRunResult,
    V2RecipeSource,
)
```

- <code><a href="./src/landingai_ade/types/v2/job.py">Job</a></code> -- unified job shape: `job_id`, `status` (<code><a href="./src/landingai_ade/types/v2/job.py">JobStatus</a></code>: `pending` / `processing` / `completed` / `failed` / `cancelled`), `created_at`, `completed_at`, `progress`, `result` (a `V2ParseResponse` for parse jobs, a `V2ExtractResult` for extract jobs, a `V2RecipeRunResult` for recipe jobs, a `V2BuildSchemaResponse` for build-schema jobs, or `None` until completion), `pending_reason` (why a `processing` extract job is waiting -- `rate_limited` while it is queued behind your plan's rate limit -- or `None` when it is not waiting), `error` (<code><a href="./src/landingai_ade/types/v2/job.py">JobError</a></code>), `metadata` (the result's metadata receipt as a `dict`, populated top-level only when `output_save_url` was set and the result was delivered to `output_url` instead of inline; `None` otherwise, since inline jobs carry it on `result.metadata`), `raw` (the full original job response as a `dict`), and the `.is_terminal` property.
- <code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseResponse</a></code> -- `markdown`, `structure`, `grounding`, `metadata` (<code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseMetadata</a></code>, which nests <code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseBilling</a></code> and carries `output_markdown_chars`, `range_units`, `openapi_spec`, `filename` (the document's name, or `None` when it has none), and `org_id`). `structure` is a typed <code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseStructure</a></code> tree (`document` → <code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParsePage</a></code> (a `page`, or for a spreadsheet a `sheet` whose `id` is the sheet name) → <code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseElement</a></code>); each node below the root carries its spatial data inline in a <code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseNodeGrounding</a></code> (`page`, <code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseRange</a></code>, <code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseBox</a></code>, normalized page coordinates, and an optional `confidence` in `[0, 1]` that is present only on word-granularity `atomic_grounding` segments (`dpt-3-verity`), where it is the lowest per-character OCR confidence in the word, and that is `None` on node-level grounding and on line-granularity models (`dpt-3-pro`)), and leaf elements additionally carry an `atomic_grounding` list. For spreadsheet content, `grounding.page` and `grounding.box` are `None` and `grounding.address` carries the Excel-style reference (`Sales!C5`), which is stable across re-parses. On models that classify elements, an element's `attributes` holds the classifier answers (such as `field_class` on a `field`) with their confidence. With `options.inline_markdown`, each node also carries its `markdown` slice. The legacy top-level `grounding` tree (<code><a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseGrounding</a></code> → `V2ParseGroundingPage` → `V2ParseGroundingElement` → `V2ParseGroundingEntry`) is retained for older responses. Element `type`/page `status` are permissive strings and unknown keys are retained.
- <code><a href="./src/landingai_ade/types/v2/extract_response.py">V2ExtractResult</a></code> -- `extraction`, `extraction_metadata`, `markdown`, `output_ref`, `schema_violation_error` (set when `strict=False` and the schema had unextractable fields), `warnings`, and `metadata` (<code><a href="./src/landingai_ade/types/v2/extract_response.py">V2ExtractMetadata</a></code>, which carries `model_version`, `input_markdown_chars`, `output_extraction_chars`, `range_units`, `openapi_spec`, `filename` (the input markdown's name; `None` under zero data retention), `org_id`, and nests <code><a href="./src/landingai_ade/types/v2/extract_response.py">V2ExtractBilling</a></code>).
- <code><a href="./src/landingai_ade/types/v2/build_schema_response.py">V2BuildSchemaResponse</a></code> -- `extraction_schema` (the generated JSON Schema serialized as a string) and `metadata` (<code><a href="./src/landingai_ade/types/v2/build_schema_response.py">V2BuildSchemaMetadata</a></code>: `job_id`, `duration_ms`, `openapi_spec`, `filename`/`org_id`/`version` (retained for compatibility), a `warnings` list of <code><a href="./src/landingai_ade/types/v2/build_schema_response.py">V2BuildSchemaWarning</a></code> (`code`, `msg`), and nested <code><a href="./src/landingai_ade/types/v2/build_schema_response.py">V2BuildSchemaBilling</a></code>).
- <code><a href="./src/landingai_ade/types/v2/ground_response.py">V2GroundResult</a></code> -- `grounding` (a tree mirroring the input `extraction_metadata`, each `{value, ranges}` leaf replaced by the list of `structure` blocks its ranges overlap) and `metadata` (<code><a href="./src/landingai_ade/types/v2/ground_response.py">V2GroundMetadata</a></code>: `job_id`, `duration_ms`, `openapi_spec`, `filename` (always `None`, since ground takes no document), `org_id`, and nested <code><a href="./src/landingai_ade/types/v2/ground_response.py">V2GroundBilling</a></code>).
- <code><a href="./src/landingai_ade/types/v2/recipe_response.py">V2RecipeRunResult</a></code> -- the result of a completed recipe job: `status` (`success`: use the output; `needs_attention`: no check failed, but `review` lists what a person must look at; `checks_failed`: a check failed or could not decide, so do not rely on the fields it names), `output` (a `dict` valid against the recipe's `schema.json`), `review` (a list of <code><a href="./src/landingai_ade/types/v2/recipe_response.py">V2RecipeReviewItem</a></code>: `reason`, `field` as a JSON pointer into `output`, `sources`), `checks` (a list of <code><a href="./src/landingai_ade/types/v2/recipe_response.py">V2RecipeCheckResult</a></code>: `name`, `passed`, `result` (`passed` / `failed` / `undetermined`), `by` (`code` / `agent`), `reason`, `problems`, `sources`), `highlights` (<code><a href="./src/landingai_ade/types/v2/recipe_response.py">V2RecipeHighlights</a></code>: `headline`, `figures`, `tables`, `watch`; `None` when the recipe has none), and `metadata` (<code><a href="./src/landingai_ade/types/v2/recipe_response.py">V2RecipeRunMetadata</a></code>: `run_id`, `version`, `documents`, `pages`, `duration_ms`, `openapi_spec`, `recipe` (<code><a href="./src/landingai_ade/types/v2/recipe_response.py">V2RecipeInfo</a></code>: `name`, `digest`), and your `reference`). Each source is a <code><a href="./src/landingai_ade/types/v2/recipe_response.py">V2RecipeSource</a></code> (`document`, 1-based `page` or `None` for the whole file, and an optional <code><a href="./src/landingai_ade/types/v2/recipe_response.py">V2RecipeBox</a></code> region). Every field the API may omit is `None` when absent.

Methods:

- <code title="post /v2/parse">client.v2.<a href="./src/landingai_ade/resources/v2/v2.py">parse</a>(\*, document=..., document_url=..., model=..., options=..., password=..., save_to=...) -> <a href="./src/landingai_ade/types/v2/parse_response.py">V2ParseResponse</a></code>

  Synchronous parse. Provide exactly one of `document` (file) or `document_url`. Returns a `V2ParseResponse` on both full success (HTTP 200) and partial success (HTTP 206, where `result.metadata.failed_pages` lists unparsed pages). Raises `V2SyncTimeoutError` (from `landingai_ade.lib.v2_errors`) on a 504; use `parse_jobs` for long-running documents.

  `password` unlocks an encrypted PDF. It is sent as `options.password` and only there (an explicit `options["password"]` wins over the kwarg); the server decrypts the document once at the start of processing and does not retain the password with the result. PDFs only -- the server answers 422 with a documented `code`: `password_unsupported_content_type` for a password supplied alongside an image or an Office document, `encrypted_pdf_wrong_password` for a wrong password, and `encrypted_pdf_password_required` for a locked PDF sent without one. `parse_jobs.create` takes the same `password` with the same semantics.

- <code title="post /v2/parse/jobs">client.v2.parse_jobs.<a href="./src/landingai_ade/resources/v2/parse.py">create</a>(\*, document=..., document_url=..., model=..., options=..., password=..., output_save_url=..., service_tier=...) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>
- <code title="get /v2/parse/jobs/{job_id}">client.v2.parse_jobs.<a href="./src/landingai_ade/resources/v2/parse.py">get</a>(job_id) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>
- <code title="get /v2/parse/jobs">client.v2.parse_jobs.<a href="./src/landingai_ade/resources/v2/parse.py">list</a>(\*, page=..., page_size=..., status=...) -> JobList[<a href="./src/landingai_ade/types/v2/job.py">Job</a>]</code>
- <code>client.v2.parse_jobs.<a href="./src/landingai_ade/resources/v2/parse.py">wait</a>(job_id, \*, timeout=600, poll_interval=None, raise_on_failure=False) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>

  Blocks, polling `.get(job_id)` with exponential backoff, until the job reaches a terminal status. Raises `JobWaitTimeoutError` if `timeout` seconds elapse first, and `JobFailedError` if `raise_on_failure=True` and the terminal job carries an `error` (not simply every `failed`/`cancelled` status).

- <code title="post /v2/extract">client.v2.<a href="./src/landingai_ade/resources/v2/v2.py">extract</a>(\*, schema, markdown=..., markdown_url=..., model=..., strict=..., grounding=..., save_to=...) -> <a href="./src/landingai_ade/types/v2/extract_response.py">V2ExtractResult</a></code>

  Synchronous extract. `schema` accepts a pydantic `BaseModel` subclass, a `dict`, or a JSON-encoded string -- all are coerced to a JSON Schema object. Provide exactly one of `markdown` or `markdown_url`. `strict=True` rejects schemas with unsupported fields (HTTP 422) instead of silently pruning them. `grounding=False` skips the grounding stage, so every `extraction_metadata` leaf comes back with `ranges: None` and the request finishes faster -- Preview, and with grounding off the `extraction` itself can differ slightly from a grounded run (empty leaves are not nulled, all-empty array rows are not dropped). Both are sent inside the same nested `options` object and `extract_jobs.create` takes them with the same semantics. Raises `V2SyncTimeoutError` on a 504; use `extract_jobs` for long-running documents.

- <code title="post /v2/extract/jobs">client.v2.extract_jobs.<a href="./src/landingai_ade/resources/v2/extract.py">create</a>(\*, schema, markdown=..., markdown_url=..., model=..., strict=..., grounding=..., output_save_url=..., service_tier=...) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>
- <code title="get /v2/extract/jobs/{job_id}">client.v2.extract_jobs.<a href="./src/landingai_ade/resources/v2/extract.py">get</a>(job_id) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>
- <code title="get /v2/extract/jobs">client.v2.extract_jobs.<a href="./src/landingai_ade/resources/v2/extract.py">list</a>(\*, page=..., page_size=..., status=...) -> JobList[<a href="./src/landingai_ade/types/v2/job.py">Job</a>]</code>
- <code>client.v2.extract_jobs.<a href="./src/landingai_ade/resources/v2/extract.py">wait</a>(job_id, \*, timeout=600, poll_interval=None, raise_on_failure=False) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>

  Same polling/timeout semantics as `parse_jobs.wait`. `/v2/extract/jobs` documents a `cancelled` status on the **list** route only; the single-job GET that `wait` polls declares `pending`/`processing`/`completed`/`failed`, so `raise_on_failure` only ever triggers on `failed`. A `cancelled` job in a `list` result still normalizes to `JobStatus.CANCELLED` and is terminal.

- <code title="post /v2/ground">client.v2.<a href="./src/landingai_ade/resources/v2/v2.py">ground</a>(\*, extraction_metadata, structure) -> <a href="./src/landingai_ade/types/v2/ground_response.py">V2GroundResult</a></code>

  Synchronous ground. Maps each extracted field back to the `structure` blocks it was quoted from by overlapping `extraction_metadata` ranges against every block's inline `grounding.range`. Both `extraction_metadata` (e.g. `client.v2.extract(...).extraction_metadata`) and `structure` (e.g. `client.v2.parse(...).structure`) accept a `dict` or a pydantic model. Block ids resolve only against the `structure` supplied here, so pass the parse result the extraction actually came from. `/v2/ground` is synchronous-only (no async jobs route).

- <code title="post /v2/recipes/jobs">client.v2.recipes_jobs.<a href="./src/landingai_ade/resources/v2/recipes.py">create</a>(\*, recipe, documents=..., reference=..., version=...) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>
- <code title="get /v2/recipes/jobs/{job_id}">client.v2.recipes_jobs.<a href="./src/landingai_ade/resources/v2/recipes.py">get</a>(job_id) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>
- <code title="get /v2/recipes/jobs">client.v2.recipes_jobs.<a href="./src/landingai_ade/resources/v2/recipes.py">list</a>(\*, page=..., page_size=..., status=...) -> JobList[<a href="./src/landingai_ade/types/v2/job.py">Job</a>]</code>
- <code>client.v2.recipes_jobs.<a href="./src/landingai_ade/resources/v2/recipes.py">wait</a>(job_id, \*, timeout=600, poll_interval=None, raise_on_failure=False) -> <a href="./src/landingai_ade/types/v2/job.py">Job</a></code>

  Runs a recipe on the documents of one case. Recipes are async-only: there is no synchronous `client.v2` recipe call. `recipe` is the recipe folder as a zip (`SKILL.md`, `schema.json`, and optional `code/`, `data/`, `checks/`, `highlights/` and `records.schema.json`); `documents` is the case's files, one entry per file (a single file may be passed on its own; a tuple is always one file, so pass several documents as a list). Pass a `Path`, `bytes`, a file object, or a `(filename, content)` tuple to upload a file -- a plain `str` is sent as inline content, not read as a path. Any file input sends the request as `multipart/form-data`; when every value is a string it is sent as JSON. `reference` (up to 128 characters) comes back as `result.metadata.reference`; `version` selects the runtime version (default `recipe-run-latest`). A completed job's `result` is a `V2RecipeRunResult`. `wait` has the same polling/timeout semantics as `parse_jobs.wait`; the `list` route can also report `cancelled` jobs, which normalize to `JobStatus.CANCELLED`.

Notes:

- `parse_jobs.list` and `extract_jobs.list` both return a `JobList` (a `list[Job]` subclass) carrying pagination metadata: `.has_more`, `.org_id`, `.page`, `.page_size`. The `page_size=` keyword is sent on the wire as the `pageSize` query parameter (the spec renamed it, matching the V1 list routes); the keyword and the response envelope's `page_size` field are unchanged.
- `recipes_jobs.list` returns the same `JobList`, and its `page_size=` keyword is likewise sent as the `pageSize` query parameter.
- `strict=` and `grounding=` on extract are hand-written top-level shorthands: the spec declares both inside the nested `options` object, which `client.v2.extract` does not surface. They fold into one `options` and `ade-typescript` exposes the same two with the same semantics. Omitting one — or passing `None` — leaves its key out, so the server default applies (`strict` false, `grounding` true). An `options` supplied through `extra_body` replaces the assembled one outright rather than merging into it, since `extra_body` merges at the top level only.
- All `client.v2.*` methods accept the usual `extra_headers`, `extra_query`, `extra_body`, and `timeout` overrides; sync methods additionally accept `save_to` (parse/extract only, not the job-creation methods) to write the response to disk, mirroring V1's `save_to`.
