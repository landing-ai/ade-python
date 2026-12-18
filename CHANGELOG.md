# Changelog

## 2.0.0 (2026-12-17)

Full Changelog: [v1.18.1...v2.0.0](https://github.com/landing-ai/ade-python/compare/v1.18.1...v2.0.0)

### Features

* use httpx2 as the HTTP client and remove the aiohttp backend
* **v2:** add async recipes jobs client and v2 metadata fields

### Bug Fixes

* keep `DefaultAioHttpClient` as a deprecated alias of `DefaultAsyncHttpxClient`
* **v2:** treat a single tuple passed as recipes `documents` as one file
* **models:** serialize an aliased field once and accept its field name
* send split_class and classes as JSON-string form fields

### Chores

* move from Rye to uv

### Documentation

* update the contributing guide and API reference

### Build System

* **deps:** update dependencies with known vulnerabilities
* drop support for Python 3.9 and 3.10, which reached end of life
* publish to PyPI with trusted publishing and signed attestations

## 1.18.1 (2026-09-17)

Full Changelog: [v1.18.0...v1.18.1](https://github.com/landing-ai/ade-python/compare/v1.18.0...v1.18.1)

### Features

* **v2:** expose extract grounding as a top-level keyword (#168) ([ac4dbbf](https://github.com/landing-ai/ade-python/commit/ac4dbbf503c1a826d432f01ca775783ece777470))

### Chores

* **spec-sync:** update V1 spec snapshot + regenerated reference models (#162) ([6f9a5fa](https://github.com/landing-ai/ade-python/commit/6f9a5fa83b25a305c5872b4d422d041961c8c7bf))

### Other Changes

* spec-sync(v2): document extract options.grounding (unwired, use extra_body) (#167) ([9b6d7f3](https://github.com/landing-ai/ade-python/commit/9b6d7f3245163e2af29f6eb6906597d50757bc00))
* spec-sync(v2): remove unwired extract options.grounding flag from spec (#166) ([c4e0c1d](https://github.com/landing-ai/ade-python/commit/c4e0c1d044af1fee31eb3af6e6cc200aefbeb681))
* spec-sync(v2): send job list page_size as pageSize query param (#165) ([af20008](https://github.com/landing-ai/ade-python/commit/af20008df8b5c3b0ad563fd1f58e32293f23b688))

## 1.18.0 (2026-09-11)

Full Changelog: [v1.17.1...v1.18.0](https://github.com/landing-ai/ade-python/compare/v1.17.1...v1.18.0)

### Bug Fixes

* **v2:** pin the parse password precedence rule and reject a non-object options (#160) ([af899a6](https://github.com/landing-ai/ade-python/commit/af899a6bb12cd5dd55f72a633c3d3dd162d1e5ce))
* **v2:** keep the parse password out of debug logs and consistent on the wire (#157) ([6cfb1cf](https://github.com/landing-ai/ade-python/commit/6cfb1cf53a2ddfa173bcb0fa212b4ca0725af402))
* **spec-sync:** scope V2 wiring to /v2 routes, gate wired paths, pin opus-5 (#155) ([c64e667](https://github.com/landing-ai/ade-python/commit/c64e667ee398c212cdebdab69e538f6587f110fa))
* redact binary payloads in debug request logging (#154) ([fe129b0](https://github.com/landing-ai/ade-python/commit/fe129b0ceccab0cd87accbdb592f593f2e8a9907))

### Documentation

* **spec-sync:** scope the wiring prompt to request fields, record the aliases (#161) ([d493727](https://github.com/landing-ai/ade-python/commit/d493727037ebfdd10d5da1ce68769e8a2d6c7d9d))

### Other Changes

* spec-sync(v2): support encrypted-pdf password option in parse and parse_jobs (#156) ([fdfde6a](https://github.com/landing-ai/ade-python/commit/fdfde6ad852f58a75a887be578da315b392ef935))

## 1.17.1 (2026-08-28)

Full Changelog: [v1.17.0...v1.17.1](https://github.com/landing-ai/ade-python/compare/v1.17.0...v1.17.1)

### Other Changes

* spec-sync(v2): parse: rename dpt-3-fast to dpt-3-verity, narrow confidence scope (#151) ([87e5349](https://github.com/landing-ai/ade-python/commit/87e5349a5c14815b8d76aa30b0c63bc584cd9068))
* spec-sync(v2): parse2 endpoints and 2-decimal confidence rounding (#149) ([70f2cb3](https://github.com/landing-ai/ade-python/commit/70f2cb334558c893c64042c71c408a85c93849ba))

## 1.17.0 (2026-08-21)

Full Changelog: [v1.16.0...v1.17.0](https://github.com/landing-ai/ade-python/compare/v1.16.0...v1.17.0)

### Features

* add V2 production e2e to the release gate (#143) ([b082920](https://github.com/landing-ai/ade-python/commit/b08292088aa3a5e782589a50e518c8635a8ed32f))
* add V1 production e2e tests and release gate (#142) ([bda1f1d](https://github.com/landing-ai/ade-python/commit/bda1f1de3e63eaa205a46207765f9763091b815e))
* **spec-sync:** concise PR overview, generated title, skip specs in Copilot review (#141) ([a6e9739](https://github.com/landing-ai/ade-python/commit/a6e97396faf2f49a934d25aa1489b8d799c0acf9))

### Chores

* **spec-sync:** update V2 spec snapshot + regenerated reference models (#140) ([fd4d9ba](https://github.com/landing-ai/ade-python/commit/fd4d9ba34c2104321f3397940828a7ff205e411e))

### Other Changes

* spec-sync(v2): parse: propagate confidence to all node grounding levels (#147) ([3e5a56a](https://github.com/landing-ai/ade-python/commit/3e5a56a82ceb7be169db6f62a0b1d321ba349f12))
* spec-sync(v2): parse: add confidence to word-level atomic grounding (#145) ([ce4ace0](https://github.com/landing-ai/ade-python/commit/ce4ace052366a9b3c30c661313d5aedcec880a60))

## 1.16.0 (2026-08-04)

Full Changelog: [v1.15.0...v1.16.0](https://github.com/landing-ai/ade-python/compare/v1.15.0...v1.16.0)

### Features

* send structured User-Agent and X-Source: sdk on every request (#133) ([1d2af8c](https://github.com/landing-ai/ade-python/commit/1d2af8c6c7b09eb313858ed41eabb155cf0be8dc))

### Bug Fixes

* **spec-sync:** disable adaptive thinking so the LLM PR summary lands (#139) ([f16b868](https://github.com/landing-ai/ade-python/commit/f16b86877c07912933567e492cf6f3cc6bfa84f6))
* **spec-sync:** update PR body via REST so the LLM summary lands (#132) ([1610a2d](https://github.com/landing-ai/ade-python/commit/1610a2d78b047842f2e9d912387e0e92e60f942a))

### Chores

* hide the V2 build-schema surface from the SDK (#135) ([163ca74](https://github.com/landing-ai/ade-python/commit/163ca74b97516220d3d861389667e17b87c72038))

### Other Changes

* spec-sync: track V2 spec drift (#138) ([a3201e6](https://github.com/landing-ai/ade-python/commit/a3201e66253faf87d154de72f37bee43c8e8a201))
* spec-sync: track V2 spec drift (#129) ([f7fe8c4](https://github.com/landing-ai/ade-python/commit/f7fe8c43248e797e9a6fe8ed2866d07c1196abac))

## 1.15.0 (2026-07-22)

Full Changelog: [v1.14.0...v1.15.0](https://github.com/landing-ai/ade-python/compare/v1.14.0...v1.15.0)

### Features

* **v2:** wire client.v2.ground + extract output_save_url from spec drift (#122) ([342870f](https://github.com/landing-ai/ade-python/commit/342870f27d8f68b2396ea3249c8c5469430aa77d))
* **spec-sync:** read specs from S3 instead of live staging (#120) ([96c5962](https://github.com/landing-ai/ade-python/commit/96c5962564f531b727240dc00c15dffb558e3dbf))
* **spec-sync:** Phase 2 lifecycle notifications (gates, merge, aging) (#119) ([546dd88](https://github.com/landing-ai/ade-python/commit/546dd8885f8c732c5537d285bcd5db869b475a75))
* **spec-sync:** notify Slack on drift PRs and failures (#118) ([139360f](https://github.com/landing-ai/ade-python/commit/139360fecbccbc1d474586f336c796190e14dc92))

### Documentation

* add Copilot code-review instructions for spec-sync PRs (#123) ([820a1dc](https://github.com/landing-ai/ade-python/commit/820a1dc8a03db9d90b9a50ed8e206a13cadbe102))
* **spec-sync:** drop staging-booking remediation from failure alerts (#121) ([b162191](https://github.com/landing-ai/ade-python/commit/b1621916f3ad5a8e85a454e49d418826ad758772))

## 1.14.0 (2026-07-17)

Full Changelog: [v1.13.0...v1.14.0](https://github.com/landing-ai/ade-python/compare/v1.13.0...v1.14.0)

### Documentation

* correct the JobList fields and trim the Environments section (#113) ([54a8fb8](https://github.com/landing-ai/ade-python/commit/54a8fb8d19e653e7f059c26e2c78bdf396074a62))

### Styles

* make main format-clean under ./scripts/format (#116) ([d5295c2](https://github.com/landing-ai/ade-python/commit/d5295c271912cfc6b006e9d9e8f418f9e85d976b))

### Other Changes

* spec-sync: track V2 spec drift (#115) ([a10fa61](https://github.com/landing-ai/ade-python/commit/a10fa617ff82df11bde9110229df8657d617ab17))

## 1.13.0 (2026-07-14)

Full Changelog: [v1.12.0...v1.13.0](https://github.com/landing-ai/ade-python/compare/v1.12.0...v1.13.0)

### Features

* **spec-sync:** extend the pipeline to the V2 spec (detection + dormant AI-wiring) (#110) ([95dd137](https://github.com/landing-ai/ade-python/commit/95dd1373a864a204ff5b291e4bc3453264d64643))
* **v2:** type the parse ParseResponse structure & grounding trees (#108) ([9b1ddca](https://github.com/landing-ai/ade-python/commit/9b1ddca60765742bc2b8c84e9fb37afab10748ad))
* **v2:** align client.v2 with updated ADE spec (service_tier, billing) (#106) ([608860a](https://github.com/landing-ai/ade-python/commit/608860afd8f05db1f0409b6f3b6ed784a991d528))
* V2 parse & extract SDK support (client.v2) (#105) ([50682fe](https://github.com/landing-ai/ade-python/commit/50682fe99fbb3c2e276b06d95d0346982f773a66))
* spec-sync pipeline (Problem 3) (#99) ([650f0b7](https://github.com/landing-ai/ade-python/commit/650f0b7fda42867491ee2e1f2b1c1cc23d371ee5))
* smart save_to with full path support and bug fix (#85) ([7576d1f](https://github.com/landing-ai/ade-python/commit/7576d1f80c20744c0dbbb81ebf1b5f72323c3ec2))

### Bug Fixes

* **v2:** drop stale extract params & fix README drift from aide spec (#111) ([b4d102a](https://github.com/landing-ai/ade-python/commit/b4d102aa45df9e69595e49463974bd5d69bdb46a))
* **v2:** utf-8 save encoding + require exactly one extract markdown source (#107) ([3a9c32c](https://github.com/landing-ai/ade-python/commit/3a9c32c604bf22ce6360b1a036de41d2da608100))

### Chores

* remove Stainless-generated file headers (#101) ([ab717d5](https://github.com/landing-ai/ade-python/commit/ab717d5585871cb6a7602565313764b299aa9929))
* take over release automation and remove Stainless dependencies (#100) ([c502fa8](https://github.com/landing-ai/ade-python/commit/c502fa8105fd1f8d1a9c5a81c6c420f60c5212ae))

### Documentation

* rewrite README to lead with the v2 API (#112) ([6a4f0e7](https://github.com/landing-ai/ade-python/commit/6a4f0e71b4de4dd429b5a97dce61777adf0fcad7))
* use theme-aware logo in README (#89) ([2f49d2a](https://github.com/landing-ai/ade-python/commit/2f49d2ab0395fabdfdb6e8b25f3fceb270efb933))

### Other Changes

* spec-sync: track V1 spec drift (#104) ([744b922](https://github.com/landing-ai/ade-python/commit/744b922cd0fbc342adf1642b8f525c86392752c8))

## 1.12.0 (2026-04-23)

Full Changelog: [v1.11.1...v1.12.0](https://github.com/landing-ai/ade-python/compare/v1.11.1...v1.12.0)

### Features

* **api:** api update ([60b523d](https://github.com/landing-ai/ade-python/commit/60b523dc0ea0bd8d4ad05966e056a8af4257bf67))
* **api:** classify api ([560a18a](https://github.com/landing-ai/ade-python/commit/560a18a8373aa15bd465b123513227dbfe695e78))
* **api:** section api ([d7216ef](https://github.com/landing-ai/ade-python/commit/d7216ef4b4a69674c2acd4b14642810ee50e430c))


### Chores

* **internal:** more robust bootstrap script ([65dba33](https://github.com/landing-ai/ade-python/commit/65dba33561c5504bdc987eaeaae98d2818596b6d))

## 1.11.1 (2026-04-22)

Full Changelog: [v1.11.0...v1.11.1](https://github.com/landing-ai/ade-python/compare/v1.11.0...v1.11.1)

### Performance Improvements

* **client:** optimize file structure copying in multipart requests ([e78f8c0](https://github.com/landing-ai/ade-python/commit/e78f8c0604a7d59671998f02b7bb1832d8c09aa3))

## 1.11.0 (2026-04-13)

Full Changelog: [v1.10.0...v1.11.0](https://github.com/landing-ai/ade-python/compare/v1.10.0...v1.11.0)

### Features

* **api:** extract build ([8eae5bb](https://github.com/landing-ai/ade-python/commit/8eae5bb1e4683d4c2899cfc611cca008df932f58))
* **api:** extract-build-schema ([b837252](https://github.com/landing-ai/ade-python/commit/b83725290313a519b28802e4c898673199c1e67d))


### Bug Fixes

* **client:** preserve hardcoded query params when merging with user params ([ce8fbb0](https://github.com/landing-ai/ade-python/commit/ce8fbb05283ef06ed237dc0df00d4db74436b80a))
* ensure file data are only sent as 1 parameter ([5917bd2](https://github.com/landing-ai/ade-python/commit/5917bd22142ee3749fe919004b758d44d4e68028))

## 1.10.0 (2026-04-06)

Full Changelog: [v1.9.0...v1.10.0](https://github.com/landing-ai/ade-python/compare/v1.9.0...v1.10.0)

### Features

* **api:** api update ([8213dc8](https://github.com/landing-ai/ade-python/commit/8213dc8f0e8ffa6dc029c10303a95bd93b0eedde))
* **api:** custom prompts transformations ([5eeee63](https://github.com/landing-ai/ade-python/commit/5eeee63e9242dfe9e6b4eb30d884283b9ba49519))

## 1.9.0 (2026-03-27)

Full Changelog: [v1.8.0...v1.9.0](https://github.com/landing-ai/ade-python/compare/v1.8.0...v1.9.0)

### Features

* **api:** api update ([4e56dbe](https://github.com/landing-ai/ade-python/commit/4e56dbe891996bb7eae995661c8bec222d3acde9))
* **internal:** implement indices array format for query and form serialization ([7e9d4b5](https://github.com/landing-ai/ade-python/commit/7e9d4b55e3192c25ea9a6fac9d97c5747eacf924))


### Bug Fixes

* **deps:** bump minimum typing-extensions version ([488efba](https://github.com/landing-ai/ade-python/commit/488efba5a0a5421dc5abf066d89cbb89a982e7ad))
* **pydantic:** do not pass `by_alias` unless set ([70493bc](https://github.com/landing-ai/ade-python/commit/70493bc187298ffaf701313264520aaacc6f14ee))
* sanitize endpoint path params ([b8c5167](https://github.com/landing-ai/ade-python/commit/b8c51676fd545355fd21990209f86310845a2698))
* update README formatting and heading style ([#82](https://github.com/landing-ai/ade-python/issues/82)) ([a38a40f](https://github.com/landing-ai/ade-python/commit/a38a40f94af60f0a1c86dc23cc92b51a79d98755))


### Chores

* **ci:** skip lint on metadata-only changes ([64c3d61](https://github.com/landing-ai/ade-python/commit/64c3d615ef6d348f00b8491c33bef07bc7e0920e))
* **internal:** tweak CI branches ([218f4e1](https://github.com/landing-ai/ade-python/commit/218f4e1a74b35a8fabb7e5b682d4b6c779709d25))
* **internal:** update gitignore ([bab03c1](https://github.com/landing-ai/ade-python/commit/bab03c1c2b75e2f932180b4fb5100460cb9447a4))

## 1.8.0 (2026-03-13)

Full Changelog: [v1.7.0...v1.8.0](https://github.com/landing-ai/ade-python/compare/v1.7.0...v1.8.0)

### Features

* **api:** api update ([09ed973](https://github.com/landing-ai/ade-python/commit/09ed973240c06999be65b9c7707762ff6488dbad))
* **api:** api update ([2b2a9ea](https://github.com/landing-ai/ade-python/commit/2b2a9ea038e542f40c79ba9b78b577319cdf7939))

## 1.7.0 (2026-03-11)

Full Changelog: [v1.6.0...v1.7.0](https://github.com/landing-ai/ade-python/compare/v1.6.0...v1.7.0)

### Features

* **api:** improve multipart openapispec ([723607d](https://github.com/landing-ai/ade-python/commit/723607d7f51a010d14e8b0731966979d371cb47d))
* **api:** manual updates ([02260ff](https://github.com/landing-ai/ade-python/commit/02260ffaa8850d1fb2e07d24aa331fbb7f01c09b))


### Chores

* **ci:** skip uploading artifacts on stainless-internal branches ([e8dee5c](https://github.com/landing-ai/ade-python/commit/e8dee5cfec5d6a28ad31c1b21f2e7ac362bc141b))
* format all `api.md` files ([4a5078a](https://github.com/landing-ai/ade-python/commit/4a5078a768cb4935e4d2569289f54cb842042f23))
* **internal:** add request options to SSE classes ([b6f1448](https://github.com/landing-ai/ade-python/commit/b6f14489d7ca204ecf3edcf80b2a303bc23a7e3f))
* **internal:** make `test_proxy_environment_variables` more resilient ([1c0ef15](https://github.com/landing-ai/ade-python/commit/1c0ef1525ad49e5dc95d371f764aee091492e48b))
* **internal:** make `test_proxy_environment_variables` more resilient to env ([352408c](https://github.com/landing-ai/ade-python/commit/352408c59e03a5c6f3c62eea061b42b48caad654))
* **internal:** remove mock server code ([69eb4f3](https://github.com/landing-ai/ade-python/commit/69eb4f30b5b918a58d51dfff5bd7a434d209dc60))
* update mock server docs ([e85a0f3](https://github.com/landing-ai/ade-python/commit/e85a0f3ba32ae60730ab9bf4c2bff18d4f68233a))
* update placeholder string ([fcf3eac](https://github.com/landing-ai/ade-python/commit/fcf3eac538e1a91aa40815d50dfc415ce9966382))

## 1.6.0 (2026-02-13)

Full Changelog: [v1.5.0...v1.6.0](https://github.com/landing-ai/ade-python/compare/v1.5.0...v1.6.0)

### Features

* **api:** api update ([e685bd4](https://github.com/landing-ai/ade-python/commit/e685bd45ad5ac5b3fdda654b28223318b499787b))
* **api:** new version ([15ad023](https://github.com/landing-ai/ade-python/commit/15ad02356c4d578e1cdc29664555f3e9dc91edbc))


### Chores

* **internal:** bump dependencies ([348b891](https://github.com/landing-ai/ade-python/commit/348b891a5bdde5f519827c6bd51c3446e7cde1ba))
* **internal:** fix lint error on Python 3.14 ([5db50d5](https://github.com/landing-ai/ade-python/commit/5db50d5d680bad8e916172cb4103bb971f7e8c07))

## 1.5.0 (2026-01-30)

Full Changelog: [v1.4.0...v1.5.0](https://github.com/landing-ai/ade-python/compare/v1.4.0...v1.5.0)

### Features

* **client:** add custom JSON encoder for extended type support ([9c0fab4](https://github.com/landing-ai/ade-python/commit/9c0fab444b99992ac2b1da8f9af79466dd826f86))
* **client:** add support for binary request streaming ([79d0b6e](https://github.com/landing-ai/ade-python/commit/79d0b6e3756d98b0c42ec80e7582f13665b29a1a))


### Bug Fixes

* **docs:** fix mcp installation instructions for remote servers ([c164f34](https://github.com/landing-ai/ade-python/commit/c164f34af715d20af369ffcca298af055bdbf3c1))


### Chores

* **ci:** upgrade `actions/github-script` ([e6bf3e3](https://github.com/landing-ai/ade-python/commit/e6bf3e39fe120ae0e139990c5fc54dc2c1733d22))
* **internal:** update `actions/checkout` version ([b0cd317](https://github.com/landing-ai/ade-python/commit/b0cd317d0be1a2048d5dcb9586f771e4c7f026c9))

## 1.4.0 (2026-01-06)

Full Changelog: [v1.3.0...v1.4.0](https://github.com/landing-ai/ade-python/compare/v1.3.0...v1.4.0)

### Features

* **api:** api update ([7fda941](https://github.com/landing-ai/ade-python/commit/7fda941b4cbbbe00e583877013e59148c8fbb5e4))
* **files:** add support for string alternative to file upload type ([57ae8fb](https://github.com/landing-ai/ade-python/commit/57ae8fb081febb893ee7801836ccd3a725185559))


### Bug Fixes

* use async_to_httpx_files in patch method ([977143a](https://github.com/landing-ai/ade-python/commit/977143a0435f66a04314b92eab54a2145f1776ad))


### Chores

* **internal:** add `--fix` argument to lint script ([caa1bc4](https://github.com/landing-ai/ade-python/commit/caa1bc4030bc88621f898815f3c24060bbc32bf2))
* **internal:** codegen related update ([9a57490](https://github.com/landing-ai/ade-python/commit/9a57490dad6d9bb91e30cb6b476ead94aafce9d0))
* speedup initial import ([8e2a9f1](https://github.com/landing-ai/ade-python/commit/8e2a9f1b75dc7fca85fab1fb4968ccdd4da204ac))
* speedup initial import ([0b024ed](https://github.com/landing-ai/ade-python/commit/0b024ed6f2ff7fd27cb08ab1e1afeee3b3f842bf))


### Documentation

* prominently feature MCP server setup in root SDK readmes ([bb75fea](https://github.com/landing-ai/ade-python/commit/bb75fea795f468e8a215f83626ca660e1ec28d54))

## 1.3.0 (2025-12-16)

Full Changelog: [v1.2.0...v1.3.0](https://github.com/landing-ai/ade-python/compare/v1.2.0...v1.3.0)

### Features

* **api:** api update ([d6c47a8](https://github.com/landing-ai/ade-python/commit/d6c47a82dbbe6df916b9f872f99c8407b27d32cc))


### Bug Fixes

* **types:** allow pyright to infer TypedDict types within SequenceNotStr ([1070843](https://github.com/landing-ai/ade-python/commit/1070843e5b7ed4271c963c5508c580798d89c764))


### Chores

* add missing docstrings ([2d5349b](https://github.com/landing-ai/ade-python/commit/2d5349be60c9b41c7ef18fef9a2533930918a99c))
* **internal:** add missing files argument to base client ([aa24426](https://github.com/landing-ai/ade-python/commit/aa24426584864e08eb7a8980b3ae30e3771d7976))

## 1.2.0 (2025-12-04)

Full Changelog: [v1.1.1...v1.2.0](https://github.com/landing-ai/ade-python/compare/v1.1.1...v1.2.0)

### Features

* **api:** api update ([97ea48f](https://github.com/landing-ai/ade-python/commit/97ea48f456d9de814628eb8acbfa66fba843d615))


### Chores

* **docs:** use environment variables for authentication in code snippets ([d61620d](https://github.com/landing-ai/ade-python/commit/d61620daa0d544c8bfc12c9c8a663df1ed6ada42))
* update lockfile ([cf313c5](https://github.com/landing-ai/ade-python/commit/cf313c5c54a9a87ee841552411837cff8f4f3fde))

## 1.1.1 (2025-12-02)

Full Changelog: [v1.1.0...v1.1.1](https://github.com/landing-ai/ade-python/compare/v1.1.0...v1.1.1)

### Bug Fixes

* need enumeration for brackets. ([#58](https://github.com/landing-ai/ade-python/issues/58)) ([8fee225](https://github.com/landing-ai/ade-python/commit/8fee2254ca571908751bba0562456d7e843df606))

## 1.1.0 (2025-12-02)

Full Changelog: [v1.0.0...v1.1.0](https://github.com/landing-ai/ade-python/compare/v1.0.0...v1.1.0)

### Features

* **api:** manual updates ([a2c622d](https://github.com/landing-ai/ade-python/commit/a2c622db797caf02fc38e8e10ec841793b545032))


### Bug Fixes

* ensure streams are always closed ([c903098](https://github.com/landing-ai/ade-python/commit/c90309862771f208c24df5bb7a570769821d1a7a))


### Chores

* **deps:** mypy 1.18.1 has a regression, pin to 1.17 ([a768a1c](https://github.com/landing-ai/ade-python/commit/a768a1c1cf8953a48c25712e293f49bee98494dc))

## 1.0.0 (2025-11-22)

Full Changelog: [v0.21.2...v1.0.0](https://github.com/landing-ai/ade-python/compare/v0.21.2...v1.0.0)

### Chores

* add Python 3.14 classifier and testing ([962ba72](https://github.com/landing-ai/ade-python/commit/962ba7216876b06b2df1b385e9330233d57e0875))

## 0.21.2 (2025-11-12)

Full Changelog: [v0.21.1...v0.21.2](https://github.com/landing-ai/ade-python/compare/v0.21.1...v0.21.2)

### Bug Fixes

* **compat:** update signatures of `model_dump` and `model_dump_json` for Pydantic v1 ([5387db5](https://github.com/landing-ai/ade-python/commit/5387db5fc5f93493ddb424bce3f38b64b6096605))

## 0.21.1 (2025-11-11)

Full Changelog: [v0.21.0...v0.21.1](https://github.com/landing-ai/ade-python/compare/v0.21.0...v0.21.1)

### Bug Fixes

* compat with Python 3.14 ([9f26044](https://github.com/landing-ai/ade-python/commit/9f26044e9cef0625129b0440b85dcc281e4f5c3d))


### Chores

* **package:** drop Python 3.8 support ([5bfc187](https://github.com/landing-ai/ade-python/commit/5bfc187b8bc9ad0808dcdc7f1747b08880ec2ee8))

## 0.21.0 (2025-11-10)

Full Changelog: [v0.20.3...v0.21.0](https://github.com/landing-ai/ade-python/compare/v0.20.3...v0.21.0)

### Features

* **api:** api update ([6032e03](https://github.com/landing-ai/ade-python/commit/6032e03f57a4817c92668bc6433e1e17ad5fb210))

## 0.20.3 (2025-11-04)

Full Changelog: [v0.20.2...v0.20.3](https://github.com/landing-ai/ade-python/compare/v0.20.2...v0.20.3)

### Chores

* **internal:** grammar fix (it's -&gt; its) ([ab47003](https://github.com/landing-ai/ade-python/commit/ab47003b077de96f11355d29e5ff99b4f0c5f40e))

## 0.20.2 (2025-10-31)

Full Changelog: [v0.20.1...v0.20.2](https://github.com/landing-ai/ade-python/compare/v0.20.1...v0.20.2)

### Chores

* **internal/tests:** avoid race condition with implicit client cleanup ([038158c](https://github.com/landing-ai/ade-python/commit/038158c184b41e77366ff23729ebfb6c86d2db6f))

## 0.20.1 (2025-10-30)

Full Changelog: [v0.20.0...v0.20.1](https://github.com/landing-ai/ade-python/compare/v0.20.0...v0.20.1)

### Bug Fixes

* **client:** close streams without requiring full consumption ([64a689d](https://github.com/landing-ai/ade-python/commit/64a689dcb471376472acca2f9550830b6295599d))

## 0.20.0 (2025-10-29)

Full Changelog: [v0.19.0...v0.20.0](https://github.com/landing-ai/ade-python/compare/v0.19.0...v0.20.0)

### Features

* **api:** api update ([c43f1aa](https://github.com/landing-ai/ade-python/commit/c43f1aa2ee0241ade73881dfd58ccdb02a19cc8c))

## 0.19.0 (2025-10-28)

Full Changelog: [v0.18.4...v0.19.0](https://github.com/landing-ai/ade-python/compare/v0.18.4...v0.19.0)

### Features

* **api:** api update ([60362bf](https://github.com/landing-ai/ade-python/commit/60362bf6e8b8edcdad107e0807836a504d5e8964))

## 0.18.4 (2025-10-18)

Full Changelog: [v0.18.3...v0.18.4](https://github.com/landing-ai/ade-python/compare/v0.18.3...v0.18.4)

### Chores

* bump `httpx-aiohttp` version to 0.1.9 ([d442ad4](https://github.com/landing-ai/ade-python/commit/d442ad41bf47c0dab3319190992627751d7cac4a))

## 0.18.3 (2025-10-14)

Full Changelog: [v0.18.2...v0.18.3](https://github.com/landing-ai/ade-python/compare/v0.18.2...v0.18.3)

## 0.18.2 (2025-10-11)

Full Changelog: [v0.18.1...v0.18.2](https://github.com/landing-ai/ade-python/compare/v0.18.1...v0.18.2)

### Chores

* **internal:** detect missing future annotations with ruff ([033a0e0](https://github.com/landing-ai/ade-python/commit/033a0e003ecb9f6e9455385ac53d89499deea0de))

## 0.18.1 (2025-10-10)

Full Changelog: [v0.18.0...v0.18.1](https://github.com/landing-ai/ade-python/compare/v0.18.0...v0.18.1)

## 0.18.0 (2025-10-10)

Full Changelog: [v0.17.1...v0.18.0](https://github.com/landing-ai/ade-python/compare/v0.17.1...v0.18.0)

### Features

* **api:** manual updates ([5743253](https://github.com/landing-ai/ade-python/commit/57432532d8ff622e1980d892a13cad5184cc92c5))
* **api:** update via SDK Studio ([d94d74a](https://github.com/landing-ai/ade-python/commit/d94d74a9545dba1d8de7e7c616ac63b602c28c95))


### Chores

* remove custom code ([ba76a38](https://github.com/landing-ai/ade-python/commit/ba76a38dd201f37f687cf43fe6ad2605787bfd0a))

## 0.17.1 (2025-10-02)

Full Changelog: [v0.17.0...v0.17.1](https://github.com/landing-ai/ade-python/compare/v0.17.0...v0.17.1)

## 0.17.0 (2025-10-02)

Full Changelog: [v0.16.0...v0.17.0](https://github.com/landing-ai/ade-python/compare/v0.16.0...v0.17.0)

### Features

* **api:** manual updates ([a6b2c53](https://github.com/landing-ai/ade-python/commit/a6b2c5319349c82d74e56bb6c5945cd720856619))

## 0.16.0 (2025-10-02)

Full Changelog: [v0.15.1...v0.16.0](https://github.com/landing-ai/ade-python/compare/v0.15.1...v0.16.0)

### Features

* **api:** markdown commnet chaagne ([76d7de5](https://github.com/landing-ai/ade-python/commit/76d7de531313b3c268d1a5b8a32d23bc5b8682b3))

## 0.15.1 (2025-09-30)

Full Changelog: [v0.15.0...v0.15.1](https://github.com/landing-ai/ade-python/compare/v0.15.0...v0.15.1)

### Bug Fixes

* **api:** increase default timeout ([206b5d7](https://github.com/landing-ai/ade-python/commit/206b5d7567eb9f08aedbfdf1752af5cc9d1ac5c0))

## 0.15.0 (2025-09-29)

Full Changelog: [v0.14.1...v0.15.0](https://github.com/landing-ai/ade-python/compare/v0.14.1...v0.15.0)

### Features

* **api:** default models for extract ([7250c3f](https://github.com/landing-ai/ade-python/commit/7250c3f0978e5eb2d65f0535e80a5c7351d1f9f0))

## 0.14.1 (2025-09-29)

Full Changelog: [v0.14.0...v0.14.1](https://github.com/landing-ai/ade-python/compare/v0.14.0...v0.14.1)

### Bug Fixes

* add back runtime tag ([e886225](https://github.com/landing-ai/ade-python/commit/e8862252d96782b0c9dddc42042bf432b670fbd1))

## 0.14.0 (2025-09-29)

Full Changelog: [v0.13.1...v0.14.0](https://github.com/landing-ai/ade-python/compare/v0.13.1...v0.14.0)

### Features

* **api:** add extract endpoint enums ([ac88f43](https://github.com/landing-ai/ade-python/commit/ac88f431bdec9a734ed340ad00c1f9f14a1c1f49))

## 0.13.1 (2025-09-25)

Full Changelog: [v0.13.0...v0.13.1](https://github.com/landing-ai/ade-python/compare/v0.13.0...v0.13.1)

## 0.13.0 (2025-09-25)

Full Changelog: [v0.12.0...v0.13.0](https://github.com/landing-ai/ade-python/compare/v0.12.0...v0.13.0)

### Features

* **api:** update README examples to support doccument_url as local path ([f31d6ca](https://github.com/landing-ai/ade-python/commit/f31d6cabfea19aa8f152e8030a0d7d256733f7a2))

## 0.12.0 (2025-09-25)

Full Changelog: [v0.11.1...v0.12.0](https://github.com/landing-ai/ade-python/compare/v0.11.1...v0.12.0)

### Features

* document_url support local path ([#22](https://github.com/landing-ai/ade-python/issues/22)) ([5da57a5](https://github.com/landing-ai/ade-python/commit/5da57a55c0f674888a48af8d3d80b6fb5b55160c))

## 0.11.1 (2025-09-25)

Full Changelog: [v0.11.0...v0.11.1](https://github.com/landing-ai/ade-python/compare/v0.11.0...v0.11.1)

## 0.11.0 (2025-09-25)

Full Changelog: [v0.10.0...v0.11.0](https://github.com/landing-ai/ade-python/compare/v0.10.0...v0.11.0)

### Features

* **api:** change support email ([4654caf](https://github.com/landing-ai/ade-python/commit/4654caf732791296e26380ecb04b8ccae5b67551))

## 0.10.0 (2025-09-24)

Full Changelog: [v0.9.0...v0.10.0](https://github.com/landing-ai/ade-python/compare/v0.9.0...v0.10.0)

### Features

* **api:** manual updates ([13b971c](https://github.com/landing-ai/ade-python/commit/13b971c75920f9a7aadd1d576064d9fac4f3ab48))

## 0.9.0 (2025-09-24)

Full Changelog: [v0.8.1...v0.9.0](https://github.com/landing-ai/ade-python/compare/v0.8.1...v0.9.0)

### Features

* **api:** manual updates ([19e3c31](https://github.com/landing-ai/ade-python/commit/19e3c31cf6bd3f480cf6e6e928a53aa4ca259c3f))

## 0.8.1 (2025-09-24)

Full Changelog: [v0.8.0...v0.8.1](https://github.com/landing-ai/ade-python/compare/v0.8.0...v0.8.1)

## 0.8.0 (2025-09-24)

Full Changelog: [v0.7.0...v0.8.0](https://github.com/landing-ai/ade-python/compare/v0.7.0...v0.8.0)

### Features

* **api:** manual updates ([7f32e5a](https://github.com/landing-ai/ade-python/commit/7f32e5a8fa173ff0119d988466cc2edd9a1bc195))

## 0.7.0 (2025-09-23)

Full Changelog: [v0.6.1...v0.7.0](https://github.com/landing-ai/ade-python/compare/v0.6.1...v0.7.0)

### Features

* **api:** manual updates ([d2bd4c7](https://github.com/landing-ai/ade-python/commit/d2bd4c7ab65d9fcd9b898f6af80862dbe9285021))

## 0.6.1 (2025-09-23)

Full Changelog: [v0.6.0...v0.6.1](https://github.com/landing-ai/ade-python/compare/v0.6.0...v0.6.1)

## 0.6.0 (2025-09-23)

Full Changelog: [v0.5.0...v0.6.0](https://github.com/landing-ai/ade-python/compare/v0.5.0...v0.6.0)

### Features

* **api:** manual updates ([6f6ec00](https://github.com/landing-ai/ade-python/commit/6f6ec00e13f0600bf78fd909dd3154343e9ec78b))

## 0.5.0 (2025-09-22)

Full Changelog: [v0.4.0...v0.5.0](https://github.com/landing-ai/ade-python/compare/v0.4.0...v0.5.0)

### Features

* **api:** manual updates ([3f1ecbb](https://github.com/landing-ai/ade-python/commit/3f1ecbbc0665214951e5373a657d0c71187d0314))

## 0.4.0 (2025-09-22)

Full Changelog: [v0.3.0...v0.4.0](https://github.com/landing-ai/ade-python/compare/v0.3.0...v0.4.0)

### Features

* **api:** manual updates ([c4546ae](https://github.com/landing-ai/ade-python/commit/c4546aef566721f812c4f1328ef516893039087a))

## 0.3.0 (2025-09-22)

Full Changelog: [v0.2.2...v0.3.0](https://github.com/landing-ai/ade-python/compare/v0.2.2...v0.3.0)

### Features

* **api:** manual updates ([bf088ab](https://github.com/landing-ai/ade-python/commit/bf088ab5e2731d64a271608a98b86c76171bef6a))

## 0.2.2 (2025-09-22)

Full Changelog: [v0.2.1...v0.2.2](https://github.com/landing-ai/ade-python/compare/v0.2.1...v0.2.2)

### Chores

* do not install brew dependencies in ./scripts/bootstrap by default ([5848b5d](https://github.com/landing-ai/ade-python/commit/5848b5d709c7067d601ca075373fadc5dc4c337c))
* update SDK settings ([b6fafa9](https://github.com/landing-ai/ade-python/commit/b6fafa97c01d825f58b7805e58bd670bbd7b3391))

## 0.2.1 (2025-09-19)

Full Changelog: [v0.2.0...v0.2.1](https://github.com/landing-ai/ade-python/compare/v0.2.0...v0.2.1)

### Chores

* **types:** change optional parameter type from NotGiven to Omit ([29a0a2d](https://github.com/landing-ai/ade-python/commit/29a0a2de368b135025a8379e26634f4dc5d6a1e8))

## 0.2.0 (2025-09-18)

Full Changelog: [v0.1.0...v0.2.0](https://github.com/landing-ai/ade-python/compare/v0.1.0...v0.2.0)

### Features

* **api:** support environments ([e9b604e](https://github.com/landing-ai/ade-python/commit/e9b604e76d03a9e630c8567d3f014032ca186376))

## 0.1.0 (2025-09-18)

Full Changelog: [v0.0.1...v0.1.0](https://github.com/landing-ai/ade-python/compare/v0.0.1...v0.1.0)

### Features

* **api:** manual updates ([eb76a32](https://github.com/landing-ai/ade-python/commit/eb76a3275704d50396d00fd8ac79c2537ce251fc))


### Chores

* configure new SDK language ([9761e2b](https://github.com/landing-ai/ade-python/commit/9761e2bed207087deba958e693fd381eb5599a67))
* update SDK settings ([b46e740](https://github.com/landing-ai/ade-python/commit/b46e74012a27713aaa82f99bd11e527c92e912f4))
* update SDK settings ([982e228](https://github.com/landing-ai/ade-python/commit/982e2280ef59753578cfc5c4272fca2f90c2083a))
