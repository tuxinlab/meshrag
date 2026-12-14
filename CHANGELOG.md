# Changelog

All notable changes to MeshRAG are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.4.2] — 2026-12-14

依赖与 CI 维护发布：清理积压的前端依赖，收紧 Dependabot 策略，无功能变更。

Dependency and CI maintenance release: catches up the frontend dependency
backlog and tightens the Dependabot policy. No functional changes.

### Changed / 变更

- **前端依赖批次升级**：React 19.3.1、8 个 Radix 组件、axios 1.22.0、
  react-i18next 18.0.3、react-number-format 5.4.5、
  react-syntax-highlighter 16.1.2、prettier-plugin-tailwindcss 0.8.1。
  **Frontend dependency batch**: React 19.3.1, eight Radix packages, axios
  1.22.0, react-i18next 18.0.3, react-number-format 5.4.5,
  react-syntax-highlighter 16.1.2, prettier-plugin-tailwindcss 0.8.1.

- **`anthropic` 版本上限放宽**到 `<3.0.0`（已验证客户端构造与
  `messages.create` 签名的兼容性）。
  Widened the `anthropic` cap to `<3.0.0`, after verifying client
  construction and the `messages.create` signature.

- **GitHub Actions 升级**到 checkout@v7、setup-python@v7、cache@v6、
  stale@v11。
  GitHub Actions moved to checkout@v7, setup-python@v7, cache@v6, stale@v11.

- **Dependabot 策略收紧**：调度从每周改为每月、并发上限 10 → 3、
  pip/bun 的 major 版本更新改为忽略（Actions 保留，因为 action 的 major
  tag 就是它的正常升级路径）。补丁与次版本仍会自动提议。
  **Dependabot policy tightened**: monthly instead of weekly, concurrency
  cap 10 → 3, and semver-major updates ignored for pip/bun (kept for Actions,
  where a major tag is the normal upgrade path). Patch and minor updates are
  still proposed automatically.

### Fixed / 修复

- **axios 1.22 类型回归**：其 header 索引访问类型改为
  `string | number | true | string[] | AxiosHeaders`，导致
  `getAuthStatus` 里的 `.includes('text/html')` 编译失败。现已先窄化为
  `string`。
  **axios 1.22 type regression**: its header index access is typed as
  `string | number | true | string[] | AxiosHeaders`, which broke the
  `.includes('text/html')` check in `getAuthStatus`. The value is narrowed to
  a string first.

### Closed without change / 已评估但不采纳

以下 Dependabot 提议经评估后关闭，各自需要独立的迁移与验证：

The following Dependabot proposals were reviewed and closed; each needs its
own migration and verification pass:

- `@react-sigma/*` 5 → 6（图谱无自动化覆盖）· graph viewer has no automated
  coverage
- `react-dropzone` 14 → 20（跨六个大版本）· six major versions
- `typescript` 5.9 → 7.0（移除本项目使用的 `baseUrl`）· drops `baseUrl`
- `openai` 3.x（切换到 HTTPX2，而本仓库为 SDK 构造 `httpx.AsyncClient`）·
  switches to HTTPX2 while this repo builds an `httpx.AsyncClient`
- `pypdf` `<7` → `<8`（代码中明确标注推迟）· the code defers v7 explicitly

## [1.4.1] — 2026-12-11

打包修正：`defusedxml` 在 1.4.0 中被放进了核心依赖，而它只被 API 层的文档
解析器使用。移到 `[api]` extra，与 `python-docx` / `openpyxl` / `python-pptx`
/ `pypdf` 放在一起，`pip install meshrag` 不再为此多装一个用不到的包。

Packaging fix: `defusedxml` landed in the core dependencies of 1.4.0, but only
the API layer's document parsers import it. It now sits in the `[api]` extra
alongside `python-docx` / `openpyxl` / `python-pptx` / `pypdf`, so
`pip install meshrag` no longer pulls in a package it never uses.

### Fixed / 修复

- `defusedxml` 归位到 `[api]` extra。纯核心安装验证：`import lightrag` 正常，
  且不再包含 `defusedxml`；`pip install meshrag[api]` 验证：DOCX 解析模块
  可正常加载。
  `defusedxml` moved to the `[api]` extra. Verified with a clean core install
  (`import lightrag` works, `defusedxml` absent) and a clean `[api]` install
  (the DOCX parser module imports).

## [1.4.0] — 2026-12-11

功能发布：新增三条 ingestion 路径（原生 DOCX 解析、语义分块、VLM 图片描述）、
按角色配置模型、实测 token 预算，以及一轮 API 安全加固。以下每一项修复都在
真实后端上复现并验证过。

Feature release: new ingestion paths (native DOCX, semantic chunking, VLM
image descriptions), per-role model configuration, measured token budgets,
and a security pass over the API surface. Every fix below was reproduced
against a real backend before it was changed.

### Added / 新增

- **原生 DOCX 解析**：保留过去会丢失的"合法但非常规" OOXML 内容，并按文档
  自身大纲做标题感知分块。
  **Native DOCX parsing** that keeps content unusual-but-legal OOXML used to
  lose, with heading-aware chunking driven by the document's own outline.

- **语义向量分块**（`CHUNKING_STRATEGY=V`）：按段落嵌入相似度分组，而非固定
  边界。
  **Semantic vector chunking** (`CHUNKING_STRATEGY=V`), which groups
  paragraphs by embedding similarity instead of fixed boundaries.

- **VLM 图片分析**：解析出的图片由视觉模型生成描述，描述本身成为可检索的
  文本块。
  **VLM image analysis**: parsed images are described by a vision model and
  the descriptions become retrievable chunks.

- **按角色的 LLM 配置**：抽取、问答、视觉可各用不同模型。模型注册表、查询
  API 和 WebUI 模型管理页统一读取该配置。
  **Per-role LLM configuration**, so extraction, query answering and vision
  can each use a different model. The registry, the query API and the WebUI
  model manager all read from it.

- **实测 token 预算**与标题感知的上下文组装，取代了此前会静默截断大上下文
  的按比例切分。
  **Measured token budgets** with heading-aware context assembly, replacing
  the proportional split that silently truncated large contexts.

- **文本块引用带上章节路径**，通过 `/query` 暴露并在检索面板显示，答案可以
  指出文本块来自文档的哪一部分。
  **Section paths on chunk references**, exposed through `/query` and shown
  in the retrieval panel, so an answer can point at the part of a document a
  chunk came from.

- `POST /documents/upload` 接受 `force=true`，跳过去重并原地重新解析。
  `POST /documents/upload` accepts `force=true` to bypass dedup and re-parse
  in place.

- `GET /knowledge_bases/stats` 返回每个知识库的文档数与实体数。
  `GET /knowledge_bases/stats` returns per-base document and entity counts.

- 查询最小长度现在由服务端与 UI 一致执行，包括中文等 CJK 文本。
  The query minimum is now enforced identically by the server and the UI,
  including CJK text.

### Changed / 变更

- 文档上传按文件返回 `already_processed` 和 `processing`，不再让整批失败。
  Document upload reports `already_processed` and `processing` per file
  instead of failing the batch.

- 推理模型的输出在所有读取路径上都会剥离内联思维链。
  Reasoning-model output has its inline trace stripped on every path that
  reads a model response.

- 图谱写入繁忙时返回 503（可重试）而非 500。
  A busy graph write answers 503 (retryable) rather than 500.

- 录入/更新接口在 ingestion 流水线忙碌时拒绝覆盖文档，不再"报告成功但
  丢失写入"。
  Insert and update endpoints refuse to overwrite a document while the
  ingestion pipeline is busy, instead of reporting success and losing the
  write.

- 与知识库删除竞态的查询返回 409 而非 500。
  A query that races a knowledge-base deletion answers 409 instead of 500.

### Fixed / 修复

- 关闭时的命名空间存储故障会被上报而非吞掉——此前会留下不一致的向量库。
  Namespace storage failures during shutdown are surfaced instead of being
  swallowed, which previously left the vector store inconsistent.

- 文档删除后其文本块不再残留在图谱上。
  A deleted document's chunks no longer survive on the graph.

- 文档 ID 通过 `get_doc_id_by_file_path` 解析，文件改名后仍保留历史。
  Document ids resolve through `get_doc_id_by_file_path` so a renamed file
  keeps its history.

- 分块器不再把图或公式与其说明文字拆开，保证字符完整，并拒绝退化的块尺寸。
  The chunker never splits a drawing or equation away from its description,
  keeps characters whole, and refuses degenerate chunk sizes.

- 单写入闸门会等待进行中的 ingestion，而不是丢弃请求。
  The single-writer gate waits for an in-progress ingestion rather than
  dropping the request.

- 存储提交能挺过未落盘的写入；文档状态最后提交，避免崩溃时把文档记成已完成
  但数据还不存在。
  Storage commits survive a write that does not land, and the document status
  is committed last so a crash cannot record a document as done before its
  data exists.

- 路径与文件处理加固，包括 Windows 非法的工作区名称。
  Path and file handling hardened, including Windows-invalid workspace names.

- WebUI：对话框的滚动锁不再冻结整个页面；点击图谱节点不再导致应用空白；
  图谱刷新不再覆盖进行中的编辑；拒绝实体与自身建立关系。
  WebUI: a dialog's scroll lock can no longer freeze the whole page; clicking
  a graph node no longer blanks the application; a graph refresh no longer
  overwrites an in-progress edit; a relationship between an entity and itself
  is refused.

- WebUI：共享 `Input` 组件补回 `w-full` 基类（缺失的 shadcn 基类让输入框退化
  成浏览器默认的约 20 字符宽）、`CardTitle` 补回标题字号层级、文档表格不再
  撑破容器。
  WebUI: the shared `Input` component regained its `w-full` base class (a
  missing shadcn base left fields at the browser's ~20-character default),
  `CardTitle` regained its heading scale, and the document table no longer
  grows past its container.

- WebUI：登录页如实说明需要什么——Key 模式要 API Key，账号模式要账号密码；
  不再把提交按钮写成"保存"，也不再拿白名单内的 `/health` 探测 Key（该端点
  对任何 Key 都返回 200）。
  WebUI: the login page reports what it actually wants — an API key in key
  mode, credentials in account mode — instead of labelling the submit button
  "Save" and probing the whitelisted `/health` endpoint, which accepted any
  key.

- 十一个语言文件缺键，包括连英文都缺的 `retrieval.hitChunks`。现在有测试
  逐语言与英文比对。
  Eleven locale files were missing keys, including `retrieval.hitChunks`,
  which was absent from English as well. A test now compares every locale
  against English.

### Security / 安全

- 访客令牌不再能替代 API Key。`/auth-status` 会向任何请求者签发访客令牌，
  因此在 API Key 模式下它现在会落到 Key 校验；账号模式下仍然直接拒绝。
  A guest token no longer stands in for the API key. `/auth-status` mints one
  for anyone who asks, so in API-key mode it now falls through to key
  validation; account mode still refuses it outright.

- `/auth-status` 上报 `api_key_required`，WebUI 据此索要 Key，而不是以访客
  身份登录后被每个请求拒绝。
  `/auth-status` reports `api_key_required`, so the WebUI asks for the key
  instead of signing in as a guest that every request rejects.

- 删除不存在的知识库返回 404，而不是"删除成功"。
  Deleting a knowledge base that does not exist answers 404 instead of
  "deleted successfully".

- 查询失败会报告真实原因而非空的 "Query failed:"，被跳过的未知知识库 ID
  通过 metadata 返回。
  A failed query reports its real reason instead of an empty "Query failed:",
  and skipped-but-unknown base ids are returned in metadata.

## [1.3.2] — 2026-11-18

Security patch release clearing all 115 Dependabot dependency alerts on the
default branch (7 critical, 56 high, 43 moderate, 9 low).

### Security

- Upgraded vulnerable locked dependencies to first patched releases:
  `certifi`, `pillow` 13, `pypdf` 6.21.4, `filelock`, `nltk`, `pyasn1`,
  `soupsieve`, `virtualenv`, `dnspython`, `opentelemetry-api`, `setuptools`,
  plus `docling` 2.135 → 2.150 to unlock the pillow cap.
- Removed unused `python-jose` (critical, no upstream fix); JWT auth already
  uses `PyJWT`, which now carries the `[crypto]` extra for asymmetric
  algorithms.
- Raised `requires-python` to `>=3.11.5` so resolution no longer keeps
  vulnerable legacy pins for EOL Python 3.10; `Dockerfile.backend` moved to
  Python 3.12.
- Floor `pypdf` at `>=6.21.4,<7` in `pyproject.toml` and
  `requirements-offline.txt`.
- Restored Dependabot config (`.github/dependabot.yml`) and enabled
  automated security-fix PRs; `SECURITY.md` now documents the two known
  advisories without upstream fixes (`diskcache`, `ragas` — evaluation
  extra only).

## [1.3.1] — 2026-11-11

WebUI adaptation for the v1.3.0 backend changes.

### Added

- Graph view: file filter dropdown next to the label selector, backed by
  the `/graphs` `file_path` parameter and the `file_paths` response
  field; hidden while the KB has fewer than two processed documents.
- Translated strings for all new UI surfaces across the 11 supported
  locales.

### Changed

- Upload/insert dialogs now present `already_processed` and
  `processing` upload outcomes as per-file notices (with the batch
  toast staying a success) instead of surfacing the raw backend
  message as an error.

## [1.3.0] — 2026-11-11

Upload deduplication refinement, graph filtering by document, and a
models introspection endpoint, synced from the upstream LightRAG
deployment.

### Added

- `POST /documents/upload` accepts `force=true` to skip all dedup
  gates and re-enqueue with `overwrite=true` (re-parse in place).
- `InsertResponse` gains `already_processed` and `processing`
  statuses: re-uploading an identical file reports its previous state
  instead of a misleading `duplicated`.
- `GET /graphs` accepts `file_path` to scope the graph to one document;
  NetworkX pre-filters before `max_nodes` truncation and the response
  carries `file_paths` (all processed documents of the KB, for the
  file picker). Backends without pre-filter support fall back to
  post-filtering with a warning.
- `GET /models` reports the effective LLM and embedding
  binding/model/host (plus embedding dim / max_token_size), resolving
  provider-signature defaults when `EMBEDDING_MODEL` is unset. No
  `api_key` is exposed.

### Changed

- Same-name upload gate now defers to the content pre-check: same name
  + same content is `already_processed`/`processing`; same name with
  changed content stays `duplicated`.
- `overwrite` no longer deletes the same-name old document up front;
  deletion is deferred until all synchronous validations pass so a
  failed upload cannot lose the old content.
- `get_doc_by_file_path` / `get_doc_id_by_file_path` select an
  authoritative record (processed > in-flight > failed, newest
  `updated_at` wins ties) across JSON/Redis/PostgreSQL/MongoDB
  doc-status stores.

## [1.2.0] — 2026-10-26

Ollama thinking-mode control, synced from the upstream LightRAG deployment.

### Added

- `OllamaLLMOptions.think` (env `OLLAMA_LLM_THINK`, default `false`):
  indexing/extraction runs with thinking disabled so reasoning models
  (qwen3, deepseek-r1, …) no longer time out or emit corrupted output
  during entity extraction.
- `POST /query` accepts `llm_think` (optional bool). Query-time model
  overrides (`llm_binding` + `llm_model` + `llm_binding_host`) now
  default to thinking **enabled**; send `llm_think: false` to opt out.
  The field is stripped in `to_query_params()` and never reaches
  `QueryParam`.

### Changed

- `_ollama_model_if_cache()` lifts `think` out of the `options` dict to
  the ollama chat top level (it is not a model option), defaulting to
  `false` when absent, without mutating the caller's dict.
- `create_dynamic_llm_func()` / `_create_ollama_func()` accept a `think`
  flag so the dynamic (query) and indexing paths can differ.

## [1.1.0] — 2026-10-09

Security-hardening release: clears all GitHub Dependabot and CodeQL alerts.

### Security

- **Path injection**: `DocumentManager` now validates that the workspace
  resolves inside the base input directory (`realpath` + prefix check)
  before any filesystem access.
- **Stack-trace exposure**: exception details are no longer echoed into
  HTTP/streaming error responses (7 sinks across query, document, registry
  and Ollama-compatible routes); details stay in server logs.
- **Workflow permissions**: CI workflows now declare
  `permissions: contents: read`.
- MD5 usage for content IDs/cache keys is marked `usedforsecurity=False`
  (IDs are not security-relevant; the digest must stay for data
  compatibility).

### Fixed

- `GET /documents` returned a 500 validation error for knowledge bases
  containing text-inserted documents: the pipeline stores `file_path=None`
  for inserts without a backing file, but the response model required a
  string. The field is now optional (the WebUI already handles a missing
  path).

### Changed

- Dependency floors raised so fresh installs cannot resolve into known
  vulnerable ranges: `pypdf>=6.19.0`, `PyJWT>=2.15.0`,
  `python-multipart>=0.0.31`, `docling>=2.94.0`, `ragas>=0.4.3`,
  `datasets>=5.0.1`, `pytest>=9.0.3`.
- `uv.lock` re-resolved (uv 0.12.24): 48 packages bumped to patched
  releases, clearing all 287 Dependabot alerts. Notable jumps:
  transformers 5.19, torch 2.14, starlette 1.7 (via fastapi),
  docling 2.135, langchain family 1.6.9 (via ragas 0.4.3),
  cryptography 50, aiohttp 3.14, nltk 3.10, pillow 12.3.
  GitPython left the dependency tree entirely.
- `pyjwt>=2.15` is enforced through a `[tool.uv]` override because
  `zhipuai` still pins `pyjwt<2.9` upstream while PyJWT <2.15 carries
  token-forgery and DoS advisories.
- WebUI: katex bumped to 0.18.11 via a package.json override
  (rehype-katex upstream still pins katex ^0.16).

## [1.0.0] — Initial MeshRAG release

Forked from [LightRAG](https://github.com/HKUDS/LightRAG) v1.4.11
(upstream state as of 2026-03-08), MIT licensed.

### Added

- **Multi-knowledge-base federated query**: query multiple local knowledge
  bases and external KB APIs in a single request — per-KB parallel retrieval,
  global deduplication, cross-KB budget control, chunk reranking, and
  citation/reference rebuilding.
- **External knowledge base integration**: async HTTP client for federating
  external retrieval APIs into the unified query flow.
- **Document management APIs**: upload/status pipeline plus fast lookup by
  file path (`GET /documents/by_file_path`) for large document sets.
- **Deletion/parsing concurrency pipeline**: cooperative cancellation and
  deletion semantics with crash recovery (`deletion_pending` priority,
  resumable processing states).
- **Configurable TLS verification** (`LIGHTRAG_SSL_VERIFY`) for deployments
  with self-signed certificates.

### Changed

- Distribution renamed from `lightrag-hku` to `meshrag`; CLI entry points
  renamed to `meshrag-server`, `meshrag-gunicorn`, `meshrag-download-cache`,
  `meshrag-clean-llmqc`. The Python module is still `import lightrag` for
  compatibility with the upstream ecosystem.
