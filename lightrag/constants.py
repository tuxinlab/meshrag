"""
Centralized configuration constants for LightRAG.

This module defines default values for configuration constants used across
different parts of the LightRAG system. Centralizing these values ensures
consistency and makes maintenance easier.
"""

from typing import Literal, TypeAlias

# Default values for server settings
DEFAULT_WOKERS = 2
DEFAULT_MAX_GRAPH_NODES = 1000

# Default values for extraction settings
DEFAULT_SUMMARY_LANGUAGE = "English"  # Default language for document processing
DEFAULT_MAX_GLEANING = 1
DEFAULT_ENTITY_NAME_MAX_LENGTH = 256

# Number of description fragments to trigger LLM summary
DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE = 8
# Max description token size to trigger LLM summary
DEFAULT_SUMMARY_MAX_TOKENS = 1200
# Recommended LLM summary output length in tokens
DEFAULT_SUMMARY_LENGTH_RECOMMENDED = 600
# Maximum token size sent to LLM for summary
DEFAULT_SUMMARY_CONTEXT_SIZE = 12000
# Maximum token size allowed for entity extraction input context
DEFAULT_MAX_EXTRACT_INPUT_TOKENS = 20480
# Default entities to extract if ENTITY_TYPES is not specified in .env
DEFAULT_ENTITY_TYPES = [
    "Person",
    "Creature",
    "Organization",
    "Location",
    "Event",
    "Concept",
    "Method",
    "Content",
    "Data",
    "Artifact",
    "NaturalObject",
]

# Separator for: description, source_id and relation-key fields(Can not be changed after data inserted)
GRAPH_FIELD_SEP = "<SEP>"

# Query and retrieval configuration defaults
DEFAULT_TOP_K = 40
DEFAULT_CHUNK_TOP_K = 20
DEFAULT_MAX_ENTITY_TOKENS = 6000
DEFAULT_MAX_RELATION_TOKENS = 8000
DEFAULT_MAX_TOTAL_TOKENS = 30000
DEFAULT_COSINE_THRESHOLD = 0.2
DEFAULT_RELATED_CHUNK_NUMBER = 5
DEFAULT_KG_CHUNK_PICK_METHOD = "VECTOR"

# TODO: Deprated. All conversation_history messages is send to LLM.
DEFAULT_HISTORY_TURNS = 0

# Rerank configuration defaults
DEFAULT_MIN_RERANK_SCORE = 0.0
DEFAULT_RERANK_BINDING = "null"

# Default source ids limit in meta data for entity and relation
DEFAULT_MAX_SOURCE_IDS_PER_ENTITY = 300
DEFAULT_MAX_SOURCE_IDS_PER_RELATION = 300
### control chunk_ids limitation method: FIFO, FIFO
###    FIFO: First in first out
###    KEEP: Keep oldest (less merge action and faster)
SOURCE_IDS_LIMIT_METHOD_KEEP = "KEEP"
SOURCE_IDS_LIMIT_METHOD_FIFO = "FIFO"
DEFAULT_SOURCE_IDS_LIMIT_METHOD = SOURCE_IDS_LIMIT_METHOD_FIFO
VALID_SOURCE_IDS_LIMIT_METHODS = {
    SOURCE_IDS_LIMIT_METHOD_KEEP,
    SOURCE_IDS_LIMIT_METHOD_FIFO,
}
# Maximum number of file paths stored in entity/relation file_path field (For displayed only, does not affect query performance)
DEFAULT_MAX_FILE_PATHS = 100

# Field length of file_path in Milvus Schema for entity and relation (Should not be changed)
# file_path must store all file paths up to the DEFAULT_MAX_FILE_PATHS limit within the metadata.
DEFAULT_MAX_FILE_PATH_LENGTH = 32768
# Placeholder for more file paths in meta data for entity and relation (Should not be changed)
DEFAULT_FILE_PATH_MORE_PLACEHOLDER = "truncated"

# Default temperature for LLM
DEFAULT_TEMPERATURE = 1.0

# Async configuration defaults
DEFAULT_MAX_ASYNC = 4  # Default maximum async operations
DEFAULT_MAX_PARALLEL_INSERT = 2  # Default maximum parallel insert operations

# Embedding configuration defaults
DEFAULT_EMBEDDING_FUNC_MAX_ASYNC = 8  # Default max async for embedding functions
DEFAULT_EMBEDDING_BATCH_NUM = 10  # Default batch size for embedding computations

# Gunicorn worker timeout
DEFAULT_TIMEOUT = 300

# Default llm and embedding timeout
DEFAULT_LLM_TIMEOUT = 180
DEFAULT_EMBEDDING_TIMEOUT = 30

# Logging configuration defaults
DEFAULT_LOG_MAX_BYTES = 10485760  # Default 10MB
DEFAULT_LOG_BACKUP_COUNT = 5  # Default 5 backups
DEFAULT_LOG_FILENAME = "meshrag.log"  # Default log filename

# Ollama server configuration defaults
DEFAULT_OLLAMA_MODEL_NAME = "meshrag"
DEFAULT_OLLAMA_MODEL_TAG = "latest"
DEFAULT_OLLAMA_MODEL_SIZE = 7365960935
DEFAULT_OLLAMA_CREATED_AT = "2024-01-15T00:00:00Z"
DEFAULT_OLLAMA_DIGEST = "sha256:meshrag"

# ── Parsing / chunking (ported from upstream LightRAG v1.5.8) ──────────────
# Kept in the same module as the rest of the extraction defaults so the
# chunker, parser and API layers read one source of truth.

# A heading kept in a chunk breadcrumb is truncated to this many characters so
# a pathological heading cannot consume the prompt budget.
DEFAULT_HEADING_LEVEL_MAX_CHARS = 80

# Recursive chunking ("R") splitter limits: a runaway separator list would make
# the character cascade quadratic, so both the count and each entry are capped.
MAX_R_SEPARATORS = 64
MAX_R_SEPARATOR_CHARS = 256

# Sentence boundary for the semantic splitter, covering both English and CJK
# terminal punctuation. Used by "R" as a late fallback and by "P" when a
# heading's body has to be split.
DEFAULT_SENTENCE_SPLIT_REGEX = r"(?<=[.?!])\s+|(?<=[。？！])"

# Paragraph-semantic chunking ("P") defaults.
DEFAULT_CHUNK_P_SIZE = 2000
DEFAULT_P_REFERENCES_TAIL_N = 0
DEFAULT_P_REFERENCES_HEADINGS = ("References", "Bibliography", "参考文献")

# Smallest accepted chunk size. Below this a chunk cannot carry enough context
# for extraction to produce anything useful, and the splitter's step size would
# approach zero.
MIN_CHUNK_TOKEN_SIZE = 64

# full_docs["content"] formats: raw text, or a LightRAG Document reference whose
# sidecar holds the structured blocks.
FULL_DOCS_FORMAT_RAW = "raw"
FULL_DOCS_FORMAT_LIGHTRAG = "lightrag"
FULL_DOCS_FORMAT_PENDING_PARSE = "pending_parse"

# Directory (under INPUT_DIR) holding archived originals and *.parsed sidecars.
PARSED_DIR_NAME = "__parsed__"


# ── Parser / chunker / sidecar constants (ported from upstream v1.5.8) ──
# Verbatim from lightrag.constants so numeric defaults (budgets, limits,
# option letters) cannot drift from the parser implementation.

DEFAULT_R_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    "，",
    " ",
    "",
)

DEFAULT_DOCX_MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024

DEFAULT_DOCX_MAX_COMPRESSION_RATIO = 100

DEFAULT_DOCX_RATIO_FLOOR_BYTES = 16 * 1024 * 1024

DEFAULT_DOCX_MAX_ENTRIES = 10_000

DEFAULT_PDF_MAX_CPU_SECONDS = 120

DEFAULT_PDF_MAX_MEMORY_MB = 1024

DEFAULT_PDF_MAX_CONTENT_BYTES = 256 * 1024 * 1024

DEFAULT_PDF_MAX_CONTENT_RATIO = 100

DEFAULT_PDF_CONTENT_RATIO_FLOOR_BYTES = 16 * 1024 * 1024

DEFAULT_PDF_MAX_EXTRACTED_CHARS = 32 * 1024 * 1024

DEFAULT_NATIVE_DOCX_IMAGE_MAX_BYTES = 25 * 1024 * 1024

DEFAULT_NATIVE_DOCX_IMAGE_MAX_TOTAL_BYTES = 64 * 1024 * 1024

DEFAULT_PARSER_RESULT_BUNDLE_MAX_ENTRIES = 10_000

DEFAULT_PARSER_RESULT_BUNDLE_MAX_TOTAL_BYTES = 512 * 1024 * 1024  # 512 MiB

DEFAULT_PARSER_RESULT_BUNDLE_DOWNLOAD_TIMEOUT = 300  # 5 minutes

DEFAULT_PARSER_RESULT_BUNDLE_DOWNLOAD_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB

DEFAULT_DOCX_SMART_HEADING = False

DEFAULT_DOCX_SMART_ENNUM_BLACKLIST = (
    "年,月,日,时,分,秒,个,人,只,条,次,项,天,号,元,角,件,名,台,种,倍,"
    "万,亿,岁,周,米,克,吨,页,寸,层,间,句,字,笔,轮,批,组,套,户,家,期"
)

DEFAULT_DOCX_SMART_CAPTION_PREFIXES = "图,表,公式,Figure,Table,Fig.,Eq.,Chart"

DEFAULT_DOCX_SMART_IMPRINT_COLON_PREFIXES = "抄送,主题词"

DEFAULT_DOCX_SMART_IMPRINT_CLOSER_PREFIXES = "印发,印发机关"

DEFAULT_DOCX_SMART_IMPRINT_CLOSER_TRAILING = "印发"

DEFAULT_DOCX_SMART_IMPRINT_FORWARD_PARAS = 3

DEFAULT_DOCX_SMART_TOC_MIN_LINES = 3

DEFAULT_DOCX_SMART_TOC_KEEP_LINES = 5

DEFAULT_DOCX_SMART_DENSITY_MAX = 0.40

DEFAULT_DOCX_SMART_DENSITY_BASELINE_MARGIN = 0.10

DEFAULT_DOCX_SMART_MIN_INTER_HEADING_CHARS = 200

DEFAULT_DOCX_SMART_CB2_BODY_RATIO = 0.20

DEFAULT_DOCX_SMART_CB2_OUTLINE_RATIO = 0.50

DEFAULT_DOCX_SMART_CONFIDENCE_RATIO = 0.60

DEFAULT_DOCX_SMART_MIN_TOKENS = 1800

DEFAULT_DOCX_SMART_SUBDOC_MIN_TOKENS = 1000

DEFAULT_DOCX_SMART_LLM_WINDOW_TOKENS = 1000

DEFAULT_DOCX_SMART_TITLE_BLOCK_MIN_DELTA = 2.0

DEFAULT_DOCX_SMART_TITLE_HEAD_ZONE_RECORDS = 8

DEFAULT_DOCX_SMART_SEQ_BREAK_PARAS = 0

DEFAULT_DOCX_SMART_HEADING_MAX_CHARS = 180

MAX_HEADING_LENGTH = 200

PARSER_ENGINE_LEGACY = "legacy"

PARSER_ENGINE_NATIVE = "native"

PARSER_ENGINE_MINERU = "mineru"

PARSER_ENGINE_DOCLING = "docling"

PARSED_DIR_SUFFIX = ".parsed"  # spec sidecar layout (every engine)

MINERU_RAW_DIR_SUFFIX = ".mineru_raw"  # preserved MinerU raw bundle

DOCLING_RAW_DIR_SUFFIX = ".docling_raw"  # preserved Docling raw bundle

NATIVE_RAW_DIR_SUFFIX = ".native_raw"  # native md downloaded-image cache bundle

PROCESS_OPTION_IMAGES = "i"  # Enable VLM analysis for drawings/images

PROCESS_OPTION_TABLES = "t"  # Enable VLM analysis for tables

PROCESS_OPTION_EQUATIONS = "e"  # Enable VLM analysis for equations

PROCESS_OPTION_SKIP_KG = "!"  # Skip entity/relation extraction (no KG build)

ProcessChunkingOption: TypeAlias = Literal["F", "R", "V", "P", "C"]

PROCESS_OPTION_CHUNK_FIXED: ProcessChunkingOption = (
    "F"  # Fixed-length / separator chunking (default)
)

PROCESS_OPTION_CHUNK_RECURSIVE: ProcessChunkingOption = (
    "R"  # Recursive semantic chunking
)

PROCESS_OPTION_CHUNK_VECTOR: ProcessChunkingOption = (
    "V"  # Vector-driven semantic chunking
)

PROCESS_OPTION_CHUNK_PARAGRAH: ProcessChunkingOption = (
    "P"  # Paragrah-driven semantic chunking
)

PROCESS_OPTION_CHUNK_CUSTOM: ProcessChunkingOption = (
    "C"  # Explicitly invoke LightRAG.chunking_func
)

PROCESS_OPTION_CHUNK_CHARS: frozenset[ProcessChunkingOption] = frozenset(
    {
        PROCESS_OPTION_CHUNK_FIXED,
        PROCESS_OPTION_CHUNK_RECURSIVE,
        PROCESS_OPTION_CHUNK_VECTOR,
        PROCESS_OPTION_CHUNK_PARAGRAH,
        PROCESS_OPTION_CHUNK_CUSTOM,
    }
)

SUPPORTED_PROCESS_OPTIONS = frozenset(
    {
        PROCESS_OPTION_IMAGES,
        PROCESS_OPTION_TABLES,
        PROCESS_OPTION_EQUATIONS,
        PROCESS_OPTION_SKIP_KG,
        PROCESS_OPTION_CHUNK_FIXED,
        PROCESS_OPTION_CHUNK_RECURSIVE,
        PROCESS_OPTION_CHUNK_VECTOR,
        PROCESS_OPTION_CHUNK_PARAGRAH,
        PROCESS_OPTION_CHUNK_CUSTOM,
    }
)

DEFAULT_MAX_PARALLEL_PARSE_NATIVE = 5
