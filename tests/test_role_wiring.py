"""Regression tests for role-LLM wiring all the way through the pipeline.

The bug this pins: the role layer was built and configured correctly, but the
pipeline and query entry points passed ``asdict(self)`` to the callees. That
snapshot drops ``role_llm_funcs`` (it holds live queues that must not be deep
copied), so every role silently fell back to the base model — extract included.
Configuring per-role models therefore had no effect even though the startup log
said the overrides were active.
"""

import tempfile

import numpy as np
import pytest


def _rag(**overrides):
    from lightrag.lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc

    async def llm(prompt, system_prompt=None, **kwargs):
        return "base"

    async def emb(texts):
        return np.ones((len(texts), 8), dtype=np.float32)

    return LightRAG(
        working_dir=tempfile.mkdtemp(),
        workspace="roles",
        llm_model_func=llm,
        llm_model_name="m",
        embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=8192, func=emb),
        vector_db_storage_cls_kwargs={"cosine_better_than_threshold": 0.2},
        **overrides,
    )


@pytest.mark.offline
class TestGlobalConfigCarriesRoles:
    def test_build_global_config_injects_all_roles(self):
        rag = _rag()
        cfg = rag._build_global_config()
        assert set(cfg["role_llm_funcs"]) == {"extract", "keyword", "query", "vlm"}
        for role, func in cfg["role_llm_funcs"].items():
            assert callable(func), f"{role} is not callable"

    def test_build_global_config_keeps_callables_live(self):
        # asdict() stringifies/dicts these; the pipeline needs the functions.
        rag = _rag()
        cfg = rag._build_global_config()
        assert callable(cfg["llm_model_func"])
        assert callable(cfg["chunking_func"])
        assert cfg["embedding_func"] is rag.embedding_func

    def test_addon_params_survive(self):
        rag = _rag()
        cfg = rag._build_global_config()
        assert cfg["addon_params"]["language"]

    def test_asdict_alone_would_lose_roles(self):
        """Documents why _build_global_config has to exist."""
        from dataclasses import asdict

        rag = _rag()
        snapshot = asdict(rag)
        assert "role_llm_funcs" not in snapshot


@pytest.mark.offline
class TestRoleResolution:
    def test_role_func_is_used_when_present(self):
        from lightrag.llm_roles import RoleLLMConfig
        from lightrag.operate import _role_llm_func

        async def cheap(prompt, system_prompt=None, **kwargs):
            return "cheap"

        rag = _rag(role_llm_configs={"extract": RoleLLMConfig(func=cheap)})
        cfg = rag._build_global_config()
        resolved = _role_llm_func(cfg, "extract")
        assert asyncio_run(resolved("x")) == "cheap"

    def test_missing_role_falls_back_to_base(self):
        from lightrag.operate import _role_llm_func

        rag = _rag()
        cfg = rag._build_global_config()
        # Simulate a config built before the role layer existed.
        cfg.pop("role_llm_funcs", None)
        resolved = _role_llm_func(cfg, "extract")
        assert resolved is rag.llm_model_func

    def test_none_role_entry_falls_back(self):
        from lightrag.operate import _role_llm_func

        rag = _rag()
        cfg = rag._build_global_config()
        cfg["role_llm_funcs"]["extract"] = None
        assert _role_llm_func(cfg, "extract") is rag.llm_model_func


@pytest.mark.offline
class TestQueryPathUsesRoles:
    """The entry points that previously passed an asdict snapshot."""

    @staticmethod
    def _sources_with_asdict(query_sites_only=True):
        import inspect

        from lightrag import lightrag as module

        sources = {}
        for name in ("aquery_llm", "aquery_data"):
            fn = getattr(module.LightRAG, name)
            sources[name] = inspect.getsource(fn)
        return sources

    def test_query_entry_points_build_full_config(self):
        sources = self._sources_with_asdict()
        for name, src in sources.items():
            assert "asdict(self)" not in src, (
                f"{name} passes a snapshot without role_llm_funcs"
            )
            assert "_build_global_config()" in src, f"{name} must build the full config"

    def test_pipeline_entry_points_build_full_config(self):
        import inspect

        from lightrag import lightrag as module

        src = inspect.getsource(module.LightRAG._process_extract_entities)
        assert "asdict(self)" not in src
        assert "_build_global_config()" in src


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)


@pytest.mark.offline
class TestRoleModelNameReachesBindingsThatReadItFromConfig:
    """A role's model name must reach bindings that do not take it as an arg.

    ``ollama_model_complete`` and ``lollms_model_complete`` read the model from
    ``hashing_kv.global_config["llm_model_name"]`` and take ``prompt`` as their
    first positional parameter. Passing ``model=`` crashed with "got multiple
    values for argument 'model'", and ``base_url`` was an unknown keyword --
    so any ``EXTRACT_LLM_MODEL`` / ``QUERY_LLM_MODEL`` override failed every
    call for that role. The wrapper applies ``RoleLLMConfig.model_name``
    around the call instead.
    """

    def _rag_with_role(self, **cfg):
        from lightrag.llm_roles import RoleLLMConfig

        return _rag(role_llm_configs={"extract": RoleLLMConfig(**cfg)})

    def test_the_role_model_is_used_for_the_call_and_restored_after(self):
        from lightrag.operate import _role_llm_func

        seen = {}

        async def probe(prompt, **kwargs):
            seen["model"] = self._rag_instance.llm_response_cache.global_config.get(
                "llm_model_name"
            )
            return "ok"

        self._rag_instance = self._rag_with_role(
            func=probe, model_name="qwen3.5:0.8b"
        )
        rag = self._rag_instance
        rag.llm_response_cache.global_config["llm_model_name"] = "base-model"

        resolved = _role_llm_func(rag._build_global_config(), "extract")
        assert asyncio_run(resolved("hello")) == "ok"
        assert seen["model"] == "qwen3.5:0.8b"
        # The shared config keeps the base name for every other caller.
        assert rag.llm_response_cache.global_config["llm_model_name"] == "base-model"

    def test_a_base_model_is_removed_again_when_it_was_unset(self):
        from lightrag.operate import _role_llm_func

        async def probe(prompt, **kwargs):
            return "ok"

        rag = self._rag_with_role(func=probe, model_name="role-model")
        rag.llm_response_cache.global_config.pop("llm_model_name", None)
        resolved = _role_llm_func(rag._build_global_config(), "extract")
        assert asyncio_run(resolved("hello")) == "ok"
        assert "llm_model_name" not in rag.llm_response_cache.global_config

    def test_no_model_name_leaves_the_config_alone(self):
        from lightrag.operate import _role_llm_func

        async def probe(prompt, **kwargs):
            return "ok"

        rag = self._rag_with_role(func=probe)
        rag.llm_response_cache.global_config["llm_model_name"] = "base-model"
        resolved = _role_llm_func(rag._build_global_config(), "extract")
        assert asyncio_run(resolved("hello")) == "ok"
        assert rag.llm_response_cache.global_config["llm_model_name"] == "base-model"
