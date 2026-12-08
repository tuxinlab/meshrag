"""Regression tests for the security hardening landed from upstream LightRAG.

Each test pins one property that was previously broken, so a later refactor
that reintroduces the hole fails here instead of in production.
"""

import os
import tempfile

import pytest

from lightrag.api.login_rate_limit import LoginRateLimiter
from lightrag.api.passwords import (
    BCRYPT_PASSWORD_PREFIX,
    hash_password,
    verify_password,
)
from lightrag.file_atomic import atomic_write, reap_orphan_tmp_files
from lightrag.utils import load_json, validate_workspace


@pytest.mark.offline
class TestWorkspaceValidation:
    """A workspace name becomes a directory under working_dir and is rmtree'd."""

    @pytest.mark.parametrize("name", ["kb1", "v1.0", "cooking_kb", "a b"])
    def test_accepts_legitimate_names(self, name):
        assert validate_workspace(name) == name

    @pytest.mark.parametrize(
        "name",
        [
            "",
            ".",
            "..",
            "../evil",
            "../../evil",
            "a/b",
            "a\\b",
            "..\\..\\evil",
            "C:/Windows",
            "C:\\Windows",
            "kb.",
            " kb",
            "kb ",
            "kb\x00x",
            # Windows forbids these in a file name. Passing them through let
            # every storage's makedirs fail later with WinError 267 -- a 500
            # where the caller's id was the problem.
            "kb:stream",
            "kb<1>",
            "kb|1",
            "kb?",
            "kb*",
            'kb"1',
            "kb\x01x",
            # Reserved device names, with or without an extension.
            "NUL",
            "nul",
            "COM1",
            "lpt9",
            "con.txt",
        ],
    )
    def test_rejects_traversal_and_aliasing(self, name):
        with pytest.raises(ValueError):
            validate_workspace(name)


@pytest.mark.offline
class TestAtomicWrite:
    def test_publishes_content(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            atomic_write(path, lambda t: open(t, "w", encoding="utf-8").write("{}"))
            assert load_json(path) == {}

    def test_failure_leaves_previous_snapshot_and_no_tmp(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            atomic_write(
                path, lambda t: open(t, "w", encoding="utf-8").write('{"a":1}')
            )

            def boom(tmp):
                with open(tmp, "w", encoding="utf-8") as f:
                    # A half-written body, then a crash: the destination must
                    # still hold the previous complete snapshot.
                    f.write('{"a":')
                raise RuntimeError("disk on fire")

            with pytest.raises(RuntimeError):
                atomic_write(path, boom)

            assert load_json(path) == {"a": 1}
            assert [f for f in os.listdir(d) if ".tmp." in f] == []

    def test_reap_removes_only_old_tmp_files(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            old = path + ".tmp.1.2.3"
            fresh = path + ".tmp.4.5.6"
            for p in (old, fresh):
                open(p, "w").close()
            # Age the first one past the threshold.
            os.utime(old, (0, 0))

            reap_orphan_tmp_files(path, age_seconds=60)

            assert not os.path.exists(old)
            assert os.path.exists(fresh)


@pytest.mark.offline
class TestLoadJsonEmptyFile:
    """A crash mid-write used to leave an unparseable file that broke the KB."""

    def test_empty_file_is_treated_as_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "e.json")
            open(p, "w").close()
            assert load_json(p) is None

    def test_whitespace_only_file_is_treated_as_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.json")
            with open(p, "w", encoding="utf-8") as f:
                f.write("  \n\t ")
            assert load_json(p) is None

    def test_corrupt_content_still_raises(self):
        # Empty means "nothing stored"; malformed means "corruption", which must
        # stay visible rather than being silently discarded.
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.json")
            with open(p, "w", encoding="utf-8") as f:
                f.write('{"a":')
            with pytest.raises(Exception):
                load_json(p)


@pytest.mark.offline
class TestPasswordVerification:
    def test_bcrypt_roundtrip(self):
        stored = hash_password("correct horse")
        assert stored.startswith(BCRYPT_PASSWORD_PREFIX)
        assert verify_password("correct horse", stored) is True
        assert verify_password("wrong horse", stored) is False

    def test_plaintext_spec_still_works(self):
        # Existing deployments carry plaintext AUTH_ACCOUNTS entries; they must
        # keep working, just with a constant-time comparison.
        assert verify_password("secret", "secret") is True
        assert verify_password("Secret", "secret") is False

    def test_rejects_password_beyond_bcrypt_limit(self):
        with pytest.raises(ValueError):
            hash_password("x" * 73)


@pytest.mark.offline
class TestLoginRateLimiter:
    @staticmethod
    def _limiter(clock):
        return LoginRateLimiter(
            max_attempts=3, window_seconds=60.0, clock=clock, alert_interval_seconds=0
        )

    def test_blocks_after_max_failures(self):
        now = [1000.0]
        lim = self._limiter(lambda: now[0])
        key = "1.2.3.4:admin"

        for _ in range(3):
            assert lim.retry_after(key) is None
            lim.reserve_attempt(key)
            lim.commit_failure(key)
            lim.release(key)

        wait = lim.retry_after(key)
        assert wait is not None and wait > 0

    def test_window_expiry_unblocks(self):
        now = [1000.0]
        lim = self._limiter(lambda: now[0])
        key = "1.2.3.4:admin"

        for _ in range(3):
            lim.reserve_attempt(key)
            lim.commit_failure(key)
            lim.release(key)

        now[0] += 61.0
        assert lim.retry_after(key) is None

    def test_success_clears_failures(self):
        now = [1000.0]
        lim = self._limiter(lambda: now[0])
        key = "1.2.3.4:admin"

        lim.reserve_attempt(key)
        lim.commit_failure(key)
        lim.release(key)

        lim.reserve_attempt(key)
        lim.reset(key)
        lim.release(key)

        assert lim.retry_after(key) is None

    def test_concurrent_reservations_count_toward_limit(self):
        # TOCTOU guard: N in-flight attempts must not all pass the check.
        now = [1000.0]
        lim = self._limiter(lambda: now[0])
        key = "1.2.3.4:admin"

        # Reserve all three slots without any of them resolving yet. If the
        # limiter only counted confirmed failures, retry_after would say None
        # and a burst of concurrent guesses would all reach password checking.
        for _ in range(3):
            lim.reserve_attempt(key)

        assert lim.retry_after(key) is not None

        # Filters release their slots, and with no confirmed failures the key
        # becomes admissible again.
        for _ in range(3):
            lim.release(key)
        assert lim.retry_after(key) is None

    def test_disabled_when_attempts_zero(self):
        now = [1000.0]
        lim = LoginRateLimiter(
            max_attempts=0, window_seconds=60.0, clock=lambda: now[0]
        )
        key = "1.2.3.4:admin"
        for _ in range(10):
            assert lim.retry_after(key) is None
            lim.reserve_attempt(key)
            lim.commit_failure(key)
            lim.release(key)


@pytest.mark.offline
class TestSanitizeFilenameRejects:
    """A rewritten name silently aliases different uploads; rejection is honest."""

    @staticmethod
    def _sanitize(name, d):
        from pathlib import Path

        from lightrag.api.routers.document_routes import sanitize_filename

        return sanitize_filename(name, Path(d))

    @pytest.mark.parametrize(
        "name",
        ["../evil.pdf", "a/b.pdf", "a\\b.pdf", "C:evil.pdf", "..", ".", "a\x00.pdf"],
    )
    def test_rejects_unsafe(self, name):
        from fastapi import HTTPException

        with tempfile.TemporaryDirectory() as d:
            with pytest.raises(HTTPException):
                self._sanitize(name, d)

    def test_keeps_safe_name_verbatim(self):
        with tempfile.TemporaryDirectory() as d:
            assert self._sanitize("report..final.pdf", d) == "report..final.pdf"
