"""Tests for encoding auto-detection in read_file, grep, edit_file, bash."""

import os

import pytest

from agent_harness.tools.builtin import read_file, grep, edit_file, bash
from agent_harness._encoding import decode_bytes_auto, read_text_auto


class _Ctx:
    def __init__(self, tmp_path):
        self.workspace_root = str(tmp_path)


# ---------------------------------------------------------------------------
# _encoding module unit tests
# ---------------------------------------------------------------------------

class TestDecodeBytesAuto:
    def test_utf8(self):
        assert decode_bytes_auto("你好".encode("utf-8")) == "你好"

    def test_utf8_bom(self):
        raw = b"\xef\xbb\xbf" + "你好".encode("utf-8")
        assert decode_bytes_auto(raw) == "你好"

    def test_gbk(self):
        assert decode_bytes_auto("你好".encode("gbk")) == "你好"

    def test_latin1_fallback(self):
        assert decode_bytes_auto(b"\xff\xfe") is not None


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------

class TestReadFile:
    def test_read_gbk_file(self, tmp_path):
        p = tmp_path / "gbk.txt"
        p.write_bytes("你好世界".encode("gbk"))
        ctx = _Ctx(tmp_path)
        result = read_file("gbk.txt", session_context=ctx)
        assert "你好世界" == result.strip()

    def test_read_utf8_bom_file(self, tmp_path):
        p = tmp_path / "bom.txt"
        p.write_bytes(b"\xef\xbb\xbf" + "你好".encode("utf-8"))
        ctx = _Ctx(tmp_path)
        result = read_file("bom.txt", session_context=ctx)
        assert "你好" in result
        assert "\ufeff" not in result  # BOM should be stripped

    def test_read_utf8_file(self, tmp_path):
        p = tmp_path / "utf8.txt"
        p.write_text("你好世界", encoding="utf-8")
        ctx = _Ctx(tmp_path)
        result = read_file("utf8.txt", session_context=ctx)
        assert "你好世界" in result

    def test_read_max_lines(self, tmp_path):
        p = tmp_path / "multi.txt"
        p.write_text("line1\nline2\nline3\n", encoding="utf-8")
        ctx = _Ctx(tmp_path)
        result = read_file("multi.txt", max_lines=2, session_context=ctx)
        assert "line1" in result
        assert "line2" in result
        assert "line3" not in result


# ---------------------------------------------------------------------------
# grep
# ---------------------------------------------------------------------------

class TestGrep:
    def test_grep_finds_in_gbk_file(self, tmp_path):
        p = tmp_path / "gbk.txt"
        p.write_bytes("这是中文内容\nmore text".encode("gbk"))
        ctx = _Ctx(tmp_path)
        result = grep("中文", session_context=ctx)
        assert "gbk.txt" in result
        assert "中文" in result

    def test_grep_finds_in_utf8_file(self, tmp_path):
        p = tmp_path / "utf8.txt"
        p.write_text("这是中文\nenglish text", encoding="utf-8")
        ctx = _Ctx(tmp_path)
        result = grep("中文", session_context=ctx)
        assert "utf8.txt" in result


# ---------------------------------------------------------------------------
# edit_file
# ---------------------------------------------------------------------------

class TestEditFile:
    def test_edit_gbk_file(self, tmp_path):
        p = tmp_path / "gbk.txt"
        p.write_bytes("你好世界".encode("gbk"))
        ctx = _Ctx(tmp_path)
        result = edit_file("gbk.txt", "你好", "再见", session_context=ctx)
        assert "Edited" in result
        # written back as utf-8
        assert "再见" in p.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# bash
# ---------------------------------------------------------------------------

class TestBash:
    def test_bash_ascii_output(self, tmp_path):
        ctx = _Ctx(tmp_path)
        result = bash("echo hello", session_context=ctx)
        assert "hello" in result

    def test_bash_unicode_echo(self, tmp_path):
        ctx = _Ctx(tmp_path)
        result = bash("echo 你好", session_context=ctx)
        assert "你好" in result
