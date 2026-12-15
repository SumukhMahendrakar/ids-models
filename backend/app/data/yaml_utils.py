"""Minimal YAML loader with PyYAML fallback for stdlib-only environments."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_scalar(text: str) -> Any:
    s = text.strip()
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if s in ("null", "None", "~", ""):
        return None
    if s == "[]":
        return []
    if s == "{}":
        return {}
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_inline_list(inner)]
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        # Decode Python/YAML-style escapes such as \ufffd inside double quotes
        return ast.literal_eval(s)
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _split_inline_list(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in text:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "," and not in_single and not in_double:
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur))
    return parts


def _split_key_value(content: str) -> tuple[str, str] | None:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            next_ch = content[idx + 1] if idx + 1 < len(content) else ""
            if next_ch in ("", " "):
                key = _parse_scalar(content[:idx])
                return str(key), content[idx + 1 :].strip()
    return None


def _parse_block(lines: list[tuple[int, str]], idx: int, indent: int) -> tuple[Any, int]:
    if idx >= len(lines):
        return {}, idx
    _, first = lines[idx]
    if first.startswith("- ") or first == "-":
        items: list[Any] = []
        while idx < len(lines) and lines[idx][0] == indent and (
            lines[idx][1].startswith("- ") or lines[idx][1] == "-"
        ):
            item_text = lines[idx][1][1:].strip()
            idx += 1
            if not item_text:
                val, idx = _parse_block(lines, idx, lines[idx][0])
                items.append(val)
                continue
            kv = _split_key_value(item_text)
            if kv is not None:
                k, v_str = kv
                entry: dict[str, Any] = {}
                if v_str == "":
                    if idx < len(lines) and lines[idx][0] > indent:
                        val, idx = _parse_block(lines, idx, lines[idx][0])
                        entry[k] = val
                    else:
                        entry[k] = None
                else:
                    entry[k] = _parse_scalar(v_str)
                if idx < len(lines) and lines[idx][0] > indent:
                    more, idx = _parse_block(lines, idx, lines[idx][0])
                    if isinstance(more, dict):
                        entry.update(more)
                items.append(entry)
            else:
                items.append(_parse_scalar(item_text))
        return items, idx

    mapping: dict[str, Any] = {}
    while idx < len(lines) and lines[idx][0] == indent:
        line = lines[idx][1]
        if line.startswith("- ") or line == "-":
            break
        kv = _split_key_value(line)
        if kv is None:
            raise ValueError(f"Invalid YAML line: {line!r}")
        key, val_str = kv
        idx += 1
        if val_str == "":
            if idx < len(lines) and lines[idx][0] > indent:
                val, idx = _parse_block(lines, idx, lines[idx][0])
                mapping[key] = val
            else:
                mapping[key] = None
        else:
            mapping[key] = _parse_scalar(val_str)
    return mapping, idx


def load_yaml_file(path: Path) -> Any:
    """Load a YAML file using PyYAML if available, otherwise the built-in parser."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ModuleNotFoundError:
        pass

    cleaned: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        no_comment = _strip_comment(raw_line).rstrip()
        if not no_comment.strip():
            continue
        indent = len(no_comment) - len(no_comment.lstrip(" "))
        cleaned.append((indent, no_comment.strip()))
    if not cleaned:
        return {}
    result, _ = _parse_block(cleaned, 0, cleaned[0][0])
    return result
