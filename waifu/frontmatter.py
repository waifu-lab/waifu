from typing import Any, List, Optional


class FrontmatterError(ValueError):
    pass


def _strip_comment(value: str) -> str:
    if not value or value[0] in ("'", '"'):
        return value
    idx = value.find(" #")
    if idx != -1:
        return value[:idx].rstrip()
    return value


def split_frontmatter(text: str) -> tuple[str, str]:
    if not text.startswith("---"):
        raise FrontmatterError("missing frontmatter delimiter '---' at start")
    rest = text[3:].lstrip("\r\n")
    end = rest.find("\n---")
    if end == -1:
        raise FrontmatterError("missing closing frontmatter delimiter '---'")
    fm = rest[:end]
    body_start = end + len("\n---")
    body = rest[body_start:].lstrip("\r\n")
    return fm, body


def parse_inline_list(value: str) -> List[str]:
    inner = _strip_comment(value.strip())
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    return [item.strip().strip("\"'") for item in inner.split(",") if item.strip()]


def parse_frontmatter_mapping(fm: str) -> dict[str, Any]:
    """Minimal YAML subset: `key: value`, `key: [a, b]`, and dash-list blocks."""
    data: dict[str, Any] = {}
    current_key: Optional[str] = None
    current_list: Optional[List[str]] = None
    for raw_line in fm.splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        stripped = line.lstrip()
        if stripped.startswith("- ") and current_key is not None and current_list is not None:
            current_list.append(_strip_comment(stripped[2:].strip()).strip("\"'"))
            continue
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = _strip_comment(value.strip())
        current_key = key
        current_list = None
        if not value:
            current_list = []
            data[key] = current_list
        elif value.startswith("["):
            data[key] = parse_inline_list(value)
        else:
            data[key] = value.strip("\"'")
    return data


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    fm, body = split_frontmatter(text)
    return parse_frontmatter_mapping(fm), body
