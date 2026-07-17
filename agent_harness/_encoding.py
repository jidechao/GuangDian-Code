"""Auto-detect file / subprocess encoding for Windows Chinese environments.

Most source files are UTF-8, but Windows users frequently have GBK-encoded
files (legacy projects, Notepad defaults, exported data). These helpers try
common encodings in order so file reads and subprocess output never crash
on encoding mismatches.
"""


def decode_bytes_auto(raw: bytes) -> str:
    """Decode bytes trying common encodings in order.

    Order: utf-8-sig (BOM) -> utf-8 -> gbk -> latin-1 (never fails).
    Normalizes \r\n and lone \r to \n (universal newlines).
    """
    for enc in ("utf-8-sig", "utf-8", "gbk", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_text_auto(path: str) -> str:
    """Read a file with automatic encoding detection."""
    with open(path, "rb") as f:
        raw = f.read()
    return decode_bytes_auto(raw)