"""Batch-translate script files into Retrotranslate's SQLite TranslationCache.

Sends batches of dialogue lines from extracted script files to the configured
local OpenAI-compatible LLM (``RT_LLM_BASE_URL`` / ``RT_TEXT_MODEL``) with
rolling scene context, storing every ``(rom_hash, source_text)`` translation
in ``profiles/translations.db`` for instant 0ms lookups during live play.

Examples::

    # Preview extracted lines without calling the LLM:
    python backend/batch_translate.py temptranslate/DTOY/DT001.S \\
        --rom-hash 9413200375C344E08C2F7D0D2962F762ED61BF18 --encoding jis_le --dry-run

    # Batch-translate into profiles/translations.db (skips already-cached lines):
    python backend/batch_translate.py temptranslate/DTOY/DT001.S \\
        --rom-hash 9413200375C344E08C2F7D0D2962F762ED61BF18 --encoding jis_le \\
        --batch-size 20 --resume
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.llm import LLMConfig, TranslationCache, extract_json, make_client  # noqa: E402
from app.memory import (  # noqa: E402
    ProfileStore,
    decode_alicesoft_sjis,
    decode_jis_be,
    decode_jis_le,
    decode_pc98_tvram,
)

BATCH_SYSTEM = (
    "You are a retro-game translator. You will receive a JSON object mapping "
    "string IDs ('0', '1', ...) to consecutive Japanese dialogue lines from a "
    "single scene. Translate EVERY entry into natural English using the "
    "surrounding lines for continuity and the glossary for names. Never merge "
    "two IDs together. Return ONLY a JSON object with the same ID keys: "
    '{"translations": {"0": "...", "1": "..."}}'
)


def decode_script_bytes(raw: bytes, encoding: str) -> str:
    """Decode raw script bytes using *encoding*."""
    if encoding == "alicesoft_sjis":
        return decode_alicesoft_sjis(raw)
    if encoding == "jis_le":
        return decode_jis_le(raw)
    if encoding == "jis_be":
        return decode_jis_be(raw)
    if encoding == "pc98_tvram":
        return decode_pc98_tvram(raw)
    enc = "cp932" if encoding == "shift_jis" else encoding
    return raw.decode(enc, errors="ignore").replace("\x00", "\n")


_SENTENCE_END = ("。", "！", "？", "!", "?", "」", "』", "）", ")")


def split_lines(
    text: str,
    *,
    group: int = 1,
    min_len: int = 2,
    group_wrapped: bool = False,
    wrap_width: int = 34,
    max_group: int = 4,
) -> list[str]:
    """Split decoded script text into non-empty dialogue entries.

    Strips standalone ASCII control markers (e.g. ``v``, ``!``, ``#``) and
    trailing ``#``/``$``/``@`` box-end markers.

    * When *group_wrapped* is True, consecutive lines are merged into a single
      entry until a line ends with sentence/quote punctuation and is shorter
      than *wrap_width*, or *max_group* lines have been collected.
    * Otherwise, when *group* > 1, joins every *group* consecutive lines.
    """
    raw_lines = [line.strip() for line in text.replace("\r\n", "\n").splitlines()]
    cleaned: list[str] = []
    for line in raw_lines:
        s = line.lstrip("!v#$@ \t\u3000").rstrip("#$@ \t\u3000")
        if len(s) >= min_len:
            cleaned.append(s)
    if group_wrapped:
        entries: list[str] = []
        buf: list[str] = []
        for s in cleaned:
            buf.append(s)
            is_end = s.endswith(_SENTENCE_END) and len(s) < wrap_width
            if is_end or len(buf) >= max(1, max_group):
                entries.append("\n".join(buf))
                buf = []
        if buf:
            entries.append("\n".join(buf))
        return entries
    if group <= 1:
        return cleaned
    return [
        "\n".join(cleaned[i : i + group])
        for i in range(0, len(cleaned), group)
    ]


async def translate_batch(
    client: Any,
    cfg: LLMConfig,
    lines: list[str],
    *,
    context: list[str] | None = None,
    glossary: dict[str, str] | None = None,
    custom_prompt: str | None = None,
    temperature: float = 0.1,
) -> list[str]:
    """Translate a batch of consecutive *lines* with shared scene context."""
    ctx_block = "\n".join(f"- {c}" for c in (context or [])[-8:]) or "(none)"
    gl_block = "\n".join(f"{k} = {v}" for k, v in (glossary or {}).items()) or "(none)"
    extra = (
        f"\n\nAdditional instructions:\n{custom_prompt.strip()}"
        if custom_prompt and custom_prompt.strip()
        else ""
    )
    payload = json.dumps(
        {str(idx): line for idx, line in enumerate(lines)},
        ensure_ascii=False,
        indent=2,
    )
    user = (
        f"Recent context:\n{ctx_block}\n\n"
        f"Glossary:\n{gl_block}{extra}\n\n"
        f"Translate these {len(lines)} ID-keyed entries (keep every ID key):\n{payload}"
    )
    resp = await client.chat.completions.create(
        model=cfg.text_model,
        messages=[
            {"role": "system", "content": BATCH_SYSTEM},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max(512, len(lines) * 160),
        extra_body=cfg.extra_body or None,
    )
    obj = extract_json(resp.choices[0].message.content)
    items = obj.get("translations")
    if isinstance(items, dict):
        return [
            str(items[str(i)]).strip() if str(i) in items else ""
            for i in range(len(lines))
        ]
    if isinstance(items, list) and len(items) == len(lines):
        return [str(x).strip() for x in items]
    raise ValueError(
        f"expected {len(lines)} ID-keyed translations, got {type(items).__name__} "
        f"(len={len(items) if isinstance(items, (list, dict)) else 'n/a'})"
    )


async def run_batch(args: argparse.Namespace) -> int:
    paths: list[Path] = []
    missing: list[str] = []
    for raw_arg in args.files:
        if glob.has_magic(raw_arg):
            matched = sorted(Path(m) for m in glob.glob(raw_arg))
            if matched:
                paths.extend(matched)
            else:
                missing.append(raw_arg)
        else:
            p = Path(raw_arg)
            if p.exists():
                paths.append(p)
            else:
                missing.append(raw_arg)
    if missing:
        print(f"FAIL: missing file(s): {', '.join(missing)}")
        return 1

    store = ProfileStore(REPO_ROOT / "profiles")
    profile = store.load(args.rom_hash) if args.rom_hash else {}
    glossary = profile.get("glossary") if isinstance(profile.get("glossary"), dict) else {}
    custom_prompt = (
        args.prompt
        if args.prompt is not None
        else (profile.get("custom_prompt") if isinstance(profile.get("custom_prompt"), str) else "")
    )

    all_entries: list[tuple[Path, list[str]]] = []
    total_lines = 0
    for path in paths:
        decoded = decode_script_bytes(path.read_bytes(), args.encoding)
        lines = split_lines(
            decoded,
            group=args.group,
            min_len=args.min_len,
            group_wrapped=getattr(args, "group_wrapped", False),
            wrap_width=getattr(args, "wrap_width", 34),
            max_group=getattr(args, "max_group", 4),
        )
        if args.limit is not None:
            remaining = max(0, args.limit - total_lines)
            lines = lines[:remaining]
        all_entries.append((path, lines))
        total_lines += len(lines)
        print(f"{path.name}: {len(lines)} line(s)")

    if args.dry_run:
        print(f"Dry run complete: {total_lines} total line(s) across {len(paths)} file(s).")
        return 0

    if not args.rom_hash:
        print("FAIL: --rom-hash is required when writing to the translation cache.")
        return 1

    cfg = LLMConfig.from_env()
    client = make_client(cfg)
    cache = TranslationCache(args.db)
    stored = 0
    skipped = 0
    try:
        for path, lines in all_entries:
            context: list[str] = []
            pending: list[str] = []
            for line in lines:
                if args.resume and cache.get(args.rom_hash, line) is not None:
                    skipped += 1
                    continue
                pending.append(line)
            if not pending:
                print(f"{path.name}: all lines already cached.")
                continue

            for i in range(0, len(pending), args.batch_size):
                chunk = pending[i : i + args.batch_size]
                try:
                    trs = await translate_batch(
                        client,
                        cfg,
                        chunk,
                        context=context,
                        glossary=glossary,
                        custom_prompt=custom_prompt,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"WARN: {path.name} batch {i + 1}..{i + len(chunk)} failed: {exc}"
                    )
                    continue
                for src, tr in zip(chunk, trs):
                    if tr:
                        cache.put(args.rom_hash, src, tr, None)
                        stored += 1
                        context.append(tr)
                print(
                    f"[{path.name}] cached {i + len(chunk)}/{len(pending)} "
                    f"(total stored={stored}, skipped={skipped})"
                )
    finally:
        cache.close()

    print(f"Done: stored={stored}, skipped={skipped}, db={args.db}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="Extracted script file(s) to translate")
    parser.add_argument("--rom-hash", default="", help="ROM hash key in profiles/translations.db")
    parser.add_argument(
        "--encoding",
        choices=(
            "alicesoft_sjis",
            "jis_le",
            "jis_be",
            "pc98_tvram",
            "shift_jis",
            "cp932",
            "euc_jp",
            "utf-8",
        ),
        default="shift_jis",
        help="Source script encoding",
    )
    parser.add_argument("--db", default="profiles/translations.db", help="SQLite cache path")
    parser.add_argument("--batch-size", type=int, default=20, help="Lines per LLM request")
    parser.add_argument("--group", type=int, default=1, help="Join N consecutive lines per cache entry")
    parser.add_argument(
        "--group-wrapped",
        action="store_true",
        help="Merge wrapped screen lines into dialogue boxes using punctuation/width heuristics",
    )
    parser.add_argument(
        "--wrap-width",
        type=int,
        default=34,
        help="Line width threshold for --group-wrapped (lines >= this continue wrapping)",
    )
    parser.add_argument(
        "--max-group",
        type=int,
        default=4,
        help="Maximum lines per merged box when --group-wrapped is enabled",
    )
    parser.add_argument("--min-len", type=int, default=2, help="Ignore lines shorter than this")
    parser.add_argument("--limit", type=int, default=None, help="Cap total lines processed")
    parser.add_argument("--prompt", default=None, help="Override profile custom_prompt")
    parser.add_argument("--resume", action="store_true", help="Skip lines already cached in SQLite")
    parser.add_argument("--dry-run", action="store_true", help="Only decode and count lines")
    args = parser.parse_args()
    return asyncio.run(run_batch(args))


if __name__ == "__main__":
    sys.exit(main())
