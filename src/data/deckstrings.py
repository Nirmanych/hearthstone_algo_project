"""Pure-Python Hearthstone deckstring decoder and encoder (with sideboard support)."""

from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass, field
from enum import IntEnum

DECKSTRING_VERSION = 1


class DeckFormat(IntEnum):
    """Hearthstone deck format identifiers used in deckstring headers."""

    UNKNOWN = 0
    WILD = 1
    STANDARD = 2
    CLASSIC = 3
    TWIST = 4


class DeckstringError(ValueError):
    """Raised when a deckstring cannot be decoded or encoded."""


@dataclass(frozen=True)
class DecodedDeck:
    """Decoded contents of a Hearthstone deckstring."""

    format: DeckFormat
    heroes: list[int]
    cards: dict[int, int]
    sideboards: dict[int, dict[int, int]] = field(default_factory=dict)


def _read_varint(stream: io.BytesIO) -> int:
    shift = 0
    result = 0
    while True:
        byte_data = stream.read(1)
        if not byte_data:
            raise DeckstringError("Unexpected end of deckstring data while reading varint")
        byte = byte_data[0]
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result
        shift += 7
        if shift > 63:
            raise DeckstringError("Varint overflow in deckstring")


def _write_varint(stream: io.BytesIO, value: int) -> None:
    if value < 0:
        raise DeckstringError(f"Cannot encode negative varint: {value}")
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            stream.write(bytes((byte | 0x80,)))
        else:
            stream.write(bytes((byte,)))
            return


def extract_deckstring(raw_text: str) -> str:
    """Extract the base64 deckstring line from a single string or multi-line Hearthstone export."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    non_comment_lines = [line for line in lines if not line.startswith("#")]
    if not non_comment_lines:
        raise DeckstringError("No deckstring found in input")
    if len(non_comment_lines) == 1:
        return non_comment_lines[0]
    # In multi-line exports without '#' prefixes, the longest non-empty token is the deckstring.
    return max(non_comment_lines, key=len)


def decode_deckstring(deckstring: str) -> DecodedDeck:
    """Decode a Hearthstone Base64 deckstring (version 1, including sideboards)."""
    if not isinstance(deckstring, str):
        raise DeckstringError("Deckstring must be a str")

    cleaned = "".join(deckstring.split())
    if not cleaned:
        raise DeckstringError("Deckstring is empty")

    # Restore missing '=' padding if stripped by copy/paste tools.
    remainder = len(cleaned) % 4
    if remainder == 1:
        raise DeckstringError("Invalid Base64 length in deckstring")
    if remainder:
        cleaned += "=" * (4 - remainder)

    try:
        raw_bytes = base64.b64decode(cleaned, validate=True)
    except binascii.Error as exc:
        raise DeckstringError(f"Invalid Base64 deckstring: {exc}") from exc

    stream = io.BytesIO(raw_bytes)

    reserved = _read_varint(stream)
    if reserved != 0:
        raise DeckstringError(f"Invalid deckstring reserved byte: {reserved} (expected 0)")

    version = _read_varint(stream)
    if version != DECKSTRING_VERSION:
        raise DeckstringError(
            f"Unsupported deckstring version: {version} (expected {DECKSTRING_VERSION})"
        )

    format_raw = _read_varint(stream)
    try:
        deck_format = DeckFormat(format_raw)
    except ValueError as exc:
        raise DeckstringError(f"Unsupported deck format id: {format_raw}") from exc

    num_heroes = _read_varint(stream)
    heroes = [_read_varint(stream) for _ in range(num_heroes)]

    cards: dict[int, int] = {}
    for fixed_count in (1, 2):
        num_entries = _read_varint(stream)
        for _ in range(num_entries):
            card_id = _read_varint(stream)
            cards[card_id] = cards.get(card_id, 0) + fixed_count

    num_nx = _read_varint(stream)
    for _ in range(num_nx):
        card_id = _read_varint(stream)
        count = _read_varint(stream)
        if count <= 0:
            raise DeckstringError(f"Invalid card count {count} for dbfId {card_id}")
        cards[card_id] = cards.get(card_id, 0) + count

    sideboards: dict[int, dict[int, int]] = {}
    if stream.tell() < len(raw_bytes):
        has_sideboards = _read_varint(stream)
        if has_sideboards == 1:
            for fixed_count in (1, 2):
                num_entries = _read_varint(stream)
                for _ in range(num_entries):
                    card_id = _read_varint(stream)
                    owner_id = _read_varint(stream)
                    owner_cards = sideboards.setdefault(owner_id, {})
                    owner_cards[card_id] = owner_cards.get(card_id, 0) + fixed_count

            num_sb_nx = _read_varint(stream)
            for _ in range(num_sb_nx):
                card_id = _read_varint(stream)
                owner_id = _read_varint(stream)
                count = _read_varint(stream)
                if count <= 0:
                    raise DeckstringError(
                        f"Invalid sideboard card count {count} for dbfId {card_id}"
                    )
                owner_cards = sideboards.setdefault(owner_id, {})
                owner_cards[card_id] = owner_cards.get(card_id, 0) + count
        elif has_sideboards != 0:
            raise DeckstringError(f"Unexpected sideboards flag: {has_sideboards}")

    if stream.tell() != len(raw_bytes):
        raise DeckstringError("Trailing unread bytes in deckstring")

    return DecodedDeck(
        format=deck_format,
        heroes=heroes,
        cards=cards,
        sideboards=sideboards,
    )


def encode_deckstring(deck: DecodedDeck) -> str:
    """Encode a DecodedDeck into a canonical Base64 Hearthstone deckstring."""
    stream = io.BytesIO()
    _write_varint(stream, 0)
    _write_varint(stream, DECKSTRING_VERSION)
    _write_varint(stream, int(deck.format))

    heroes = sorted(deck.heroes)
    _write_varint(stream, len(heroes))
    for hero_id in heroes:
        _write_varint(stream, hero_id)

    cards_1x: list[int] = []
    cards_2x: list[int] = []
    cards_nx: list[tuple[int, int]] = []
    for card_id, count in sorted(deck.cards.items()):
        if count <= 0:
            raise DeckstringError(f"Card count must be positive, got {count} for dbfId {card_id}")
        if count == 1:
            cards_1x.append(card_id)
        elif count == 2:
            cards_2x.append(card_id)
        else:
            cards_nx.append((card_id, count))

    _write_varint(stream, len(cards_1x))
    for card_id in cards_1x:
        _write_varint(stream, card_id)

    _write_varint(stream, len(cards_2x))
    for card_id in cards_2x:
        _write_varint(stream, card_id)

    _write_varint(stream, len(cards_nx))
    for card_id, count in cards_nx:
        _write_varint(stream, card_id)
        _write_varint(stream, count)

    if deck.sideboards:
        _write_varint(stream, 1)
        sb_1x: list[tuple[int, int]] = []
        sb_2x: list[tuple[int, int]] = []
        sb_nx: list[tuple[int, int, int]] = []
        for owner_id, sb_cards in sorted(deck.sideboards.items()):
            for card_id, count in sorted(sb_cards.items()):
                if count <= 0:
                    raise DeckstringError(
                        f"Sideboard count must be positive, got {count} for dbfId {card_id}"
                    )
                if count == 1:
                    sb_1x.append((card_id, owner_id))
                elif count == 2:
                    sb_2x.append((card_id, owner_id))
                else:
                    sb_nx.append((card_id, owner_id, count))

        sb_1x.sort()
        sb_2x.sort()
        sb_nx.sort()

        _write_varint(stream, len(sb_1x))
        for card_id, owner_id in sb_1x:
            _write_varint(stream, card_id)
            _write_varint(stream, owner_id)

        _write_varint(stream, len(sb_2x))
        for card_id, owner_id in sb_2x:
            _write_varint(stream, card_id)
            _write_varint(stream, owner_id)

        _write_varint(stream, len(sb_nx))
        for card_id, owner_id, count in sb_nx:
            _write_varint(stream, card_id)
            _write_varint(stream, owner_id)
            _write_varint(stream, count)

    return base64.b64encode(stream.getvalue()).decode("ascii")
