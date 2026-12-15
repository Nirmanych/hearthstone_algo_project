"""Unit tests for the pure-Python Hearthstone deckstring codec."""

from __future__ import annotations

import base64
import unittest

from src.data.deckstrings import (
    DeckFormat,
    DeckstringError,
    DecodedDeck,
    decode_deckstring,
    encode_deckstring,
    extract_deckstring,
)


class DeckstringsTests(unittest.TestCase):
    def test_roundtrip_standard_deck(self) -> None:
        original = DecodedDeck(
            format=DeckFormat.STANDARD,
            heroes=[637],  # Jaina Proudmoore
            cards={
                69566: 1,
                102418: 2,
                102419: 1,
                999999: 3,  # n-copy section
            },
        )
        encoded = encode_deckstring(original)
        decoded = decode_deckstring(encoded)
        self.assertEqual(decoded, original)

    def test_roundtrip_with_sideboards(self) -> None:
        original = DecodedDeck(
            format=DeckFormat.WILD,
            heroes=[7],
            cards={
                90749: 1,  # E.T.C., Band Manager
                69566: 1,  # Zilliax Deluxe 3000
                1001: 2,
            },
            sideboards={
                90749: {2001: 1, 2002: 2, 2003: 3},
                69566: {3001: 1},
            },
        )
        encoded = encode_deckstring(original)
        decoded = decode_deckstring(encoded)
        self.assertEqual(decoded, original)

    def test_whitespace_and_missing_padding(self) -> None:
        deck = DecodedDeck(
            format=DeckFormat.STANDARD,
            heroes=[637],
            cards={69566: 1, 102418: 2},
        )
        encoded = encode_deckstring(deck)
        unpadded = encoded.rstrip("=")
        decoded = decode_deckstring(f"  {unpadded}\n")
        self.assertEqual(decoded, deck)

    def test_extract_deckstring_from_blizzard_export(self) -> None:
        deck = DecodedDeck(
            format=DeckFormat.STANDARD,
            heroes=[637],
            cards={69566: 1, 102418: 2},
        )
        encoded = encode_deckstring(deck)
        export_text = (
            "### Rainbow Mage\n"
            "# Class: Mage\n"
            "# Format: Standard\n"
            f"{encoded}\n"
            "# To use this deck, copy it to your clipboard\n"
        )
        self.assertEqual(extract_deckstring(export_text), encoded)

    def test_invalid_inputs_raise_deckstring_error(self) -> None:
        with self.assertRaises(DeckstringError):
            decode_deckstring("")
        with self.assertRaises(DeckstringError):
            decode_deckstring("not_valid_base64!!!")
        # Bad reserved byte (1 instead of 0)
        bad_reserved = base64.b64encode(bytes([1, 1, 2, 0, 0, 0, 0])).decode("ascii")
        with self.assertRaises(DeckstringError):
            decode_deckstring(bad_reserved)
        # Unsupported version (2 instead of 1)
        bad_version = base64.b64encode(bytes([0, 2, 2, 0, 0, 0, 0])).decode("ascii")
        with self.assertRaises(DeckstringError):
            decode_deckstring(bad_version)


if __name__ == "__main__":
    unittest.main()
