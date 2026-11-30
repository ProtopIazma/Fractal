# ==============================================================================
# ФАЙЛ: test_wsd.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты WSD (Lesk): выбор синсета по перекрытию с контекстом."""

from src.wsd import context_words, lesk


def test_context_words():
    assert context_words("The CAT, sat (2) on mats!") == {"the", "cat", "sat", "2", "on", "mats"}


def test_lesk_picks_matching_sense():
    senses = [
        ("bank.finance", "financial institution that accepts deposits and makes loans"),
        ("bank.river", "sloping land beside a river or lake"),
    ]
    sid, sc = lesk("bank", "a financial institution accepts deposits of money", senses)
    assert sid == "bank.finance" and sc > 0
    sid2, _ = lesk("bank", "we walked on the sloping land beside the lake", senses)
    assert sid2 == "bank.river"


def test_lesk_no_overlap_returns_first():
    senses = [("a", "alpha concept"), ("b", "beta concept")]
    sid, sc = lesk("zzz", "qqq", senses)
    assert sid == "a" and sc == 0
