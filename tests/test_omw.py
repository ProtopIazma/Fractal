# ==============================================================================
# ФАЙЛ: test_omw.py
# НАЗНАЧЕНИЕ: (см. docstring ниже)
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Тесты OMW: парсинг .tab и привязка многоязычных лемм к узлам EN-дерева."""

import zipfile

from src.omw import attach_from_tab, attach_multilingual, parse_tab_file, parse_omw_lemmas


def test_attach_keeps_original_lemmas_first(tmp_path):
    """Чужие леммы дописываются в конец: EN-подписи остаются первыми (порядок в ответе)."""
    p = tmp_path / "wn-wikt-rus.tab"
    p.write_text("00015388-n\trus:lemma\tживотное\n", encoding="utf-8")
    labels = {"00015388": ("animal", "animate being")}
    assert attach_from_tab(labels, str(p), "rus", pos="n") == 1
    assert labels["00015388"][:2] == ("animal", "animate being")   # EN — впереди
    assert labels["00015388"][2] == "животное"

    labels2 = {"00015388": ("animal",)}
    attach_multilingual(labels2, _make_zip(tmp_path), ["ita", "fra"])
    assert labels2["00015388"][0] == "animal"
    assert set(labels2["00015388"][1:]) == {"animale", "bestia", "animal", "bete"} - {"animal"}


def test_parse_tab_file_and_pos_filter(tmp_path):
    p = tmp_path / "wn-wikt-rus.tab"
    p.write_text(
        "# Wiktionary\trus\thttp://x\tCC BY-SA\n"
        "00015388-n\trus:lemma\tживотное\n"
        "00015388-n\trus:lemma\tзверь\n"
        "00015388-a\trus:lemma\tживотный\n"        # прилагательное (не берём при pos='n')
        "00001740-a\trus:lemma\tсущность\n",
        encoding="utf-8")
    all_lems = parse_tab_file(str(p), "rus")
    assert "животное" in all_lems["00015388-n"]
    nouns = parse_tab_file(str(p), "rus", pos="n")
    assert set(nouns) == {"00015388-n"}                     # только существительные
    labels = {"00015388": ("animal",)}
    touched = attach_from_tab(labels, str(p), "rus", pos="n")
    assert touched == 1 and "животное" in labels["00015388"]


def _make_zip(tmp_path):
    p = tmp_path / "omw.zip"
    body = (
        "# header\n"
        "00001740-n\tita:lemma\tqualcosa\n"
        "00015388-n\tita:lemma\tanimale\n"
        "00015388-n\tita:lemma\tbestia\n"
        "00015388-n\tita:def\t0\tun animale\n"
        "00015388-n\tfra:lemma\tanimal\n"
    )
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("omw-1.4/ita/wn-data-ita.tab", body)
        zf.writestr("omw-1.4/fra/wn-data-fra.tab",
                    "00015388-n\tfra:lemma\tanimal\n00015388-n\tfra:lemma\tbete\n")
    return str(p)


def test_parse_omw_lemmas(tmp_path):
    z = _make_zip(tmp_path)
    it = parse_omw_lemmas(z, "ita")
    assert set(it["00015388-n"]) == {"animale", "bestia"}      # fra-строка из того же файла не берётся
    assert it["00001740-n"] == ["qualcosa"]


def test_attach_multilingual_adds_aliases(tmp_path):
    z = _make_zip(tmp_path)
    labels = {"00015388": ("animal", "beast"), "00001740": ("entity",)}
    touched = attach_multilingual(labels, z, ["ita", "fra"])
    assert touched == 2
    assert "animale" in labels["00015388"] and "animal" in labels["00015388"]
    assert "bete" in labels["00015388"]                 # из fra
    assert labels["00001740"] == ("entity", "qualcosa")  # добавлен ita-лемма
