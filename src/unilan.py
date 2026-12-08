# ==============================================================================
# ФАЙЛ: unilan.py
# НАЗНАЧЕНИЕ: Сборка unilan — двуязычная (EN↔RU) векторная модель на ОБЩЕМ базисе генераторов.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md §3, docs/SPEC_VECTORS.md.
# ==============================================================================
"""`unilan` — двуязычная (EN↔RU) векторная модель, собранная СЛИЯНИЕМ базисов дифференций.

Дифференции EN и RU отображаются в **общий базис** генераторов по ILI-ключу
``ili:<pos>:<offset>``: слово-EN и слово-RU с тем же ключом получают ОДИН генератор. POS в ключе
обязателен — offset'ы WordNet совпадают между частями речи, и без POS они бы склеивались.
Языколокальные признаки — ``en:<слово>`` / ``ru:<слово>``.

Две настройки (обе — про выравнивание EN↔RU):
* ``pos=None`` — мост по **всем частям речи** (``omw-ru.tab`` содержит n/v/a/r; раньше — только
  существительные ⇒ расширение покрытия);
* ``shared_only=True`` — **нормализация** общего базиса: в вектор идут только общие генераторы
  ``ili:`` (языколокальные отбрасываются) ⇒ эквиваленты становятся ближе.
Языковые модели сохраняются **всегда** (для перевода); ``unilan`` — их общий слой.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from src.cross_align import _shared_gens
from src.fractal_features import concept_feature_sets
from src.semantic_vectors import tokens

__all__ = ["shared_feature_sets", "build_unilan", "ru_word_offsets", "en_word_offsets_pos",
           "UniLan", "build_unilan_concepts"]


def en_word_offsets_pos(en_onto, pos: str = None) -> Dict[str, str]:
    """``{EN-лемма -> '<pos>:<offset>'}`` (POS-квалифицированный ключ; см. ``ili:<pos>:<offset>``)."""
    out: Dict[str, str] = {}
    for nid in en_onto.node_ids:
        if ":" not in nid:
            continue
        pfx, off = nid.split(":", 1)
        if pos is not None and pfx != pos:
            continue
        for lem in en_onto.labels.get(nid, ()):
            w = str(lem).strip().lower()
            if w and w not in out:
                out[w] = f"{pfx}:{off}"
    return out


def ru_word_offsets(ru_tab: str) -> Dict[str, str]:
    """``{RU-лемма -> '<pos>:<offset>'}`` из ``omw-ru.tab`` по **всем** частям речи (n/v/a/r)."""
    from src.omw import parse_tab_file
    out: Dict[str, str] = {}
    for sid, lems in parse_tab_file(ru_tab, "rus", pos=None).items():
        base, _, pfx = sid.rpartition("-")
        key = f"{pfx}:{base}" if base else sid
        for lem in lems:
            out.setdefault(str(lem).strip().lower(), key)
    return out


def _lang_words(onto, ids, word_to_off: Dict[str, str], lang: str):
    """Для ОДНОГО языка: ``(слова_все, слова_только_ili, senses, gens_все, gens_ili)``."""
    lex = set()
    for i in ids:
        lex |= set(tokens(" ".join(onto.labels.get(i, ())) + " " + str(onto.glosses.get(i, ""))))
    fs = concept_feature_sets(onto, ids, lex)
    w_all: Dict[str, set] = {}
    w_sh: Dict[str, set] = {}
    senses: Dict[str, List[str]] = {}
    f_all: Dict[str, List[str]] = {}
    f_sh: Dict[str, List[str]] = {}
    for sid in ids:
        gens = _shared_gens(fs.get(sid, ()), word_to_off, lang)      # 'ili:<pos>:<off>' / '<lang>:w'
        ili = [g for g in gens if g.startswith("ili:")]
        f_all[sid] = gens
        f_sh[sid] = ili
        for lem in onto.labels.get(sid, ()):
            w = str(lem).strip().lower()
            if not w:
                continue
            w_all.setdefault(w, set()).update(gens)
            w_sh.setdefault(w, set()).update(ili)
            senses.setdefault(w, []).append(sid)
    return w_all, w_sh, senses, f_all, f_sh


def _metrics(f_en, f_ru, en_off, ru_off) -> dict:
    """Метрики собранного моста (покрытие, якоря, со-локация) для одного режима."""
    def cov(f):
        gens = {g for gs in f.values() for g in gs}
        return (sum(1 for g in gens if g.startswith("ili:")) / len(gens)) if gens else float("nan")

    common = set(en_off) & set(ru_off)
    shared_ok = 0
    jac: List[float] = []
    for o in common:
        en_ili = {g for g in f_en.get(en_off[o], ()) if g.startswith("ili:")}
        ru_ili = {g for g in f_ru.get(ru_off[o], ()) if g.startswith("ili:")}
        if f"ili:{o}" in en_ili and f"ili:{o}" in ru_ili:
            shared_ok += 1
        union = en_ili | ru_ili
        jac.append((len(en_ili & ru_ili) / len(union)) if union else 0.0)
    n = len(common)
    return {
        "cov_en": cov(f_en), "cov_ru": cov(f_ru),
        "n_anchors": n,
        "frac_anchor_shared": (shared_ok / n) if n else float("nan"),
        "mean_ili_jaccard": (sum(jac) / len(jac)) if jac else float("nan"),
        "frac_colocated": (sum(1 for o in common
                               if set(f_en.get(en_off[o], ())) == set(f_ru.get(ru_off[o], ())))
                           / n) if n else float("nan"),
    }


def shared_feature_sets(en_onto, ru_onto, ru_tab: str, ids_en, ids_ru,
                        pos: str = None, shared_only: bool = False):
    """Общий двуязычный набор признаков-генераторов + смыслы + статистика (обеих мод).

    ``pos`` — фильтр EN по POS (``None`` = все n/v/a/r); ``shared_only`` — оставить только общие
    генераторы ``ili:`` (нормализация базиса). ``stats`` включает под-словари ``full`` и ``shared``
    (метрики обеих мод) — чтобы увидеть эффект нормализации за один прогон.
    """
    en_wo = en_word_offsets_pos(en_onto, pos)
    ru_wo = ru_word_offsets(ru_tab)
    w_en_all, w_en_sh, s_en, f_en_all, f_en_sh = _lang_words(en_onto, ids_en, en_wo, "en")
    w_ru_all, w_ru_sh, s_ru, f_ru_all, f_ru_sh = _lang_words(ru_onto, ids_ru, ru_wo, "ru")

    w_en, f_en = (w_en_sh, f_en_sh) if shared_only else (w_en_all, f_en_all)
    w_ru, f_ru = (w_ru_sh, f_ru_sh) if shared_only else (w_ru_all, f_ru_all)

    feat: Dict[str, Tuple[str, ...]] = {w: tuple(sorted(g)) for w, g in w_en.items()}
    feat.update({w: tuple(sorted(g)) for w, g in w_ru.items()})
    senses: Dict[str, List[str]] = {**s_en, **s_ru}
    sense_feat: Dict[str, List[str]] = {**f_en, **f_ru}

    en_off = {nid: nid for nid in ids_en if ":" in nid}
    ru_off: Dict[str, str] = {}
    for nid in ids_ru:
        for lem in ru_onto.labels.get(nid, ()):
            key = ru_wo.get(str(lem).lower())
            if key:
                ru_off.setdefault(key, nid)
                break

    stats = {
        "n_words_en": len(w_en), "n_words_ru": len(w_ru), "n_words_total": len(feat),
        "mode": "shared" if shared_only else "full",
        "n_ili_generators": len({g for gs in feat.values() for g in gs if g.startswith("ili:")}),
        "full": _metrics(f_en_all, f_ru_all, en_off, ru_off),
        "shared": _metrics(f_en_sh, f_ru_sh, en_off, ru_off),
    }
    return feat, senses, sense_feat, stats


def build_unilan(en_onto, ru_onto, ru_tab: str, ids_en, ids_ru,
                 pos: str = None, mode: str = "onehot", shared_only: bool = False):
    """Собрать двуязычную ``VectorModel`` на общем (EN↔RU) базисе генераторов + статистику."""
    from src.vector_model import VectorModel
    from src.word_vectors import WordVectors

    feat, senses, sense_feat, stats = shared_feature_sets(en_onto, ru_onto, ru_tab,
                                                          ids_en, ids_ru, pos=pos,
                                                          shared_only=shared_only)
    wv = WordVectors.from_features(feat, mode=mode, senses=senses, sense_features=sense_feat)
    return VectorModel.from_features(wv), stats


# ------------------------------------------------------------------------------
# Слой КОНЦЕПТОВ `unilan`: чисто понятийное дерево + языковые переводчики + G над концептами.
# ------------------------------------------------------------------------------

class UniLan:
    """Чисто понятийный слой: КОНЦЕПТЫ (общий ILI-ключ -> общие генераторы) + языковые переводчики.

    * ``concepts`` — ``{concept_key: (generator, ...)}`` — вектор концепта в общем базисе (только
      ``ili:``), БЕЗ поверхностных слов;
    * ``forms`` — ``{concept_key: {'en': [слово], 'ru': [слово]}}`` — переводчики: какие языки/слова
      выражают концепт;
    * ``memory`` (``G``) строится **над концептами** (``PhraseLayout``/``FractalMemory`` по
      ``ConceptFeatures`` концептов) ⇒ фразы/формы языкнонезависимы; перевод = замена концептов на
      словоформы нужного языка.
    """

    def __init__(self, concepts, forms):
        from src.fractal_features import ConceptFeatures
        from src.fractal_memory import FractalMemory
        from src.phrase_vector import PhraseLayout

        self.concepts = {c: tuple(g) for c, g in concepts.items()}
        self.forms = {c: {l: list(ws) for l, ws in d.items()} for c, d in forms.items()}
        self.cf = ConceptFeatures({c: list(g) for c, g in self.concepts.items()}) if self.concepts else None
        self.layout = PhraseLayout(self.cf) if self.cf else None
        self.memory = FractalMemory(self.layout) if self.layout else None       # G над концептами
        self._word2con: Dict[str, Dict[str, List[str]]] = {"en": {}, "ru": {}}
        for c, d in self.forms.items():
            for lang, words in d.items():
                for w in words:
                    self._word2con.setdefault(lang, {}).setdefault(str(w).lower(), []).append(c)

    # ---- доступ ----

    @property
    def n_concepts(self) -> int:
        return len(self.concepts)

    def concept_vector(self, cid: str):
        """Вектор КОНЦЕПТА в общем базисе (``Z_q^D``)."""
        return self.cf.vector(cid) if self.cf else None

    def concepts_of(self, word: str, lang: str = "en") -> List[str]:
        """Концепты поверхностного слова данного языка (переводчик слово -> концепт)."""
        return list(self._word2con.get(lang, {}).get(str(word).lower(), []))

    def forms_of(self, cid: str, lang: str) -> List[str]:
        """Слова данного языка, выражающие концепт (переводчик концепт -> слово)."""
        return list(self.forms.get(cid, {}).get(lang, []))

    def translate(self, word: str, src: str = "ru", dst: str = "en") -> List[str]:
        """Перевод слова через концепты: ``word`` (``src``) -> концепты -> слова (``dst``)."""
        out: set = set()
        for c in self.concepts_of(word, src):
            out.update(self.forms_of(c, dst))
        return sorted(out)

    def roundtrip(self, word: str, src: str = "en", dst: str = "ru", rounds: int = 1) -> List[str]:
        """Многократный перевод туда-сюда: ``src``↔``dst`` ``rounds`` раз (множество слов в ``src``).

        Каждый шаг — объединение переводов текущего набора; набор **монотонно не убывает** (union),
        поэтому дрейф ограничен: процесс сходится к компоненте связности графа слово↔концепт (конечной).
        """
        cur = {str(word).lower()}
        for i in range(int(rounds)):
            a, b = (src, dst) if i % 2 == 0 else (dst, src)
            nxt: set = set()
            for w in cur:
                nxt.update(self.translate(w, a, b))
            cur = nxt
            if not cur:
                break
        return sorted(cur)

    def encode(self, slots: Dict[str, str]):
        """Фраза из КОНЦЕПТОВ (роли -> concept_key) -> вектор (одна для всех языков)."""
        return self.layout.encode(slots)

    # ---- сохранение / загрузка ----

    def save(self, path: str) -> str:
        import json
        import os
        from src.fsutil import sha256_file
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data = {"schema": 1,
                "concepts": {c: list(g) for c, g in self.concepts.items()},
                "forms": {c: {l: list(ws) for l, ws in d.items()} for c, d in self.forms.items()}}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        return sha256_file(path)

    @classmethod
    def load(cls, path: str) -> "UniLan":
        import json
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return cls(d["concepts"], d["forms"])


def build_unilan_concepts(en_onto, ru_onto, ru_tab: str, ids_en, ids_ru, pos: str = None):
    """Собрать слой `unilan`: КОНЦЕПТЫ (общий ILI-ключ) + языковые переводчики + `G` над концептами.

    Концепт = общий ILI-ключ (``<pos>:<offset>``); его вектор — объединение ОБЩИХ генераторов узлов EN
    и RU с этим ключом (языколокальные признаки не входят). Переводчики — ``{слово: [концепт]}`` для
    каждого языка. ``G`` (``UniLan.memory``) строится над концептами ⇒ языкнонзависим.
    Возвращает ``(UniLan, stats)``; ``stats`` включает долю переводимых слов по языкам.
    """
    en_wo = en_word_offsets_pos(en_onto, pos)
    ru_wo = ru_word_offsets(ru_tab)
    _, _, _, _, f_en_sh = _lang_words(en_onto, ids_en, en_wo, "en")
    _, _, _, _, f_ru_sh = _lang_words(ru_onto, ids_ru, ru_wo, "ru")

    concepts: Dict[str, set] = {}
    forms: Dict[str, Dict[str, set]] = {}

    def _add(ckey, gens, lang, words):
        concepts.setdefault(ckey, set()).update(gens)
        bucket = forms.setdefault(ckey, {}).setdefault(lang, set())
        for w in words:
            w = str(w).strip().lower()
            if w:
                bucket.add(w)

    for sid in ids_en:
        _add(sid, f_en_sh.get(sid, ()), "en", en_onto.labels.get(sid, ()))
    for sid in ids_ru:
        key = None
        for lem in ru_onto.labels.get(sid, ()):
            key = ru_wo.get(str(lem).lower())
            if key:
                break
        if key:
            _add(key, f_ru_sh.get(sid, ()), "ru", ru_onto.labels.get(sid, ()))

    concepts = {c: tuple(sorted(g)) for c, g in concepts.items()}
    forms = {c: {l: sorted(ws) for l, ws in d.items()} for c, d in forms.items()}
    ul = UniLan(concepts, forms)

    ru_words = {str(l).strip().lower() for sid in ids_ru for l in ru_onto.labels.get(sid, ())}
    en_words = {str(l).strip().lower() for sid in ids_en for l in en_onto.labels.get(sid, ())}

    def translatable(word, src, dst):
        return any(ul.forms_of(c, dst) for c in ul.concepts_of(word, src))

    stats = {
        "n_concepts": len(concepts),
        "n_concepts_both": sum(1 for d in forms.values() if "en" in d and "ru" in d),
        "n_words_en": len(en_words), "n_words_ru": len(ru_words),
        "frac_ru_translatable": (sum(1 for w in ru_words if translatable(w, "ru", "en"))
                                 / len(ru_words)) if ru_words else float("nan"),
        "frac_en_translatable": (sum(1 for w in en_words if translatable(w, "en", "ru"))
                                 / len(en_words)) if en_words else float("nan"),
        "n_ili_generators": len({g for gs in concepts.values() for g in gs}),
    }
    return ul, stats
