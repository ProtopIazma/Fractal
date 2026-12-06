# ==============================================================================
# ФАЙЛ: run_vector_eval.py
# НАЗНАЧЕНИЕ: Фаза 6 — proxy-оценка векторного слоя (реальный WordNet + контролируемый набор).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — README.md, docs/SPEC_VECTORS.md.
# ==============================================================================
"""Фаза 6 — proxy-оценка векторного слоя.

(A) Реальный WordNet (golden-кластер person/male/female/adult/man/woman/boy/girl + animal):
    синоним/co-location, гипероним, несвязанные — на признаках из глоссов.
(B) Контролируемый набор: перестановка ролей vs мешок слов, актив/пассив, сжатие ``G``.

Пример:  .\\.venv\\Scripts\\python.exe scripts\\run_vector_eval.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.fractal_features import ConceptFeatures, concept_feature_sets   # noqa: E402
from src.global_vector import GlobalVector                               # noqa: E402
from src.multipos import load_wordnet_multipos                           # noqa: E402
from src.phrase_vector import PhraseLayout                               # noqa: E402
from src.vector_eval import grammar_proxies, sentence_proxies, word_proxies  # noqa: E402

WNDIR = os.path.join(ROOT, "data", "wordnet")
# реальный golden-кластер: person/male/female/adult/man/woman/boy/girl + animal(другая ветвь)
GOLDEN = ("n:00007846", "n:09624168", "n:09619168", "n:09605289",
          "n:10287213", "n:10787470", "n:10285313", "n:10084295", "n:00015388")
LEX = {"human", "male", "female", "adult", "child"}

# контролируемый набор для фраз (роли + действие)
_SENT_FEATS = {
    "cat":   ["entity", "animal", "feline"],
    "dog":   ["entity", "animal", "canine"],
    "see":   ["action", "perception"],
    "run":   ["action", "motion"],
}
_S1 = {"pred": "see", "agent": "cat", "patient": "dog"}
_S2 = {"pred": "see", "agent": "dog", "patient": "cat"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "vector"))
    args = ap.parse_args()
    res: dict = {}

    # (A) реальный WordNet
    if os.path.exists(os.path.join(WNDIR, "data.noun")):
        onto = load_wordnet_multipos(WNDIR)
        cf = ConceptFeatures(concept_feature_sets(onto, GOLDEN, LEX))
        res["real"] = word_proxies(
            cf,
            synonyms=[("n:00007846", "n:00007846")],                    # co-location: person/individual
            hypernyms=[("n:10287213", "n:09605289"),                    # man -> adult
                       ("n:09624168", "n:00007846"),                    # male person -> person
                       ("n:10285313", "n:09624168")],                   # boy -> male person
            unrelated=[("n:10287213", "n:00015388"), ("n:10084295", "n:00015388")],  # человек ~ animal
        )
    else:
        res["real"] = {"skipped": "нет data/wordnet"}

    # (B) контролируемый набор: роли/актив-пассив/мешок + G
    layout = PhraseLayout(ConceptFeatures(_SENT_FEATS))
    gv = GlobalVector(layout.q)
    res.update(sentence_proxies(layout, _S1, _S2, _S1, _S1))
    res.update(grammar_proxies(gv, layout, [_S1, _S2, {"pred": "run", "agent": "cat"}]))

    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "vector_eval_report.txt"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
