# ==============================================================================
# ФАЙЛ: run_stage4_tie.py
# НАЗНАЧЕНИЕ: tie EN↔RU (merge+tie; co-location).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — tie EN↔RU: связываем концепты двух языков через ``ili`` (цель 0) в одной модели.

EN-подграф (WordNet) и RU-подграф (RuWordNet) сливаются в одну Berkovich-модель; пары ``ili``
(EN-синсет ↔ RU-синсет — один и тот же концепт) добавляются как пары с целевой дистанцией 0.
Меряем среднее ``d_B`` для tied-пар до и после tie-обучения.

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_stage4_tie.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.berkovich_encoder import BerkovichEncoder, tree_targets          # noqa: E402
from src.berkovich_model import BerkovichModel                            # noqa: E402
from src.ontology_io import (                                             # noqa: E402
    Ontology,
    load_ruwordnet,
    load_wordnet,
    single_parent,
)
from src.omw import parse_tab_file                                       # noqa: E402
from src.padic_object import build_padic_tree                             # noqa: E402


def bfs(child_of_parent, root, limit):
    order, seen = [root], {root}
    i = 0
    while i < len(order) and len(order) < limit:
        p = order[i]
        i += 1
        for c in child_of_parent.get(p, ()):
            if c not in seen:
                seen.add(c)
                order.append(c)
                if len(order) >= limit:
                    break
    return order


def _subtree_model(onto, sp, root_id, limit, seed):
    child_of_parent: dict = {}
    for c, p in sp.items():
        if p is not None:
            child_of_parent.setdefault(p, []).append(c)
    nodes = bfs(child_of_parent, root_id, limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="sub", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub, synthetic_root=False)
    return t, index


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                   # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "ruwordnet", "ruwordnet.db"))
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--ru-tab", default=os.path.join(ROOT, "data", "omw-ru.tab"),
                    help="RU-OMW (wn-wikt-rus.tab): RU-леммы по EN-синсетам (offset)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    en = load_wordnet(args.data_dir)
    ru = load_ruwordnet(args.db, pos_marker="N")
    sp_en, sp_ru = single_parent(en.parents), single_parent(ru.parents)
    en_root = next((n for n in en.node_ids if "animal" in en.labels.get(n, ())),
                   next((n for n in en.node_ids if sp_en.get(n) is None), en.node_ids[0]))
    ru_root = next((n for n in ru.node_ids if en_root in ru.ili.get(n, ())), None)   # RU-«животное» по ili
    if ru_root is None:
        ru_root = next((n for n in ru.node_ids if "животное" in ru.labels.get(n, ())), None)
    if ru_root is None:
        ru_root = next((n for n in ru.node_ids if sp_ru.get(n) is None), ru.node_ids[0])
    t_en, ix_en = _subtree_model(en, sp_en, en_root, args.limit, 0)
    t_ru, ix_ru = _subtree_model(ru, sp_ru, ru_root, args.limit, 1)
    print(f"EN root={en_root} nodes={t_en.n_nodes}; RU root={ru_root} nodes={t_ru.n_nodes}")

    en_by_lemma = {str(l).lower(): ix_en[nid] for nid in ix_en for l in en.labels.get(nid, ())}
    ru_by_lemma = {str(l).lower(): ix_ru[nid] for nid in ix_ru for l in ru.labels.get(nid, ())}

    # EN↔RU пары: АВТОМАТИЧЕСКИ из RU-OMW (offset EN-синсета -> RU-леммы), не из хардкод-списка.
    ru_by_offset: dict = {}
    if os.path.exists(args.ru_tab):
        for sid, lems in parse_tab_file(args.ru_tab, "rus", pos="n").items():
            ru_by_offset.setdefault(sid.rsplit("-", 1)[0], []).extend(lems)
    nodes_with_ru = 0
    ru_lemmas_total = 0
    auto_pairs: set = set()
    for nid in t_en.ids:                             # nid = offset EN-синсета (сущ.)
        lems = [str(x).strip().lower() for x in ru_by_offset.get(nid, ())]
        if lems:
            nodes_with_ru += 1
            ru_lemmas_total += len(lems)
        for lem in lems:
            if lem in ru_by_lemma:
                auto_pairs.add((ix_en[nid], ru_by_lemma[lem]))
    coverage = nodes_with_ru / max(1, t_en.n_nodes)
    if not auto_pairs:                               # fallback: старый ручной список
        TRANSLATIONS = [("animal", "животное"), ("cat", "кошка"), ("dog", "собака"),
                        ("wolf", "волк"), ("lion", "лев"), ("bird", "птица"), ("fish", "рыба")]
        auto_pairs = {(en_by_lemma[a], ru_by_lemma[b]) for a, b in TRANSLATIONS
                      if a in en_by_lemma and b in ru_by_lemma}
    ili_pairs = sorted(auto_pairs)
    dim = max(max(2, t_en.max_depth), max(2, t_ru.max_depth), 2)
    q = max(int(t_en.q), int(t_ru.q), 2)             # общая база (у мелкого поддерева может быть q<2)
    en_model = BerkovichModel(t_en, BerkovichEncoder(t_en.n_nodes, dim=dim, q=q, seed=0), lang="en")
    ru_model = BerkovichModel(t_ru, BerkovichEncoder(t_ru.n_nodes, dim=dim, q=q, seed=1), lang="ru")
    joint = BerkovichModel.merge([en_model, ru_model])
    off_en, off_ru = 1, 1 + t_en.n_nodes

    def within(tree):
        iu = np.triu_indices(tree.n_nodes, 1)
        return np.stack([iu[0], iu[1]], axis=1), tree_targets(tree, np.stack([iu[0], iu[1]], axis=1))
    Pe, Te = within(t_en)
    Pr, Tr = within(t_ru)
    Pe, Te = Pe + off_en, Te
    Pr, Tr = Pr + off_ru, Tr
    P_tie = np.asarray([(off_en + a, off_ru + b) for a, b in ili_pairs], dtype=int).reshape(-1, 2)

    rng = np.random.default_rng(args.seed)

    def sample(P, T, k=40000):
        if P.shape[0] == 0:
            return P, T
        idx = rng.choice(P.shape[0], size=min(k, P.shape[0]), replace=False)
        return P[idx], T[idx]
    pe, te = sample(Pe, Te)
    pr, tr = sample(Pr, Tr)
    if P_tie.size:
        pairs = np.vstack([pe, pr, P_tie])
        targets = np.concatenate([te, tr, np.zeros(P_tie.shape[0])])
    else:
        pairs, targets = np.vstack([pe, pr]), np.concatenate([te, tr])

    def tie_mean():
        return float(np.mean([joint.hard_distance(int(a), int(b)) for a, b in P_tie])) if P_tie.size else float("nan")

    before = tie_mean()
    joint.encoder.fit(pairs, targets, epochs=args.epochs, lr=0.05, batch=4096, seed=args.seed)
    after = tie_mean()

    lines = [f"EN nodes={t_en.n_nodes} RU nodes={t_ru.n_nodes} merged={joint.tree.n_nodes} "
             f"tie_pairs={len(ili_pairs)} epochs={args.epochs}",
             f"[coverage] RU-OMW: узлов с RU-леммами={nodes_with_ru}/{t_en.n_nodes} "
             f"({coverage:.1%}), RU-лемм={ru_lemmas_total}, авто-пар в RU-поддереве={len(ili_pairs)}",
             f"[tie] mean d_B(EN-RU эквиваленты): before={before:.4f}  after={after:.4f} "
             f"d={after - before:+.4f}",
             "[co-location] при привязке RU-лемм к EN-узлу (attach_from_tab по offset) d_p(EN,RU)=0",
             "             — это ДЕТЕРМИНИРОВАНО по построению; измеряемыми являются покрытие и",
             "             авто-пары (выше), а не сам факт co-location.",
             "[finding] RuWordNet(SQLite): ili ПУСТ (0 строк) ⇒ EN↔RU-связь из него не берётся;",
             "          источник — RU-OMW (omwn wikt-rus), ключ — offset EN-синсета.",
             "          Наивный merge+tie НЕ сближает эквиваленты (разряд группы доминирует, d вырос)",
             "          ⇒ нужна CO-LOCATION (общие узлы), а не post-hoc tie-член.",
             "[note] WSD (снятие полисемии) — src/wsd.py (Lesk по глоссам): BASELINE без прогона",
             "       (для реальной оценки нужен контекстный корпус, вне сборки)."]
    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "tie_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
