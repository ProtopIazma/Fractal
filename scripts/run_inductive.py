# ==============================================================================
# ФАЙЛ: run_inductive.py
# НАЗНАЧЕНИЕ: Индукция word→адрес: char vs char+gloss на отложенных леммах.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Stage 4 — индуктивный энкодер: слово (в т.ч. НЕ из онтологии) -> позиция на дереве Берковича.

Учит ``word -> (θ, ℓ)`` на символьных n-граммах лемм онтологии, затем размещает НОВЫЕ слова
(ближайший узел по метрике ``d_B`` — без зависимости от порядка детей) и сравнивает с истинным
узлом на отложенных леммах. Сплит — **по узлам** (``--split node``): все леммы узла в одном
сплите, иначе утечка (леммы одного синсета делят цель и глоссу).

Пример:
    .\\.venv\\Scripts\\python.exe scripts\\run_inductive.py --root animal --limit 1000 --epochs 300
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.berkovich_line import center_diff_level                        # noqa: E402
from src.inductive_encoder import InductiveEncoder                      # noqa: E402
from src.ontology_io import Ontology, load_wordnet, single_parent      # noqa: E402
from src.padic_object import build_padic_tree                          # noqa: E402


def bfs_subgraph(child_of_parent, root, limit):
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


def _address(theta, level, q, dim):
    """Адрес точки ``(θ, ℓ)``: ``rint(θ[:round(ℓ)]) mod q``."""
    length = max(0, min(int(round(float(level))), int(dim)))
    return tuple(int(x) % int(q) for x in np.rint(np.asarray(theta)[:length]).astype(int))


def node_order(tree, theta, level, q, dim):
    """Узлы, отсортированные по метрике ``d_B`` к точке ``(θ, ℓ)`` (ближайший — первым)."""
    a = _address(theta, level, q, dim)
    lv = float(level)
    ds = []
    for i in range(tree.n_nodes):
        j = min(lv, float(tree.depth(i)), float(center_diff_level(a, tree.address(i))))
        ds.append((lv - j) + (float(tree.depth(i)) - j))
    return [i for i in sorted(range(tree.n_nodes), key=lambda i: ds[i])]


def nearest_node(tree, theta, level, q, dim):
    """Ближайший узел по метрике ``d_B`` (без зависимости от порядка детей)."""
    return node_order(tree, theta, level, q, dim)[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "wordnet"))
    ap.add_argument("--root", default="animal")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--level", type=int, default=2, help="уровень категории для метрики")
    ap.add_argument("--split", choices=("node", "lemma"), default="node",
                    help="сплит по узлам (group, честно) или по леммам (утечка по узлу/глоссе)")
    ap.add_argument("--morph", action="store_true", help="морфологические токены (аффиксы/компаунды)")
    ap.add_argument("--semantic", choices=("hash", "glossvec", "glove"), default="hash",
                    help="hash: BoW глоссы; glossvec: свои векторы из глосс; glove: внешний .txt (плагин)")
    ap.add_argument("--sem-components", type=int, default=48, help="размерность SVD-векторов")
    ap.add_argument("--glove-path", default=None,
                    help="путь к внешним векторам (glove.6B.100d.txt); по умолчанию ~/.cache/embeddings/")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    onto = load_wordnet(args.data_dir)
    sp = single_parent(onto.parents)
    child_of_parent: dict = {}
    for c, p in sp.items():
        if p is not None:
            child_of_parent.setdefault(p, []).append(c)
    roots = [n for n in onto.node_ids if sp.get(n) is None]
    if args.root in sp:
        root_id = args.root
    else:
        key = args.root.lower()
        cands = sorted(n for n in onto.node_ids
                       if any(key in w for w in onto.labels.get(n, ())))
        root_id = cands[0] if cands else (roots[0] if roots else onto.node_ids[0])
    nodes = bfs_subgraph(child_of_parent, root_id, args.limit)
    index = {nid: i for i, nid in enumerate(nodes)}
    sub = Ontology(name="in", node_ids=tuple(nodes),
                   labels={nid: onto.labels.get(nid, ()) for nid in nodes},
                   parents={nid: tuple(p for p in [sp.get(nid)] if p in index) for nid in nodes})
    t = build_padic_tree(sub, synthetic_root=False)
    dim, q = max(2, t.max_depth), t.q

    # (лемма -> узел) обучающие пары
    rows = []
    for i in range(t.n_nodes):
        nid = t.ids[i]
        addr = t.address(i)
        p = np.zeros(dim)
        p[:len(addr)] = addr
        gloss = onto.glosses.get(nid, "")
        for lem in t.labels.get(nid, ()):
            lem = str(lem).strip().lower()
            if lem and lem.isalpha():
                rows.append((lem, i, p.copy(), float(t.depth(i)), gloss))
    rng = np.random.default_rng(args.seed)
    nodes_seen = sorted({r[1] for r in rows})
    if args.split == "node":
        perm = rng.permutation(len(nodes_seen))
        n_test_nodes = max(1, int(0.2 * len(nodes_seen)))
        test_nodes = {nodes_seen[int(k)] for k in perm[:n_test_nodes]}
        test = [r for r in rows if r[1] in test_nodes]
        train = [r for r in rows if r[1] not in test_nodes]
    else:
        perm = rng.permutation(len(rows))
        n_test = max(1, int(0.2 * len(rows)))
        test = [rows[k] for k in perm[:n_test]]
        train = [rows[k] for k in perm[n_test:]]
    words = [r[0] for r in train]
    theta_t = np.stack([r[2] for r in train])
    level_t = np.array([r[3] for r in train])

    train_glosses = [r[4] for r in train]
    vectors = None
    if args.semantic == "glossvec":
        from src.semantic_vectors import GlossVectors

        vectors = GlossVectors(n_components=args.sem_components, seed=args.seed).fit(train_glosses)
    elif args.semantic == "glove":
        from src.embeddings import DEFAULT_GLOVE_PATH, WordVectors

        path = args.glove_path or DEFAULT_GLOVE_PATH
        wv = WordVectors().load(path)
        if wv.dim == 0:
            print(f"[warn] внешние векторы не найдены ({path}) -> откат на символьные признаки")
            args.semantic = "hash"
        else:
            vectors = wv

    enc_c = InductiveEncoder(dim, q=q, n_features=2048, hidden=64, seed=args.seed,
                             morph=args.morph)
    enc_c.fit(words, theta_t, level_t, epochs=args.epochs, lr=0.05, batch=1024, seed=args.seed)
    enc_s = InductiveEncoder(dim, q=q, n_features=2048, hidden=64, seed=args.seed,
                             morph=args.morph, semantic=args.semantic, vectors=vectors)
    enc_s.fit(words, theta_t, level_t,
              glosses=None if vectors is not None else train_glosses,
              epochs=args.epochs, lr=0.05, batch=1024, seed=args.seed)
    sem_dim = 0 if vectors is None else int(vectors.dim)
    sem_cov = vectors.coverage([r[0] for r in test]) if vectors is not None else float("nan")

    def evaluate(data, enc, use_gloss):
        node_acc, cat_acc, n_cat = 0, 0, 0
        r5, r10 = 0, 0
        per_node: dict = {}
        for lem, true_i, _, _, gl in data:
            theta, level = enc.predict(lem, gl if use_gloss else None)
            order = node_order(t, theta, level, q, dim)
            pred_i = int(order[0])
            ok = int(pred_i == true_i)
            node_acc += ok
            r5 += int(true_i in order[:5])
            r10 += int(true_i in order[:10])
            per_node.setdefault(true_i, []).append(ok)
            if t.depth(true_i) >= args.level:
                n_cat += 1
                pl = min(args.level, t.depth(pred_i))
                cat_acc += int(t.ancestor_at_level(pred_i, pl)
                               == t.ancestor_at_level(true_i, args.level))
        macro = float(np.mean([np.mean(v) for v in per_node.values()])) if per_node else 0.0
        n = max(len(data), 1)
        return (node_acc / n, cat_acc / max(n_cat, 1), macro, len(data), r5 / n, r10 / n)

    (tc_node, tc_cat, tc_macro, _, tc_r5, tc_r10) = evaluate(test, enc_c, False)   # орфография
    (ts_node, ts_cat, ts_macro, _, ts_r5, ts_r10) = evaluate(test, enc_s, True)    # + глосса (IDF)

    # базовая линия: самая частая категория уровня L среди train (интерпретация cat-acc)
    from collections import Counter

    cnt = Counter(t.ancestor_at_level(i, args.level) for _, i, _, lv, _ in train
                  if t.depth(i) >= args.level)
    maj = cnt.most_common(1)[0][0] if cnt else None
    n_cat_all, maj_ok = 0, 0
    for _, i, _, lv, _ in test:
        if t.depth(i) >= args.level:
            n_cat_all += 1
            maj_ok += int(t.ancestor_at_level(i, args.level) == maj)
    maj_acc = maj_ok / max(1, n_cat_all)
    probes = {w: t.ids[nearest_node(t, *enc_s.predict(w), q, dim)]
              for w in ["kitten", "puppy", "calf", "dog", "spider", "eagles"]}

    lines = [
        f"root={root_id} nodes={t.n_nodes} dim={dim} q={q} lemmas={len(rows)} "
        f"(split={args.split} train={len(train)} test={len(test)} "
        f"test_nodes={len({r[1] for r in test})}) epochs={args.epochs}",
        f"[char]       node-acc={tc_node:.3f} (macro {tc_macro:.3f})  "
        f"cat-acc(level {args.level})={tc_cat:.3f}  recall@5={tc_r5:.3f} recall@10={tc_r10:.3f}",
        f"[char+gloss] node-acc={ts_node:.3f} (macro {ts_macro:.3f})  "
        f"cat-acc(level {args.level})={ts_cat:.3f}  recall@5={ts_r5:.3f} recall@10={ts_r10:.3f}",
        f"[semantic] mode={args.semantic} dim={sem_dim} coverage(test-слов)={sem_cov:.3f} "
        f"(корпус — глоссы ТОЛЬКО train-узлов)",
        f"             dnode={ts_node - tc_node:+.3f}  dcat={ts_cat - tc_cat:+.3f}",
        f"[baseline] majority-category (level {args.level}) = {maj_acc:.3f} "
        f"({maj} на {n_cat_all} тест-узлах) — уровень «шанса» для cat-acc;",
        f"           cat-acc выше baseline? char={tc_cat >= maj_acc}, gloss={ts_cat >= maj_acc}",
        f"[protocol] сплит {args.split}: при split=node все леммы узла в одном сплите —",
        f"           честная оценка обобщения; split=lemma даёт утечку по узлу/глоссе.",
        f"[limit] глосса даёт СЕМАНТИКУ (слова определения), но известна лишь для слов онтологии;",
        f"        для принципиально НОВЫХ слов остаётся орфография.",
        f"[probe] " + ", ".join(f"{w}->{p}" for w, p in probes.items()),
    ]
    out_dir = os.path.join(ROOT, "results", "stage4")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "inductive_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"report -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
