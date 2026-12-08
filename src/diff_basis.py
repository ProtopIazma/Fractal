# ==============================================================================
# ФАЙЛ: diff_basis.py
# НАЗНАЧЕНИЕ: Базис дифференций Δ (обратимая взаимовычислимость: v=u+Δ, v−Δ=u).
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — docs/SPEC_VECTORS.md.
# ==============================================================================
"""Базис дифференций Δ: слова (векторы) взаимовычислимы внутри языка и между языками.

Требование (см. обсуждение этапа): для ISA-ребра ``u → v`` есть ТОЧНАЯ обратимая операция

    v = u + Δ(u→v)        Δ(u→v) = Σ выбранных дифференций
    u = v − Δ(u→v)        (обратная операция)

Этот модуль — **Фаза D0 (диагностика)**: из готовых векторов концептов считает дифференцию
каждого ребра ``δ = v − u`` и проверяет **разложимость** на базис признаков (``own(v)`` — новые
признаки относительно родителя). Даёт честные числа: доля обратимых рёбер и размер базиса Δ.

Дальше (D1/D2): разложение из глоссов (C) + дообучение на обратимость (A) со снапом в ``Z_q``.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np

from src.fractal_vector import FractalVector

__all__ = ["edge_delta", "reversibility_report", "own_features", "decompose_report",
           "build_diff_index", "cluster_diffs", "merged_report",
           "compress_basis", "compression_curve",
           "verify_language", "verify_languages", "language_frame"]


def edge_delta(cf, parent: str, child: str) -> FractalVector:
    """Дифференция ребра ``δ = v_child − v_parent`` (точно, в ``Z_q^D``)."""
    return cf.vector(child) - cf.vector(parent)


def reversibility_report(cf, edges) -> dict:
    """Диагностика разложимости рёбер: ``v = u + δ``, ``δ = Σ own(child)``, ``v − δ = u``.

    ``edges`` — итерируемое ``(parent_concept, child_concept)`` (обычно ISA-рёбра внутри языка).
    Дифференция ребра собирается из **дифференций-признаков** ``own(child)`` (новые признаки
    относительно родителя); проверяется точное равенство ``v == u + Σδ_w`` и обратимость.
    """
    edges = list(edges)
    total = len(edges)
    ok_exact = 0
    sizes: List[int] = []
    for parent, child in edges:
        u = cf.vector(parent)
        v = cf.vector(child)
        own = [w for w in cf.features(child) if w not in set(cf.features(parent))]
        sizes.append(len(own))
        delta = cf.basis.vector(own)
        if u + delta == v:                       # точно в Z_q^D
            ok_exact += 1
    # доля собственных признаков от всех признаков ребёнка (насколько «= родитель + новое»)
    return {"edges": total,
            "exact_frac": (ok_exact / total) if total else float("nan"),
            "own_mean": float(np.mean(sizes)) if sizes else float("nan"),
            "own_max": int(max(sizes)) if sizes else 0}


def own_features(cf, parent: str, child: str) -> List[str]:
    """Собственные дифференции ребра: ``F(child) \\ F(parent)`` (D1/(C): «что глосс добавил»)."""
    return sorted(w for w in cf.features(child) if w not in set(cf.features(parent)))


def decompose_report(cf, edges) -> dict:
    """D1: разложение узлов на дифференции (C): доля «чистого наследования» и базис Δ.

    Для каждого ребра ``u→v``: ``own = F(v) \\ F(u)``; проверяем ``v == u + Σ own`` и
    считаем долю признаков ребёнка, «объяснённых» родителем (``|F(v) ∩ F(u)| / |F(v)|``).
    Возвращает размер базиса Δ (число РАЗЛИЧНЫХ дифференций-генераторов) и метрики.
    """
    edges = list(edges)
    gens: set = set()
    inherit: List[float] = []
    exact = 0
    for parent, child in edges:
        fp, fc = set(cf.features(parent)), set(cf.features(child))
        own = fc - fp
        gens |= own
        inherit.append(len(fp & fc) / len(fc) if fc else 1.0)
        if cf.vector(parent) + cf.basis.vector(sorted(own)) == cf.vector(child):
            exact += 1
    n = len(edges)
    return {"edges": n, "delta_basis": len(gens),
            "exact_frac": (exact / n) if n else float("nan"),
            "inherit_mean": float(np.mean(inherit)) if inherit else float("nan")}


def build_diff_index(feature_sets) -> Tuple[Dict[str, int], np.ndarray]:
    """Корпус дифференций: ``{признак -> столбец}`` и матрица ``X`` (n_рёбер × n_признак).

    ``X[e, w] = 1``, если признак ``w`` входит в дифференцию ребра ``e`` (т.е. ``own``).
    Строка ``e`` — «что добавил глосс» на этом ребре.
    """
    feats = sorted({w for fs in feature_sets.values() for w in fs})
    idx = {w: k for k, w in enumerate(feats)}
    rows = list(feature_sets.values())          # список own-наборов рёбер
    X = np.zeros((len(rows), len(feats)), dtype=np.int8)
    for e, own in enumerate(rows):
        for w in own:
            X[e, idx[w]] = 1
    return idx, X


def _dense_cluster(X: np.ndarray, vocab: List[str], threshold: float) -> Dict[str, str]:
    """Плотный вариант кластеризации (``V×V`` матрица Jaccard).

    Используется только при ``threshold <= 0`` — вырожденном случае, где нужен точный паритет с
    прежним (плотным) поведением. Для ``threshold > 0`` работает быстрый ``cluster_diffs``.
    """
    inter = X.T.astype(np.int32) @ X.astype(np.int32)
    s = X.sum(axis=0).astype(np.int32)
    union = s[:, None] + s[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        jacc = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(jacc, 0.0)
    pairs = np.argwhere(np.triu(jacc, k=1) >= threshold)
    keys: Dict[bytes, List[str]] = {}
    for k in range(X.shape[1]):
        keys.setdefault(X[:, k].tobytes(), []).append(vocab[k])
    inv = {w: min(g) for g in keys.values() for w in g}
    parent = {w: w for w in vocab}

    def find(w):
        while parent[w] != w:
            parent[w] = parent[parent[w]]
            w = parent[w]
        return w

    for a, b in pairs.tolist():
        ra, rb = find(inv.get(vocab[a], vocab[a])), find(inv.get(vocab[b], vocab[b]))
        if ra != rb:
            parent[ra] = rb
    members: Dict[str, List[str]] = {}
    for w in vocab:
        members.setdefault(find(w), []).append(w)
    name = {root: min(g) for root, g in members.items()}
    return {w: name[find(w)] for w in vocab}


def cluster_diffs(X: np.ndarray, vocab: List[str], threshold: float = 0.5) -> Dict[str, str]:
    """D2: слить признаки с корреляцией ``Jaccard ≥ threshold`` в ОДИН генератор.

    Возвращает ``{признак -> имя_генератора}`` (синонимичные дифференции одного смысла →
    один генератор). Имя — лексикографически минимальный член группы (детерминировано).

    Быстро: пары-кандидаты ищутся по **соседству на рёбрах** (два признака с ``Jaccard > 0``
    обязаны встретиться на общем ребре; остальные дают ``0 < threshold``). Так избегается плотная
    ``V×V`` матрица корреляций (``V`` — словарь дифференций — может быть тысячами). Результат
    совпадает с плотным вариантом при ``threshold > 0``.
    """
    n = X.shape[1]
    if n == 0:
        return {}
    if threshold <= 0.0:                        # вырожденный случай (нет в реальном использовании)
        return _dense_cluster(X, vocab, threshold)
    keys: Dict[bytes, List[str]] = {}
    for k in range(n):
        keys.setdefault(X[:, k].tobytes(), []).append(vocab[k])   # одинаковые профили -> одна группа
    inv = {w: min(g) for g in keys.values() for w in g}
    # пересечения — только для пар признаков на общем ребре (прочие дают Jaccard = 0 < threshold)
    by_row: Dict[int, List[int]] = {}
    rows, cols = np.nonzero(X)
    for r, c in zip(rows.tolist(), cols.tolist()):
        by_row.setdefault(int(r), []).append(int(c))
    inter: Dict[tuple, int] = {}
    for cs in by_row.values():
        for i in range(len(cs)):
            a = cs[i]
            for j in range(i + 1, len(cs)):
                b = cs[j]
                key = (a, b) if a < b else (b, a)
                inter[key] = inter.get(key, 0) + 1
    s = X.sum(axis=0).astype(np.int64)
    parent = {w: w for w in vocab}

    def find(w):
        while parent[w] != w:
            parent[w] = parent[parent[w]]
            w = parent[w]
        return w

    for (a, b), iv in inter.items():
        uni = int(s[a]) + int(s[b]) - iv
        if uni <= 0 or (iv / uni) < threshold:
            continue
        ra, rb = find(inv.get(vocab[a], vocab[a])), find(inv.get(vocab[b], vocab[b]))
        if ra != rb:
            parent[ra] = rb
    # имя генератора = лексикографический минимум его группы
    members: Dict[str, List[str]] = {}
    for w in vocab:
        members.setdefault(find(w), []).append(w)
    name = {root: min(g) for root, g in members.items()}
    return {w: name[find(w)] for w in vocab}


def merged_report(cf, edges, threshold: float = 1.0) -> dict:
    """D2: разложение на ОБЪЕДИНЁННЫЕ генераторы; проверить разложимость после слияния."""
    edges = list(edges)
    own_sets = {e: set(own_features(cf, p, c)) for e, (p, c) in enumerate(edges)}
    _, X = build_diff_index(own_sets)
    vocab = sorted({w for s in own_sets.values() for w in s})
    mapping = cluster_diffs(X, vocab, threshold) if vocab else {}
    g_feats: Dict[str, set] = {}
    for w, g in mapping.items():
        g_feats.setdefault(g, set()).add(w)
    exact = 0
    for e, (parent, child) in enumerate(edges):
        gs = {mapping[w] for w in own_sets[e]}
        delta = cf.basis.vector([w for g in gs for w in g_feats[g]])
        if cf.vector(parent) + delta == cf.vector(child):
            exact += 1
    n = len(edges)
    return {"edges": n, "delta_orig": len(vocab), "delta_merged": len(g_feats),
            "exact_frac": (exact / n) if n else float("nan")}


def compress_basis(cf, edges, threshold: float = 0.5) -> dict:
    """D2b: сжатие базиса Δ — слияние дифференций в ОБЩИЕ генераторы по корреляции рёбер.

    Группы взаимозаменяемых дифференций (Jaccard профилей рёбер ≥ ``threshold``) стягиваются в
    один генератор; проекция понятия ``π(F) = {генератор(w) : w ∈ F}``. В спроектированном
    пространстве ``Z_q^{D'}`` (``D'`` = число генераторов) алгебра остаётся **точной** по
    линейности проекции (``π(v_child) = π(v_parent) + π(Δ)``). Единственная возможная потеря —
    совпадение РАЗНЫХ понятий; она измеряется явно (``distinct_frac`` / ``edge_distinct_frac``).

    Возвращает: ``delta_orig``/``delta_merged``/``compress`` (размер базиса до/после и отношение),
    ``distinct_frac`` (доля различимых понятий после проекции), ``edge_distinct_frac`` (доля рёбер,
    где ребёнок остался отличим от родителя — дифференция не потеряна), ``reversible_frac``
    (точность проекции, = 1.0) и примеры слитых групп.
    """
    edges = list(edges)
    own_sets = {e: set(own_features(cf, p, c)) for e, (p, c) in enumerate(edges)}
    _, X = build_diff_index(own_sets)
    vocab = sorted({w for s in own_sets.values() for w in s})
    mapping = cluster_diffs(X, vocab, threshold) if vocab else {}

    def gen(w: str) -> str:
        return mapping.get(w, w)

    proj = {c: frozenset(gen(w) for w in cf.features(c)) for c in cf.feature_sets}
    distinct = len(set(proj.values()))
    n_edges = len(edges)
    edge_distinct = sum(1 for p, c in edges if proj.get(c) != proj.get(p))
    reversible = 0
    for p, c in edges:
        pc, pp = proj.get(c, frozenset()), proj.get(p, frozenset())
        if pc == (pp | (pc - pp)):                    # π(v_child) = π(v_parent) + π(Δ) (по множествам)
            reversible += 1
    g_feats: Dict[str, List[str]] = {}
    for w, g in mapping.items():
        g_feats.setdefault(g, []).append(w)
    groups = {g: sorted(ws) for g, ws in g_feats.items() if len(ws) > 1}
    n_gen = len(set(mapping.values())) if vocab else len(vocab)
    n_concepts = len(cf.feature_sets)
    return {
        "edges": n_edges, "n_concepts": n_concepts,
        "delta_orig": len(vocab), "delta_merged": n_gen,
        "compress": (n_gen / len(vocab)) if vocab else 1.0,
        "distinct": distinct,
        "distinct_frac": (distinct / n_concepts) if n_concepts else float("nan"),
        "edge_distinct_frac": (edge_distinct / n_edges) if n_edges else float("nan"),
        "reversible_frac": (reversible / n_edges) if n_edges else float("nan"),
        "n_groups": len(groups), "n_merged_features": sum(len(v) for v in groups.values()),
        "sample_groups": {g: ws for g, ws in list(sorted(groups.items()))[:5]},
    }


def compression_curve(cf, edges, thresholds=(1.0, 0.5, 0.4, 0.3)) -> List[dict]:
    """D2b: кривая «сжатие ↔ различимость» по порогам Jaccard (для отчёта)."""
    keys = ("delta_merged", "compress", "distinct_frac", "edge_distinct_frac")
    return [{"threshold": t, **{k: compress_basis(cf, edges, t)[k] for k in keys}}
            for t in thresholds]


def verify_language(cf, edges, threshold: float = 1.0) -> dict:
    """D3: верификация взаимовычислимости ВНУТРИ языка на сжатом базисе Δ.

    Идентично для любого языка (EN, RU, …). Возвращает разложение (D1) + сжатие (D2) +
    проверку ``v = u + Σ(merged Δ)`` (``exact_frac_after``).
    """
    edges = list(edges)
    own_sets = {e: set(own_features(cf, p, c)) for e, (p, c) in enumerate(edges)}
    _, X = build_diff_index(own_sets)
    vocab = sorted({w for s in own_sets.values() for w in s})
    mapping = cluster_diffs(X, vocab, threshold) if vocab else {}
    g_feats: Dict[str, set] = {}
    for w, g in mapping.items():
        g_feats.setdefault(g, set()).add(w)

    before = after = 0
    inherit: List[float] = []
    for e, (parent, child) in enumerate(edges):
        fp, fc = set(cf.features(parent)), set(cf.features(child))
        inherit.append(len(fp & fc) / len(fc) if fc else 1.0)
        own = own_sets[e]
        if cf.vector(parent) + cf.basis.vector(sorted(own)) == cf.vector(child):
            before += 1
        gs = {mapping[w] for w in own}
        delta = cf.basis.vector([w for g in gs for w in g_feats[g]])
        if cf.vector(parent) + delta == cf.vector(child):
            after += 1
    n = len(edges)
    return {"edges": n,
            "exact_frac_before": (before / n) if n else float("nan"),
            "delta_orig": len(vocab), "delta_merged": len(g_feats),
            "compress": (len(g_feats) / len(vocab)) if vocab else float("nan"),
            "exact_frac_after": (after / n) if n else float("nan"),
            "inherit_mean": float(np.mean(inherit)) if inherit else float("nan")}


def language_frame(ontology, limit: int = 1500, seed: int = 0, pos: str = None):
    """Подвыборка узлов (+родители) → признаки из глоссов/лемм (+тип) → ``(cf, edges, ids)``.

    Общий «каркас» для D1/D2/D3/D5: детерминированная подвыборка синсетов, признаки с
    наследованием DAG + типовой признак ``type:*``, список ISA-рёбер внутри выборки.
    ``pos`` фильтрует по префиксу id (``'n'``/``'v'``/… у мульти-POS; ``None`` — все).
    """
    from src.fractal_features import ConceptFeatures, concept_feature_sets
    from src.multipos import node_type
    from src.semantic_vectors import tokens
    alln = [n for n in ontology.node_ids if not n.startswith("__")]
    if pos is not None:
        alln = [n for n in alln if (":" not in n) or n.split(":", 1)[0] == pos]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(alln), size=min(limit, len(alln)), replace=False)
    ids = set()
    for i in pick:
        n = alln[int(i)]
        ids.add(n)
        for p in ontology.parents.get(n, ()):
            if not p.startswith("__"):
                ids.add(p)
    ids = sorted(ids)
    s = set(ids)
    lex = set()
    for i in ids:
        lex |= set(tokens(" ".join(ontology.labels.get(i, ())) + " " + ontology.glosses.get(i, "")))
    fs = dict(concept_feature_sets(ontology, ids, lex))
    fs = {i: set(fs.get(i, ())) | {f"type:{node_type(ontology, i)}"} for i in ids}
    cf = ConceptFeatures(fs)
    edges = [(p, c) for c in ids for p in ontology.parents.get(c, ()) if p in s and p != c]
    return cf, edges, ids


def verify_languages(langs, limit: int = 1500, seed: int = 0, threshold: float = 1.0) -> dict:
    """D3: единый прогон верификации для нескольких языков (EN/RU/…).

    ``langs`` — итерируемое ``(name, ontology, is_ru)``. Для каждого языка берётся
    ``language_frame`` (подвыборка + признаки), затем ``verify_language`` на рёбрах выборки.
    """
    out: dict = {}
    for name, onto, _is_ru in langs:
        cf, edges, _ids = language_frame(onto, limit, seed)
        out[name] = verify_language(cf, edges, threshold)
    return out
