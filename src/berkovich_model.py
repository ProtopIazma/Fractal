# ==============================================================================
# ФАЙЛ: berkovich_model.py
# НАЗНАЧЕНИЕ: Runnable-модель: save/load(sha256), classify, place, gamma_relax, split_into_models/merge.
# Проект: p-адический ИИ — слова на p-адическом дереве Берковича.
# Подробности — app/README.md.
# ==============================================================================
"""Runnable p-адическая Беркович-модель: дерево + обученный энкодер + save/load + classify(word).

Объединяет ``PadicTree`` (онтология: узлы, рёбра, леммы) и обученный ``BerkovichEncoder``
(позиция ``θ`` + уровень ``ℓ`` на узел) в один переносимый объект:

  * ``save(dir)`` / ``load(dir)`` — модель на диск (``model.npz`` + ``model.json``) с sha256-пином,
    что позволяет обучить на одной машине и **применить на другой** (или сложить параллельно
    обученные подграфы-модели);
  * ``find_nodes(word)`` — синсеты по поверхностной форме (лемма/алиас, любой язык);
  * ``classify(word, level)`` — узел(ы) слова: их обученный адрес/уровень и категория = предок
    на уровне ``level`` (грубое понятие); это и есть «классификация слова по p-адическому дереву».
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np

from src.berkovich_encoder import BerkovichEncoder, merge_berkovich_encoders, tree_targets
from src.berkovich_line import center_diff_level
from src.ontology_io import sha256_file
from src.padic_object import PadicTree, merge_trees

__all__ = ["BerkovichModel"]

_NPZ = "model.npz"
_META = "model.json"

# ---- версии: протокол слияния должен быть воспроизводим -----------------------------
SCHEMA_VERSION = 2          # формат model.npz/model.json; ++ при несовместимом изменении
# В версию кода входит и модель (split/merge), и план слияния — иначе части, обученные
# другой реализацией слияния, слились бы «молча» (см. src/parallel.verify_manifest).
_CODE_FILES = ("berkovich_encoder.py", "berkovich_line.py", "padic_object.py", "padic_base.py",
               "berkovich_model.py", "parallel.py")
_code_version_cache = None


def code_version() -> str:
    """Короткий sha256 исходников ядра (энкодер/линия/дерево/база) — версия «кода модели».

    Нужен, чтобы части, обученные другой версией алгоритма, **не сливались молча**
    (см. ``src/parallel.verify_manifest``). Если файлы недоступны — возвращается ``"unknown"``.
    """
    global _code_version_cache
    if _code_version_cache is not None:
        return _code_version_cache
    import hashlib

    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        for name in _CODE_FILES:
            with open(os.path.join(here, name), "rb") as fh:
                h.update(fh.read())
        _code_version_cache = h.hexdigest()[:16]
    except OSError:
        _code_version_cache = "unknown"
    return _code_version_cache


def _balanced_groups(sizes, k: int):
    """Разбить индексы на ``k`` групп, балансируя по СУММЕ размеров (жадный баланс).

    Лучше round-robin по индексу ребёнка: учитывает реальные размеры поддеревьев (иначе
    одна часть может получить почти всё дерево).
    """
    order = sorted(range(len(sizes)), key=lambda i: (-sizes[i], i))
    buckets: List[List[int]] = [[] for _ in range(k)]
    sums = [0] * k
    for i in order:
        b = min(range(k), key=lambda j: (sums[j], j))
        buckets[b].append(i)
        sums[b] += sizes[i]
    groups = [sorted(b) for b in buckets if b]
    groups.sort(key=lambda g: g[0])
    return groups


class BerkovichModel:
    """Переносимая (save/load) модель «онтология + Беркович-энкодер» + classify слова."""

    def __init__(self, tree: PadicTree, encoder: BerkovichEncoder,
                 lang: str = "en", root: Optional[str] = None, glosses: dict = None):
        if tree.n_nodes != encoder.n_nodes:
            raise ValueError("tree.n_nodes != encoder.n_nodes")
        self.tree = tree
        self.encoder = encoder
        self.lang = lang
        self.root = root
        self.glosses = dict(glosses or {})       # id узла -> определение (семантический признак)
        self.inductive = None                    # обучается лениво в place()
        self.meta: dict = {}                     # метаданные с диска (версии, sha256 и т.п.)

    # ---- метрика (делегация в энкодер) ----

    def hard_distance(self, i: int, j: int) -> float:
        return self.encoder.hard_distance(int(i), int(j))

    def dist_fn(self):
        return self.encoder.dist_fn()

    def dp_fn(self):
        """``dist_fn`` по метрике ЧТЕНИЯ ``d_p`` (ультраметрика адреса) — рядом с ``d_B``."""
        return self.encoder.dp_fn()

    def gamma_relax(self, sample: int = 2000, seed: int = 0) -> dict:
        """Γ_p-релаксация (канонизация): ``ℓ`` → целые ⇒ ``r = q^-ℓ ∈ q^ℤ``, точки **типа II**.

        Обучение идёт в **континууме** Берковича (``ℓ`` вещественные, точки тип III — именно
        это даёт гладкий градиент), затем узлы «садятся» на скелет ``Γ_p``. Возвращает
        статистику: доли нецелых ``ℓ`` до/после и **цену** — изменение fit к граф-дистанции
        онтологии ``mean((d_B − T)²)`` на случайном сэмпле пар (``fit_before``/``fit_after``/
        ``delta_fit``).
        """
        from src.padic_growth import gamma_snap

        lev = np.asarray(self.encoder.level, dtype=float)
        n = self.tree.n_nodes
        frac_before = float(np.mean(np.abs(lev - np.rint(lev)) > 1e-6))

        pairs = targets = None
        total = n * (n - 1) // 2
        if total > 0:
            rng = np.random.default_rng(seed)
            m = max(1, min(int(sample), total))
            u = rng.integers(0, n, size=2 * m)
            v = rng.integers(0, n, size=2 * m)
            keep = u != v
            if bool(keep.any()):
                pairs = np.stack([u[keep], v[keep]], axis=1)
                targets = tree_targets(self.tree, pairs)

        def fit() -> float:
            if pairs is None:
                return float("nan")
            return float(np.mean([
                (self.hard_distance(int(a), int(b)) - t) ** 2
                for (a, b), t in zip(pairs, targets)]))

        fit_before = fit()
        self.encoder.level = gamma_snap(lev)
        fit_after = fit()
        return {
            "frac_before": frac_before,
            "frac_after": float(np.mean(np.abs(self.encoder.level - np.rint(self.encoder.level)) > 1e-6)),
            "fit_before": fit_before,
            "fit_after": fit_after,
            "delta_fit": fit_after - fit_before,
        }

    # ---- слово -> узел(ы) ----

    def find_nodes(self, word: str, substring: bool = True) -> List[int]:
        """Индексы узлов, у которых лемма/алиас совпадает с ``word`` (иначе — подстрока).

        Нормализация: регистр, пробелы и ``_`` → пробел (леммы OMW/RU-OMW пишутся через ``_``).
        """
        w = str(word).strip().lower().replace("_", " ")
        exact = [i for i, nid in enumerate(self.tree.ids)
                 if any(w == str(l).lower().replace("_", " ")
                        for l in self.tree.labels.get(nid, ()))]
        if exact or not substring:
            return exact
        return [i for i, nid in enumerate(self.tree.ids)
                if any(w in str(l).lower().replace("_", " ")
                       for l in self.tree.labels.get(nid, ()))]

    def classify(self, word: str, level: Optional[int] = None, context: Optional[str] = None,
                 wsd: bool = False) -> List[dict]:
        """Классификация слова: обученная позиция (адрес, уровень) + категория (предок на ``level``).

        Полисемия: по умолчанию возвращаются **все** синсеты слова. Если заданы ``context`` и
        ``wsd=True`` и синсетов больше одного — выбирается **один** через Lesk (`src/wsd.py`),
        запись помечается ``"wsd": "lesk"`` и ``"wsd_score"``.

        ВНИМАНИЕ: WSD здесь — *baseline* без измерения качества (в сборке нет контекстного
        корпуса; см. README §8). Это **опция**, а не гарантия правильного смысла.
        """
        nodes = self.find_nodes(word)
        chosen, score, applied = nodes, None, False
        if wsd and context and len(nodes) > 1:
            from src.wsd import lesk

            senses = [(self.tree.ids[i], self.glosses.get(self.tree.ids[i], "")) for i in nodes]
            best_id, score = lesk(word, context, senses)
            if best_id:
                chosen = [i for i in nodes if self.tree.ids[i] == best_id]
                applied = True
        out: List[dict] = []
        for i in chosen:
            nid = self.tree.ids[i]
            rec = {
                "node": nid,
                "lemmas": list(self.tree.labels.get(nid, ())),
                "ontology_level": int(self.tree.depth(i)),
                "learned_level": float(self.encoder.level[i]),
                "learned_address": [int(x) for x in self.encoder.effective_address(i)],
                "category": None,
            }
            if applied:
                rec["wsd"] = "lesk"
                rec["wsd_score"] = float(score)
            if level is not None and 0 <= int(level) <= self.tree.depth(i):
                anc = self.tree.ancestor_at_level(i, int(level))
                rec["category"] = self.tree.ids[anc]
                rec["category_lemmas"] = list(self.tree.labels.get(self.tree.ids[anc], ()))
            out.append(rec)
        return out

    def info(self) -> dict:
        return {"lang": self.lang, "root": self.root, "n_nodes": self.tree.n_nodes,
                "q": int(self.tree.q), "dim": int(self.encoder.dim),
                "max_depth": int(self.tree.max_depth),
                "schema_version": int(SCHEMA_VERSION), "code_version": str(code_version())}

    # ---- индукция: размещение слов, отсутствующих в онтологии ----

    def fit_inductive(self, epochs: int = 120, n_features: int = 2048, hidden: int = 64,
                      seed: int = 0) -> "BerkovichModel":
        """Обучить индуктивный энкодер (word→θ,ℓ) на леммах дерева — для размещения НЕИЗВЕСТНЫХ слов."""
        from src.inductive_encoder import InductiveEncoder

        dim = int(self.encoder.dim)
        words, thetas, levels, gloss_list = [], [], [], []
        for i, nid in enumerate(self.tree.ids):
            addr = self.tree.address(i)
            p = np.zeros(dim)
            p[:len(addr)] = addr
            gloss = self.glosses.get(nid, "")
            for lem in self.tree.labels.get(nid, ()):
                lem = str(lem).strip().lower()
                if lem and lem.isalpha():
                    words.append(lem)
                    thetas.append(p.copy())
                    levels.append(float(self.tree.depth(i)))
                    gloss_list.append(gloss)
        enc = InductiveEncoder(dim, q=int(self.encoder.q), n_features=n_features,
                               hidden=hidden, seed=seed)
        enc.fit(words, np.stack(thetas), np.array(levels), glosses=gloss_list,
                epochs=epochs, seed=seed)
        self.inductive = enc
        return self

    def _address_of(self, theta, level) -> tuple:
        """Адрес точки ``(θ, ℓ)``: ``rint(θ[:round(ℓ)]) mod q`` (как у ``BerkovichEncoder``)."""
        length = max(0, min(int(round(float(level))), self.encoder.dim))
        return tuple(int(x) % self.encoder.q
                     for x in np.rint(np.asarray(theta)[:length]).astype(int))

    def nearest_nodes(self, theta, level, k: int = 1) -> List[int]:
        """``k`` ближайших узлов к точке ``(θ, ℓ)`` по метрике ``d_B``.

        Использует ``d_B = (ℓ_u−j)+(ℓ_v−j)``, ``j = min(ℓ_u, ℓ_v, first_diff)`` — **без**
        зависимости от произвольного порядка детей (в отличие от «шага по цифрам»). Именно
        так размещаются НОВЫЕ (неизвестные) слова.
        """
        a = self._address_of(theta, level)
        lv = float(level)
        dists = np.empty(self.tree.n_nodes, dtype=float)
        for i in range(self.tree.n_nodes):
            b = self.encoder.effective_address(i)
            j = min(lv, float(self.encoder.level[i]), float(center_diff_level(a, b)))
            dists[i] = (lv - j) + (float(self.encoder.level[i]) - j)
        order = np.argsort(dists, kind="stable")
        return [int(i) for i in order[:max(1, int(k))]]

    def nearest_node(self, theta, level) -> int:
        """Ближайший узел по ``d_B`` (см. ``nearest_nodes``)."""
        return self.nearest_nodes(theta, level, 1)[0]

    def place(self, word: str, level: Optional[int] = None, k: int = 1,
              allow_inductive: bool = True, context: Optional[str] = None,
              wsd: bool = False) -> List[dict]:
        """Разместить слово: известное -> узел(ы) синсета; НЕИЗВЕСТНОЕ -> индуктивная позиция.

        Для неизвестного слова ``(θ, ℓ)`` предсказывает индуктивный энкодер, а узел берётся
        как **ближайший по ``d_B``** (``nearest_nodes``, ``k`` ближайших) — это убирает
        зависимость от произвольной нумерации сиблингов. Точность для реальных онтологий
        низкая (сигнал — орфография; семантика — только при известной глоссе).

        ``allow_inductive=False`` — НЕ «угадывать» новое слово (индукция по орфографии в честном
        протоколе хуже majority-baseline): возвращается пустой список вместо позиции.
        Записи индукции помечаются ``"confidence": "low"``.
        """
        if self.find_nodes(word, substring=False):
            return self.classify(word, level, context=context, wsd=wsd)
        if not allow_inductive:
            return []
        if self.inductive is None:
            self.fit_inductive(seed=0)
        theta, lvl = self.inductive.predict(word)
        address = list(self._address_of(theta, lvl))
        out: List[dict] = []
        for v in self.nearest_nodes(theta, lvl, k):
            rec = {"node": self.tree.ids[v], "inductive": True, "confidence": "low",
                   "address": address, "learned_level": float(lvl),
                   "lemmas": list(self.tree.labels.get(self.tree.ids[v], ())), "category": None}
            if level is not None and 0 <= int(level) <= self.tree.depth(v):
                rec["category"] = self.tree.ids[self.tree.ancestor_at_level(v, int(level))]
            out.append(rec)
        return out

    def attach_multilingual(self, omw_zip: Optional[str] = None, ru_tab: Optional[str] = None,
                            langs=("ita", "fra", "nld", "pol")) -> int:
        """Привязать OMW/RU-OMW леммы к узлам дерева (мутируемо); вернуть число затронутых узлов.

        Это **точный lookup** (co-location по offset EN-синсета), а не индукция: после вызова
        ``find_nodes``/``classify``/``place`` находят слова других языков напрямую (в т.ч. русские
        из ``data/omw-ru.tab``), и индуктивный fallback им не нужен.
        """
        from src.omw import attach_from_tab, attach_multilingual as _attach

        touched = 0
        if omw_zip and os.path.exists(omw_zip):
            touched += _attach(self.tree.labels, omw_zip, langs)
        if ru_tab and os.path.exists(ru_tab):
            touched += attach_from_tab(self.tree.labels, ru_tab, "rus", pos="n")
        return touched

    # ---- параллельное обучение на разных машинах: разбиение и слияние ----

    def _subtree_size(self, v: int) -> int:
        """Число узлов в поддереве с корнем ``v`` (включая ``v``)."""
        n, stack = 0, [int(v)]
        while stack:
            u = stack.pop()
            n += 1
            stack.extend(self.tree.children[u])
        return n

    def split_into_models(self, k: int, seed: int = 0) -> List["BerkovichModel"]:
        """Разбить модель на ``k`` под-моделей (по поддеревьям детей корня) для разных машин.

        Части — группы поддеревьев детей корня, **сбалансированные по числу узлов** (жадный
        баланс, а не round-robin по индексу ребёнка). Каждая часть — валидный ``BerkovichModel``
        (свой ``PadicTree`` + свежий энкодер с общей ``q``/``dim``/``q_tree``), который можно
        ``save``/``load``/обучить независимо; ``merge`` собирает их обратно.

        Ограничение одного уровня: ``k <= ветвления корня``. Иначе при слиянии под общий корень
        промежуточные предки потерялись бы. Для большей параллельности режьте глубже явно через
        ``PadicTree.subtree`` и сливайте вложенно (merge ассоциативен по построению).
        """
        if k < 1:
            raise ValueError("k должен быть >= 1")
        kids = list(self.tree.children[0])
        if not kids:
            raise ValueError("у корня нет детей — нечего разбивать")
        if k > len(kids):
            raise ValueError(
                f"k={k} > ветвления корня ({len(kids)}): один уровень слияния даёт не более "
                f"{len(kids)} частей. Для большей параллельности — вложенное разбиение через "
                f"PadicTree.subtree (иначе при слиянии теряются промежуточные предки)."
            )
        sizes = [self._subtree_size(c) for c in kids]
        groups = _balanced_groups(sizes, k)
        dim = max(2, self.tree.max_depth)
        q = int(self.tree.q)
        out: List["BerkovichModel"] = []
        for g, idxs in enumerate(groups):
            subs = [self.tree.subtree(kids[i]) for i in idxs]
            # уникальный синтетический корень группы (иначе у нескольких групп был бы один id
            # __root__ => неоднозначный index() в слитой модели; для иерархического плана важно)
            t = merge_trees(subs, root_id=f"__grp{g}__", q=q) if len(subs) > 1 else subs[0]
            enc = BerkovichEncoder(t.n_nodes, dim=dim, q=q, seed=seed + g)
            out.append(BerkovichModel(t, enc, lang=self.lang, root=self.root))
        return out

    @classmethod
    def merge(cls, models, root_id: str = "__root__") -> "BerkovichModel":
        """Слить обученные ``models`` (независимые поддеревья) в одну модель — точно (I12/I13).

        Деревья сливаются под общий (новый) корень; энкодеры — ``merge_berkovich_encoders``
        (у каждой группы свой первый разряд, уровень +1). Метрика ``d_B`` внутри групп
        сохраняется точно, ``classify`` работает по объединённому дереву.
        """
        models = list(models)
        if not models:
            raise ValueError("нет моделей для слияния")
        vers = {(str(m.meta.get("schema_version")), str(m.meta.get("code_version")))
                for m in models if m.meta}
        if len(vers) > 1:
            raise ValueError(f"сливаемые модели сохранены разными версиями/схемами: {sorted(vers)}")
        # базу и dim задаёт энкодер (merge_berkovich_encoders требует общие q/dim);
        # дерево берёт ту же q (оно лишь требует q >= своего ветвления).
        enc, _ = merge_berkovich_encoders([m.encoder for m in models])   # без корневого узла
        tree = merge_trees([m.tree for m in models], root_id=root_id, q=int(enc.q))   # +1 узел-корень
        # выровнять с деревом: добавить узел-корень (уровень 0, адрес пустой)
        enc.theta = np.vstack([np.zeros((1, enc.dim)), enc.theta])
        enc.level = np.concatenate([np.zeros(1), enc.level])
        enc.n_nodes = int(tree.n_nodes)
        return cls(tree, enc, lang=models[0].lang, root=root_id)

    # ---- save / load ----

    def save(self, path: str) -> str:
        """Сохранить модель в каталог ``path`` (``model.npz`` + ``model.json``); вернуть sha256."""
        os.makedirs(path, exist_ok=True)
        npz = os.path.join(path, _NPZ)
        np.savez(npz,
                 theta=np.asarray(self.encoder.theta, dtype=np.float64),
                 level=np.asarray(self.encoder.level, dtype=np.float64),
                 parent=np.asarray(self.tree.parent, dtype=np.int64),
                 ids=np.asarray(self.tree.ids, dtype=str))
        meta = {
            "q": int(self.tree.q),
            "q_enc": int(self.encoder.q),
            "dim": int(self.encoder.dim),
            "beta": float(self.encoder.beta),
            "tau": float(self.encoder.tau),
            "lang": self.lang,
            "root": self.root,
            "n_nodes": int(self.tree.n_nodes),
            "schema_version": int(SCHEMA_VERSION),
            "code_version": str(code_version()),
            "sha256": sha256_file(npz),
            "labels": {nid: list(self.tree.labels.get(nid, ())) for nid in self.tree.ids},
            "glosses": {nid: self.glosses.get(nid, "") for nid in self.tree.ids},
        }
        with open(os.path.join(path, _META), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False)
        return meta["sha256"]

    @classmethod
    def load(cls, path: str, strict: bool = False) -> "BerkovichModel":
        """Загрузить модель, проверить ``sha256`` и (при наличии) версии схемы/кода.

        ``strict=True`` — несовпадение ``code_version`` становится ошибкой (для merge по сети);
        по умолчанию выводится предупреждение (совместимость со старыми/внешними моделями).
        """
        with open(os.path.join(path, _META), encoding="utf-8") as fh:
            meta = json.load(fh)
        npz = os.path.join(path, _NPZ)
        actual = sha256_file(npz)
        if actual != meta["sha256"]:
            raise ValueError(f"sha256 не совпал: {actual} != {meta['sha256']}")
        sv = meta.get("schema_version")
        if sv is not None and int(sv) > int(SCHEMA_VERSION):
            raise ValueError(f"модель сохранена более новой схемой (schema_version={sv} > "
                             f"{SCHEMA_VERSION}) — обновите пакет")
        cv = meta.get("code_version")
        if cv is not None and str(cv) != str(code_version()):
            msg = (f"модель обучена другой версией кода (code_version={cv} != {code_version()}); "
                   f"совместимость слияния не гарантирована")
            if strict:
                raise ValueError(msg)
            print("[warn] " + msg)
        data = np.load(npz, allow_pickle=False)
        ids = tuple(str(x) for x in data["ids"])
        labels = {k: tuple(v) for k, v in meta["labels"].items()}
        tree = PadicTree(q=int(meta["q"]), ids=ids,
                         parent=tuple(int(x) for x in data["parent"]), labels=labels)
        q_enc = int(meta.get("q_enc", meta["q"]))
        enc = BerkovichEncoder(int(meta["n_nodes"]), dim=int(meta["dim"]), q=q_enc,
                               beta=float(meta["beta"]), tau=float(meta["tau"]), seed=0)
        enc.theta = np.asarray(data["theta"], dtype=float)
        enc.level = np.asarray(data["level"], dtype=float)
        model = cls(tree, enc, lang=meta.get("lang", "en"), root=meta.get("root"),
                    glosses=meta.get("glosses"))
        model.meta = dict(meta)
        return model
