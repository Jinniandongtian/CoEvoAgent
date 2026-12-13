"""两阶段 Hybrid RAG + Cross-Encoder Rerank + 置信度阈值门控技能路由器。

架构：
  Stage 1（双路粗排 + RRF 融合）：
    - 词法路：CodeAwareBM25（精确命中函数名、参数名、实体字段如 sku/tracking_no）
    - 语义路：FastEmbed Bi-Encoder（BAAI/bge-small-en-v1.5，带本地内存向量缓存）
    - 融合：手写 RRF (k=60) 合并两路排序，选出 Top-M 候选进入精排
  Stage 2（Cross-Encoder 精排）：
    - FastEmbed Cross-Encoder（Xenova/ms-marco-MiniLM-L-6-v2）对 (query, skill_doc) 做联合交叉编码
    - 通过 sigmoid(logit) 校准为 [0, 1] 相关性置信度
  Stage 3（置信度阈值门控）：
    - 当最高置信度低于阈值时返回空技能集，彻底根治“无关任务被硬塞技能引发 Token 倒挂”问题。
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

from zlib import crc32

import numpy as np

from skillweaver.knowledge_base.skill_card import prune_docstring
from skillweaver.retrieval.bm25 import CodeAwareBM25, tokenize_code_and_text
from skillweaver.retrieval.rrf import reciprocal_rank_fusion

RetrievalMode = Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]

# Resolve from the source location so every entry point shares persistent model files.
FASTEMBED_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "fastembed"


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def build_skill_lexical_doc(skill: dict[str, Any]) -> str:
    """构造面向 BM25 的词法文档：突出函数名、参数签名、首段摘要与关键路由。"""
    name = skill.get("name", "")
    args = [k for k in (skill.get("args") or {}).keys() if k != "page"]
    doc = prune_docstring(skill.get("docstring") or "")
    source = skill.get("source") or ""
    # 从源码里提取相对 URL 路径（如 /orders, /products, /tickets）增强词法锚点
    routes = re.findall(r"""goto\(\s*f?['"](/[^'"]+)['"]""", source)
    doc_head = "\n".join(doc.splitlines()[:12])
    # 函数名与参数重复一次以提升精确符号匹配权重
    return f"{name} {name} {' '.join(args)} {' '.join(args)} {' '.join(routes)}\n{doc_head}"


def build_skill_semantic_doc(skill: dict[str, Any], max_chars: int = 520) -> str:
    """构造面向 Bi-Encoder / Cross-Encoder 的紧凑语义文档（防止长 Usage log 稀释 512-token 注意力）。"""
    name = skill.get("name", "")
    args = [k for k in (skill.get("args") or {}).keys() if k != "page"]
    doc = prune_docstring(skill.get("docstring") or "")
    # 截断掉冗长的 Usage log / Caveats 段落，只保留核心意图、流程与参数说明
    for marker in ("Usage log:", "Unexpected / useful behavior:", "Caveats"):
        if marker in doc:
            doc = doc.split(marker, 1)[0].strip()
    doc_compact = re.sub(r"\s+", " ", doc)[:max_chars]
    sig = f"{name}({', '.join(args)})"
    return f"Function {sig}: {doc_compact}".strip()


class DenseEncoderBackend(Protocol):
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """返回 L2-normalized 向量矩阵，shape = (N, D)。"""
        ...


class RerankerBackend(Protocol):
    def score_pairs(self, query: str, docs: Sequence[str]) -> list[float]:
        """返回每个 (query, doc) 对的原始相关性打分（logit）。"""
        ...


class SemanticModelUnavailableError(RuntimeError):
    """A required semantic gate dependency is unavailable; never a skill failure."""


class FastEmbedDenseBackend:
    """基于 fastembed + onnxruntime 的本地轻量级 Bi-Encoder（默认 BAAI/bge-small-en-v1.5, 67MB）。"""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", *, cache_dir=None, local_files_only=None) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else FASTEMBED_CACHE_DIR
        self.local_files_only = local_files_only
        self._model = None
        self._cache: dict[str, np.ndarray] = {}

    def _ensure_loaded(self) -> None:
        if self._model is None:
            options = dict(model_name=self.model_name, cache_dir=str(self.cache_dir),
                           providers=['CPUExecutionProvider'], threads=2)
            if self.local_files_only is not None:
                options['local_files_only'] = self.local_files_only
            try:
                from fastembed import TextEmbedding
                self._model = TextEmbedding(**options)
            except Exception as error:
                raise SemanticModelUnavailableError(
                    f'Semantic model {self.model_name} unavailable in {self.cache_dir}. '
                    'Run python -m scripts.rl.prepare_semantic_models --download before starting exploration.'
                ) from error

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        missing = [t for t in texts if t not in self._cache]
        if missing:
            self._ensure_loaded()
            vecs = list(self._model.embed(missing))  # type: ignore[union-attr]
            for text, vec in zip(missing, vecs):
                arr = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                self._cache[text] = arr
        return np.stack([self._cache[t] for t in texts], axis=0)


def preflight_semantic_model():
    """Prove the complete CPU model is usable offline before any paid work."""
    backend = FastEmbedDenseBackend(local_files_only=True)
    vectors = backend.embed_texts(['select all required size and color options'])
    if vectors.shape != (1, 384) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise SemanticModelUnavailableError('Semantic model returned invalid embeddings')
    return {'model': backend.model_name, 'cache_dir': str(backend.cache_dir),
            'dimension': 384, 'offline': True, 'provider': 'CPUExecutionProvider', 'status': 'ok'}


class FastEmbedRerankBackend:
    """基于 fastembed + onnxruntime 的本地 Cross-Encoder（默认 Xenova/ms-marco-MiniLM-L-6-v2, 80MB）。

    注意（Platt 校准说明）：
    MS-MARCO Cross-Encoder 在短 API 文档上的原始 logit 存在整体负偏置
    （正样本通常在 [-8.5, +6.0]，库外负样本集中在 [-11.5, -10.5]）。
    因此暴露 `calibration_shift` 与 `calibration_temp`，通过
    `sigmoid((logit - shift) / temp)` 将原始 logit 校准为语义直观的 [0, 1] 置信度。
    """

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        calibration_shift: float | None = None,
        calibration_temp: float = 2.0,
    ) -> None:
        self.model_name = model_name
        if calibration_shift is None:
            self.calibration_shift = -9.0 if "ms-marco" in model_name.lower() else 0.0
        else:
            self.calibration_shift = calibration_shift
        self.calibration_temp = calibration_temp
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(
                model_name=self.model_name, cache_dir=str(FASTEMBED_CACHE_DIR)
            )

    def score_pairs(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        self._ensure_loaded()
        scores = list(self._model.rerank(query, list(docs)))  # type: ignore[union-attr]
        return [float(s) for s in scores]


class OfflineFallbackDenseBackend:
    """可显式注入的轻量离线后端，不作为默认编码器的自动兜底。"""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        lower = text.lower()
        for tok in tokenize_code_and_text(lower):
            vec[crc32(tok.encode("utf-8")) % self.dim] += 2.0
            for i in range(max(0, len(tok) - 2)):
                vec[crc32(tok[i : i + 3].encode("utf-8")) % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 0 else vec

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._encode_one(t) for t in texts], axis=0)


class OfflineFallbackRerankBackend:
    """零模型下载的纯离线词面交互重排兜底后端（仅用于无网单测）。"""

    def score_pairs(self, query: str, docs: Sequence[str]) -> list[float]:
        q_toks = set(tokenize_code_and_text(query))
        if not q_toks:
            return [-5.0] * len(docs)
        out: list[float] = []
        for doc in docs:
            d_toks = set(tokenize_code_and_text(doc))
            overlap = len(q_toks & d_toks)
            coverage = overlap / len(q_toks)
            # 映射到类似 Cross-Encoder logit 区间 [-4.0, +4.0]
            out.append(round((coverage * 8.0) - 3.5, 4))
        return out


@dataclass
class RetrievalCandidateScore:
    name: str
    bm25_score: float = 0.0
    bm25_rank: int | None = None
    dense_score: float = 0.0
    dense_rank: int | None = None
    rrf_score: float = 0.0
    rerank_logit: float | None = None
    rerank_prob: float | None = None
    final_score: float = 0.0
    selected: bool = False
    rejected_reason: str | None = None


@dataclass
class RetrievalResult:
    mode: RetrievalMode
    query: str
    selected_skills: list[dict[str, Any]]
    candidates: list[RetrievalCandidateScore]
    latency_ms: float
    gate_triggered: bool = False
    backend_info: dict[str, str] = field(default_factory=dict)

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "query": self.query,
            "latency_ms": round(self.latency_ms, 2),
            "gate_triggered": self.gate_triggered,
            "backend_info": self.backend_info,
            "selected_names": [s["name"] for s in self.selected_skills],
            "candidates": [asdict(c) for c in self.candidates],
        }


class HybridSkillRouter:
    """两阶段 Hybrid RAG + Rerank + 置信度阈值门控路由器。"""

    def __init__(
        self,
        dense_backend: DenseEncoderBackend | None = None,
        rerank_backend: RerankerBackend | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_k: int = 10,
        min_rerank_prob: float = 0.45,
        min_dense_score: float = 0.60,
        min_bm25_score: float = 3.5,
        allow_offline_fallback: bool = True,
    ) -> None:
        self.dense_backend = dense_backend or FastEmbedDenseBackend()
        self.rerank_backend = rerank_backend or FastEmbedRerankBackend()
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidate_k = candidate_k
        self.min_rerank_prob = min_rerank_prob
        self.min_dense_score = min_dense_score
        self.min_bm25_score = min_bm25_score
        self.allow_offline_fallback = allow_offline_fallback

    def _compute_dense_scores(self, query: str, semantic_docs: Sequence[str]) -> tuple[list[float], str]:
        q_vec = self.dense_backend.embed_texts([query])[0]
        d_vecs = self.dense_backend.embed_texts(semantic_docs)
        scores = (d_vecs @ q_vec).tolist()
        backend_name = getattr(self.dense_backend, "model_name", type(self.dense_backend).__name__)
        return [float(s) for s in scores], backend_name

    def _compute_rerank_scores(self, query: str, docs: Sequence[str]) -> tuple[list[float], str, float, float]:
        try:
            logits = self.rerank_backend.score_pairs(query, docs)
            backend_name = getattr(self.rerank_backend, "model_name", type(self.rerank_backend).__name__)
            shift = float(getattr(self.rerank_backend, "calibration_shift", 0.0))
            temp = float(getattr(self.rerank_backend, "calibration_temp", 1.0))
            return [float(s) for s in logits], backend_name, shift, temp
        except Exception:
            if not self.allow_offline_fallback:
                raise
            fb = OfflineFallbackRerankBackend()
            return fb.score_pairs(query, docs), "OfflineFallbackRerank", 0.0, 1.0

    def retrieve(
        self,
        query: str,
        skills: Sequence[dict[str, Any]],
        top_k: int = 3,
        mode: RetrievalMode = "hybrid_rerank",
        apply_gate: bool = True,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        if not skills:
            return RetrievalResult(
                mode=mode,
                query=query,
                selected_skills=[],
                candidates=[],
                latency_ms=0.0,
                gate_triggered=False,
            )

        skill_map = {s["name"]: s for s in skills}
        names = [s["name"] for s in skills]
        lexical_docs = [build_skill_lexical_doc(s) for s in skills]
        semantic_docs = [build_skill_semantic_doc(s) for s in skills]
        sem_doc_map = dict(zip(names, semantic_docs))

        backend_info: dict[str, str] = {"bm25": "CodeAwareBM25"}

        # 1. BM25 词法打分
        bm25 = CodeAwareBM25().fit(lexical_docs)
        bm25_scores_list = bm25.score_all(query)
        bm25_score_map = dict(zip(names, bm25_scores_list))
        bm25_ranked = sorted(names, key=lambda n: bm25_score_map[n], reverse=True)
        bm25_rank_map = {n: idx for idx, n in enumerate(bm25_ranked, start=1)}

        # 2. Dense 语义打分（bm25 模式跳过以节省计算）
        dense_score_map: dict[str, float] = {n: 0.0 for n in names}
        dense_rank_map: dict[str, int | None] = {n: None for n in names}
        if mode in ("dense", "hybrid_rrf", "hybrid_rerank"):
            dense_scores_list, dense_name = self._compute_dense_scores(query, semantic_docs)
            backend_info["dense"] = dense_name
            dense_score_map = dict(zip(names, dense_scores_list))
            dense_ranked = sorted(names, key=lambda n: dense_score_map[n], reverse=True)
            dense_rank_map = {n: idx for idx, n in enumerate(dense_ranked, start=1)}
        else:
            dense_ranked = []

        # 3. RRF 融合（hybrid 模式）
        if mode in ("hybrid_rrf", "hybrid_rerank"):
            # BM25 分数为 0 的文档不参与词法排名加分，防止纯噪声挤占 RRF 前排
            bm25_positive = [n for n in bm25_ranked if bm25_score_map[n] > 0.0]
            rrf_map = reciprocal_rank_fusion(
                [bm25_positive, dense_ranked],
                weights=[self.bm25_weight, self.dense_weight],
                k=self.rrf_k,
            )
            stage1_ranked = sorted(
                names,
                key=lambda n: (rrf_map.get(n, 0.0), dense_score_map[n], bm25_score_map[n]),
                reverse=True,
            )
        elif mode == "bm25":
            rrf_map = {n: 0.0 for n in names}
            stage1_ranked = bm25_ranked
        else:  # dense
            rrf_map = {n: 0.0 for n in names}
            stage1_ranked = dense_ranked

        # 4. Cross-Encoder 精排（仅对 Stage 1 Top-M 候选执行，控制 O(M) 延迟）
        rerank_logit_map: dict[str, float | None] = {n: None for n in names}
        rerank_prob_map: dict[str, float | None] = {n: None for n in names}
        if mode == "hybrid_rerank":
            rerank_pool = stage1_ranked[: max(top_k, self.candidate_k)]
            pool_docs = [sem_doc_map[n] for n in rerank_pool]
            logits, reranker_name, cal_shift, cal_temp = self._compute_rerank_scores(query, pool_docs)
            backend_info["reranker"] = reranker_name
            for n, logit in zip(rerank_pool, logits):
                rerank_logit_map[n] = round(logit, 4)
                rerank_prob_map[n] = round(_sigmoid((logit - cal_shift) / max(cal_temp, 1e-6)), 4)
            final_ranked = sorted(
                names,
                key=lambda n: (
                    rerank_prob_map[n] if rerank_prob_map[n] is not None else -1.0,
                    rrf_map.get(n, 0.0),
                ),
                reverse=True,
            )
        else:
            final_ranked = stage1_ranked

        # 5. 置信度阈值门控（抑制无关任务的负迁移与检索开销倒挂）
        selected_skills: list[dict[str, Any]] = []
        candidates: list[RetrievalCandidateScore] = []
        gate_triggered = False

        for idx, n in enumerate(final_ranked):
            b_sc = round(bm25_score_map[n], 4)
            d_sc = round(dense_score_map[n], 4)
            r_sc = round(rrf_map.get(n, 0.0), 6)
            rr_logit = rerank_logit_map[n]
            rr_prob = rerank_prob_map[n]

            if mode == "hybrid_rerank":
                final_score = rr_prob if rr_prob is not None else 0.0
            elif mode == "hybrid_rrf":
                final_score = r_sc
            elif mode == "dense":
                final_score = d_sc
            else:
                final_score = b_sc

            selected = False
            rejected_reason: str | None = None
            if idx < top_k:
                if not apply_gate:
                    selected = True
                elif mode == "hybrid_rerank":
                    if rr_prob is not None and rr_prob >= self.min_rerank_prob:
                        selected = True
                    else:
                        rejected_reason = f"below_rerank_gate ({rr_prob} < {self.min_rerank_prob})"
                        gate_triggered = True
                elif mode == "dense":
                    if d_sc >= self.min_dense_score:
                        selected = True
                    else:
                        rejected_reason = f"below_dense_gate ({d_sc} < {self.min_dense_score})"
                        gate_triggered = True
                elif mode == "bm25":
                    if b_sc >= self.min_bm25_score:
                        selected = True
                    else:
                        rejected_reason = f"below_bm25_gate ({b_sc} < {self.min_bm25_score})"
                        gate_triggered = True
                else:  # hybrid_rrf
                    if d_sc >= self.min_dense_score or b_sc >= self.min_bm25_score:
                        selected = True
                    else:
                        rejected_reason = "below_hybrid_gate"
                        gate_triggered = True
            else:
                rejected_reason = f"outside_top_{top_k}"

            if selected:
                selected_skills.append(skill_map[n])

            candidates.append(
                RetrievalCandidateScore(
                    name=n,
                    bm25_score=b_sc,
                    bm25_rank=bm25_rank_map[n],
                    dense_score=d_sc,
                    dense_rank=dense_rank_map[n],
                    rrf_score=r_sc,
                    rerank_logit=rr_logit,
                    rerank_prob=rr_prob,
                    final_score=round(final_score, 6),
                    selected=selected,
                    rejected_reason=rejected_reason,
                )
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            mode=mode,
            query=query,
            selected_skills=selected_skills,
            candidates=candidates,
            latency_ms=latency_ms,
            gate_triggered=gate_triggered and len(selected_skills) == 0,
            backend_info=backend_info,
        )


_DEFAULT_ROUTER: HybridSkillRouter | None = None


def get_default_router() -> HybridSkillRouter:
    """进程内单例复用已加载的 ONNX Bi-Encoder 与 Cross-Encoder，确保检索毫秒级响应。"""
    global _DEFAULT_ROUTER
    if _DEFAULT_ROUTER is None:
        _DEFAULT_ROUTER = HybridSkillRouter()
    return _DEFAULT_ROUTER
