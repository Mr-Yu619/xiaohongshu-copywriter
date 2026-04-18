"""RAG 评估引擎：检索质量指标计算 + 报告输出 + 配置对比"""

import logging
import os
import time
from dataclasses import dataclass, field

from config import Config
from services.embedding_client import EmbeddingClient
from services.kb_service import KnowledgeBaseService
from services.llm_client import LLMClient
from eval.dataset import EvalDocument, EvalQuery, load_dataset

logger = logging.getLogger(__name__)

RELEVANCE_PROMPT = """你是一个检索质量评估专家。请评估以下检索结果与查询的相关性。

查询：{query}

检索到的内容：
{context}

请只输出一个1到5的整数评分，不要输出任何其他内容。
评分标准：
5 = 非常相关，直接回答了查询
4 = 相关，包含有用信息
3 = 部分相关，有一定参考价值
2 = 轻微相关，信息量很少
1 = 不相关"""


@dataclass
class QueryResult:
    query: str
    category: str
    expected_labels: list[str]
    hit: bool = False
    rank: int = 0  # 第一个命中的排名（1-based），0 表示未命中
    relevance_score: float = 0.0
    retrieved_labels: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    total_queries: int = 0
    hit_at_k: float = 0.0
    mrr: float = 0.0
    avg_relevance: float = 0.0
    chunks_per_doc: float = 0.0
    query_results: list[QueryResult] = field(default_factory=list)
    config_desc: str = ""


class RAGEvaluator:
    def __init__(self, kb_service: KnowledgeBaseService = None, db_path: str = None):
        if kb_service:
            self.kb = kb_service
            self._owns_kb = False
        else:
            self.kb = None
        self._external_db_path = db_path
        self.llm = LLMClient(model=Config.GLM_MODEL)
        self.embedding = EmbeddingClient()

    def _create_kb(self, db_path: str) -> KnowledgeBaseService:
        """用指定 db_path 创建独立的 KB 实例（不修改全局 Config）"""
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        from pymilvus import MilvusClient

        kb = KnowledgeBaseService.__new__(KnowledgeBaseService)
        kb.client = MilvusClient(db_path)
        kb.collection = Config.MILVUS_COLLECTION
        kb.embedding = EmbeddingClient()
        kb.top_k = Config.KB_SEARCH_TOP_K
        kb.max_chunk_chars = Config.MAX_CHUNK_CHARS
        kb.overlap_chars = Config.OVERLAP_CHARS
        kb.group_threshold = Config.GROUP_SIMILARITY_THRESHOLD
        kb._ensure_collection()
        return kb

    def setup(self, documents: list[EvalDocument]) -> dict[str, str]:
        """将测试文档插入 KB，返回 label → batch_id 映射"""
        label_to_bid: dict[str, str] = {}
        for doc in documents:
            batch_id = self.kb.add(doc.text)
            label_to_bid[doc.label] = batch_id
            logger.info("  插入文档 [%s] → batch=%s", doc.label, batch_id)
        return label_to_bid

    def evaluate(
        self,
        queries: list[EvalQuery],
        documents: list[EvalDocument],
        label_to_bid: dict[str, str],
        top_k: int = 5,
    ) -> EvalResult:
        """执行评估，计算 Hit@K、MRR、Context Relevance、Chunk 分布"""

        # 为每条文档生成 signature（前 50 字符去空格），用于判定命中
        doc_signatures: dict[str, str] = {}
        for doc in documents:
            sig = doc.text.replace("\n", "")[:50].strip()
            doc_signatures[doc.label] = sig

        results: list[QueryResult] = []

        for q in queries:
            retrieved = self.kb.search(q.query, top_k=top_k)
            qr = QueryResult(
                query=q.query,
                category=q.category,
                expected_labels=q.expected_labels,
            )
            top_context = retrieved[0]["text"] if retrieved else ""

            # 判定哪些文档被检索到
            for rank, item in enumerate(retrieved, 1):
                for label, sig in doc_signatures.items():
                    if sig in item["text"].replace("\n", ""):
                        if label not in qr.retrieved_labels:
                            qr.retrieved_labels.append(label)

            # 计算 hit@k 和 mrr
            for label in q.expected_labels:
                if label in qr.retrieved_labels:
                    qr.hit = True
                    found_ranks = [i + 1 for i, l in enumerate(qr.retrieved_labels) if l in q.expected_labels]
                    if found_ranks and qr.rank == 0:
                        qr.rank = found_ranks[0]
                    break

            results.append(qr)

        # Context Relevance：只对未命中的查询采样调 LLM（节省 API 调用）
        misses = [qr for qr in results if not qr.hit]
        sample_size = min(3, len(misses))
        import random
        sampled = random.sample(misses, sample_size) if misses else []
        for qr in sampled:
            try:
                score_text = self.llm.invoke(
                    system_prompt="你是一个检索质量评估专家。请评估检索内容与查询的相关性。只输出1-5的整数。",
                    user_prompt=f"查询：{qr.query}\n\n检索到的内容：\n{top_context[:500]}",
                    temperature=0.0,
                )
                cleaned = score_text.strip().rstrip("。")
                qr.relevance_score = float(cleaned) if cleaned.isdigit() else 0.0
            except Exception as e:
                logger.warning("Relevance 评分失败: %s", e)

        # 汇总指标
        hit_count = sum(1 for qr in results if qr.hit)
        reciprocal_ranks = [1.0 / qr.rank for qr in results if qr.rank > 0]
        relevance_scores = [qr.relevance_score for qr in results if qr.relevance_score > 0]

        # Chunk 分布统计（用实际 chunk 总数，而非 list_all 的分组数）
        total_chunks = self.kb.count()
        chunks_per_doc = total_chunks / len(documents) if documents else 0

        result = EvalResult(
            total_queries=len(results),
            hit_at_k=hit_count / len(results) if results else 0,
            mrr=sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0,
            avg_relevance=sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0,
            chunks_per_doc=chunks_per_doc,
            query_results=results,
        )

        return result

    @staticmethod
    def report(result: EvalResult, title: str = "RAG 评估报告"):
        """格式化输出评估报告"""
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
        print(f"  配置: {result.config_desc}")
        print(f"  总查询数: {result.total_queries}")
        print(f"  {'─'*56}")
        print(f"  Hit@K:          {result.hit_at_k:.2%}")
        print(f"  MRR:            {result.mrr:.4f}")
        print(f"  Avg Relevance:  {result.avg_relevance:.2f} / 5.0")
        print(f"  Chunks/Doc:     {result.chunks_per_doc:.1f}")
        print(f"  {'─'*56}")

        # 按类别统计
        categories = {}
        for qr in result.query_results:
            if qr.category not in categories:
                categories[qr.category] = {"total": 0, "hit": 0}
            categories[qr.category]["total"] += 1
            if qr.hit:
                categories[qr.category]["hit"] += 1

        print(f"\n  按查询类别:")
        for cat, stats in categories.items():
            rate = stats["hit"] / stats["total"] if stats["total"] else 0
            print(f"    {cat:8s}  {stats['hit']}/{stats['total']}  ({rate:.0%})")

        # 未命中详情
        misses = [qr for qr in result.query_results if not qr.hit]
        if misses:
            print(f"\n  未命中查询 ({len(misses)} 条):")
            for qr in misses:
                print(f"    ✗ [{qr.category}] \"{qr.query}\"")
                print(f"      期望: {qr.expected_labels}  实际: {qr.retrieved_labels or '[]'}")

        print(f"{'='*60}\n")

    def cleanup(self, batch_ids: list[str]):
        """清空测试数据"""
        for bid in batch_ids:
            try:
                self.kb.delete(bid)
            except Exception:
                pass

    def compare_configs(
        self,
        documents: list[EvalDocument],
        queries: list[EvalQuery],
        configs: list[dict] = None,
    ) -> None:
        """
        对比不同配置的评估结果。
        每种配置重新创建独立 KB → 插入 → 评估 → 输出对比表。
        """
        if configs is None:
            configs = [
                {"MAX_CHUNK_CHARS": 500, "OVERLAP_CHARS": 100, "GROUP_SIMILARITY_THRESHOLD": 0.5},
                {"MAX_CHUNK_CHARS": 300, "OVERLAP_CHARS": 50, "GROUP_SIMILARITY_THRESHOLD": 0.5},
                {"MAX_CHUNK_CHARS": 500, "OVERLAP_CHARS": 0, "GROUP_SIMILARITY_THRESHOLD": 0.5},
                {"MAX_CHUNK_CHARS": 300, "OVERLAP_CHARS": 0, "GROUP_SIMILARITY_THRESHOLD": 0.5},
                {"MAX_CHUNK_CHARS": 700, "OVERLAP_CHARS": 150, "GROUP_SIMILARITY_THRESHOLD": 0.5},
            ]

        all_results: list[EvalResult] = []

        for i, cfg in enumerate(configs):
            db_path = f"data/milvus_eval_config_{i}.db"

            # 临时修改 Config
            orig = {
                "MAX_CHUNK_CHARS": Config.MAX_CHUNK_CHARS,
                "OVERLAP_CHARS": Config.OVERLAP_CHARS,
                "GROUP_SIMILARITY_THRESHOLD": Config.GROUP_SIMILARITY_THRESHOLD,
            }
            Config.MAX_CHUNK_CHARS = cfg["MAX_CHUNK_CHARS"]
            Config.OVERLAP_CHARS = cfg["OVERLAP_CHARS"]
            Config.GROUP_SIMILARITY_THRESHOLD = cfg.get("GROUP_SIMILARITY_THRESHOLD", 0.5)

            print(f"\n📦 配置 {i+1}/{len(configs)}: "
                  f"chunk={cfg['MAX_CHUNK_CHARS']}, overlap={cfg['OVERLAP_CHARS']}, "
                  f"threshold={cfg.get('GROUP_SIMILARITY_THRESHOLD', 0.5)}")

            try:
                kb = KnowledgeBaseService.__new__(KnowledgeBaseService)
                # 手动初始化（绕过 __init__ 使用新的 config）
                from pymilvus import MilvusClient
                os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
                kb.client = MilvusClient(db_path)
                kb.collection = Config.MILVUS_COLLECTION
                kb.embedding = EmbeddingClient()
                kb.top_k = Config.KB_SEARCH_TOP_K
                kb.max_chunk_chars = Config.MAX_CHUNK_CHARS
                kb.overlap_chars = Config.OVERLAP_CHARS
                kb.group_threshold = Config.GROUP_SIMILARITY_THRESHOLD
                kb._ensure_collection()

                label_to_bid = {}
                for doc in documents:
                    label_to_bid[doc.label] = kb.add(doc.text)

                evaluator = RAGEvaluator(kb_service=kb)
                result = evaluator.evaluate(queries, documents, label_to_bid, top_k=5)
                result.config_desc = (
                    f"chunk={cfg['MAX_CHUNK_CHARS']}, overlap={cfg['OVERLAP_CHARS']}, "
                    f"threshold={cfg.get('GROUP_SIMILARITY_THRESHOLD', 0.5)}"
                )
                all_results.append(result)
                RAGEvaluator.report(result, title=f"配置 {i+1}")

            except Exception as e:
                logger.error("配置 %d 评估失败: %s", i, e)
            finally:
                # 恢复 Config
                Config.MAX_CHUNK_CHARS = orig["MAX_CHUNK_CHARS"]
                Config.OVERLAP_CHARS = orig["OVERLAP_CHARS"]
                Config.GROUP_SIMILARITY_THRESHOLD = orig["GROUP_SIMILARITY_THRESHOLD"]

                # 清理临时 db
                if os.path.exists(db_path):
                    os.remove(db_path)

        # 对比表
        if len(all_results) > 1:
            self._print_comparison(all_results)

    @staticmethod
    def _print_comparison(results: list[EvalResult]):
        """输出对比表格"""
        print(f"\n{'='*80}")
        print(f"  配置对比总结")
        print(f"{'='*80}")
        header = f"  {'配置':<42s} | {'Hit@K':>6s} | {'MRR':>6s} | {'Relevance':>9s} | {'Chunks':>6s}"
        print(header)
        print(f"  {'─'*42} | {'─'*6} | {'─'*6} | {'─'*9} | {'─'*6}")

        for r in results:
            print(
                f"  {r.config_desc:<42s} | {r.hit_at_k:>5.0%} | "
                f"{r.mrr:>6.4f} | {r.avg_relevance:>8.2f} | {r.chunks_per_doc:>6.1f}"
            )
        print(f"{'='*80}\n")
