"""RAG 评估 CLI 入口

用法:
    # 单次评估（使用当前 config 参数）
    conda run -n redBook python -m eval.run_eval

    # 对比不同切块参数
    conda run -n redBook python -m eval.run_eval --compare
"""

import argparse
import logging
import os
import sys
import time

# 让 eval/ 下的模块能导入项目根目录的包
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.dataset import load_dataset
from eval.rag_evaluator import RAGEvaluator
from services.kb_service import KnowledgeBaseService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_single():
    """单次评估模式"""
    db_path = "data/milvus_eval.db"

    try:
        # 创建独立 KB
        logger.info("创建评估用知识库: %s", db_path)
        kb = KnowledgeBaseService.__new__(KnowledgeBaseService)
        from pymilvus import MilvusClient
        from config import Config
        from services.embedding_client import EmbeddingClient

        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        kb.client = MilvusClient(db_path)
        kb.collection = Config.MILVUS_COLLECTION
        kb.embedding = EmbeddingClient()
        kb.top_k = Config.KB_SEARCH_TOP_K
        kb.max_chunk_chars = Config.MAX_CHUNK_CHARS
        kb.overlap_chars = Config.OVERLAP_CHARS
        kb.group_threshold = Config.GROUP_SIMILARITY_THRESHOLD
        kb._ensure_collection()

        evaluator = RAGEvaluator(kb_service=kb)

        # 加载数据集
        documents, queries = load_dataset()
        logger.info("数据集: %d 条文档, %d 条查询", len(documents), len(queries))

        # 插入文档
        logger.info("插入测试文档...")
        label_to_bid = evaluator.setup(documents)

        # 评估
        logger.info("开始评估...")
        start = time.time()
        config_desc = (
            f"chunk={Config.MAX_CHUNK_CHARS}, overlap={Config.OVERLAP_CHARS}, "
            f"threshold={Config.GROUP_SIMILARITY_THRESHOLD}"
        )
        result = evaluator.evaluate(queries, documents, label_to_bid, top_k=5)
        result.config_desc = config_desc
        cost = time.time() - start

        RAGEvaluator.report(result, title="RAG 评估报告（当前配置）")
        logger.info("评估完成，耗时 %.1fs", cost)

    finally:
        # 清理
        if os.path.exists(db_path):
            os.remove(db_path)
            logger.info("已清理临时数据库")


def run_compare():
    """配置对比模式"""
    documents, queries = load_dataset()
    logger.info("数据集: %d 条文档, %d 条查询", len(documents), len(queries))

    evaluator = RAGEvaluator()
    evaluator.compare_configs(documents, queries)


def main():
    parser = argparse.ArgumentParser(description="RAG 评估工具")
    parser.add_argument("--compare", action="store_true", help="对比不同切块参数配置")
    args = parser.parse_args()

    if args.compare:
        run_compare()
    else:
        run_single()


if __name__ == "__main__":
    main()
