import logging
import math
import os
import re
import uuid

from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema
from pymilvus.milvus_client.index import IndexParams

from config import Config
from services.embedding_client import EmbeddingClient

logger = logging.getLogger(__name__)


class KnowledgeBaseService:
    """本地知识库服务（Milvus Lite + 智谱 Embedding）"""

    def __init__(self):
        db_path = Config.MILVUS_DB_PATH
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)

        self.client = MilvusClient(db_path)
        self.collection = Config.MILVUS_COLLECTION
        self.embedding = EmbeddingClient()
        self.top_k = Config.KB_SEARCH_TOP_K
        self.max_chunk_chars = Config.MAX_CHUNK_CHARS
        self.overlap_chars = Config.OVERLAP_CHARS
        self.group_threshold = Config.GROUP_SIMILARITY_THRESHOLD
        self._ensure_collection()

    # ── Collection 初始化 ──

    def _ensure_collection(self):
        """如果 collection 不存在则创建"""
        if self.client.has_collection(self.collection):
            return

        schema = CollectionSchema(
            fields=[
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=8192),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=Config.EMBEDDING_DIM),
                FieldSchema(name="batch_id", dtype=DataType.VARCHAR, max_length=16),
                FieldSchema(name="group_id", dtype=DataType.VARCHAR, max_length=64),
                FieldSchema(name="chunk_index", dtype=DataType.INT32),
            ],
            enable_dynamic_field=False,
        )
        index_params = IndexParams()
        index_params.add_index(
            field_name="embedding",
            index_type="IVF_FLAT",
            metric_type="COSINE",
            params={"nlist": 128},
        )
        self.client.create_collection(
            collection_name=self.collection,
            schema=schema,
            index_params=index_params,
        )
        logger.info("知识库 collection '%s' 创建成功", self.collection)

    # ── 文本切块 ──

    def _split_text(self, text: str) -> list[str]:
        """按段落切分，超长段落按句子切分 + overlap"""
        paragraphs = re.split(r"\n\n|\n", text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        chunks: list[str] = []
        for para in paragraphs:
            if len(para) <= self.max_chunk_chars:
                chunks.append(para)
            else:
                chunks.extend(self._split_long_paragraph(para))
        return chunks

    def _split_long_paragraph(self, text: str) -> list[str]:
        """超长段落：先找到所有句子边界位置，然后从 max_chunk_chars 位置往前找最近的断句处切分"""
        # 找到所有句子结束位置（切分点）
        cut_points = [m.end() for m in re.finditer(r"[。！？；]", text)]
        if not cut_points:
            return self._force_split(text)

        chunks: list[str] = []
        start = 0

        while start < len(text):
            end = start + self.max_chunk_chars

            if end >= len(text):
                # 剩余内容不足一个 chunk
                chunks.append(text[start:])
                break

            # 从 end 位置往前找最近的断句处
            prev_cut = start
            for cp in cut_points:
                if cp <= end:
                    prev_cut = cp
                else:
                    break

            if prev_cut <= start:
                # 500 字符内没有断句点，强制切
                prev_cut = end

            chunks.append(text[start:prev_cut])
            # overlap: 从切分点往前取 overlap_chars
            overlap_start = max(prev_cut - self.overlap_chars, start)
            start = overlap_start

        return chunks

    def _force_split(self, text: str) -> list[str]:
        """无句子边界时强制按字数切分 + overlap"""
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.max_chunk_chars
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = end - self.overlap_chars
        return chunks

    # ── 语义分组 ──

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _group_chunks(self, embeddings: list[list[float]], batch_id: str) -> list[str]:
        """根据相邻 chunk 语义相似度分组，返回 group_id 列表"""
        if len(embeddings) <= 1:
            return [f"{batch_id}_0"] * len(embeddings)

        groups = [0]
        current_group = 0
        for i in range(1, len(embeddings)):
            sim = self._cosine_similarity(embeddings[i - 1], embeddings[i])
            if sim < self.group_threshold:
                current_group += 1
            groups.append(current_group)

        return [f"{batch_id}_{g}" for g in groups]

    # ── CRUD ──

    def add(self, text: str) -> str:
        """添加文本到知识库，切块 → embedding → 语义分组 → 存储，返回 batch_id"""
        batch_id = uuid.uuid4().hex[:8]

        chunks = self._split_text(text)
        if not chunks:
            return batch_id

        embeddings = self.embedding.embed(chunks)
        group_ids = self._group_chunks(embeddings, batch_id)

        data = []
        for i, (chunk, emb, gid) in enumerate(zip(chunks, embeddings, group_ids)):
            data.append({
                "text": chunk,
                "embedding": emb,
                "batch_id": batch_id,
                "group_id": gid,
                "chunk_index": i,
            })

        self.client.insert(collection_name=self.collection, data=data)
        group_count = len(set(group_ids))
        logger.info(
            "知识库添加 %d 个chunk (batch=%s, %d 个语义组)", len(chunks), batch_id, group_count
        )
        return batch_id

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """语义搜索，命中后拉取同组全部上下文"""
        top_k = top_k or self.top_k
        vector = self.embedding.embed_single(query)

        results = self.client.search(
            collection_name=self.collection,
            data=[vector],
            limit=top_k,
            output_fields=["text", "group_id"],
        )

        # 收集命中的 group_id 及最高分
        group_scores: dict[str, float] = {}
        for hits in results:
            for hit in hits:
                gid = hit["entity"]["group_id"]
                score = hit["distance"]
                if gid not in group_scores or score > group_scores[gid]:
                    group_scores[gid] = score

        if not group_scores:
            return []

        # 拉取同组全部 chunk 作为上下文
        filter_expr = " or ".join(f'group_id == "{gid}"' for gid in group_scores)
        all_chunks = self.client.query(
            collection_name=self.collection,
            filter=filter_expr,
            output_fields=["id", "text", "group_id", "chunk_index"],
            limit=1024,
        )

        # 按 group 分组并排序
        groups: dict[str, list] = {}
        for chunk in all_chunks:
            gid = chunk["group_id"]
            if gid not in groups:
                groups[gid] = []
            groups[gid].append(chunk)

        final = []
        for gid, chunks in groups.items():
            chunks.sort(key=lambda c: c["chunk_index"])
            full_text = "\n".join(c["text"] for c in chunks)
            final.append({
                "id": chunks[0]["id"],
                "text": full_text,
                "score": group_scores[gid],
            })

        final.sort(key=lambda x: x["score"], reverse=True)
        return final

    def delete(self, batch_id: str):
        """按 batch_id 删除整条原始文本的所有 chunk"""
        self.client.delete(
            collection_name=self.collection,
            filter=f'batch_id == "{batch_id}"',
        )
        logger.info("知识库删除 batch=%s", batch_id)

    def list_all(self) -> list[dict]:
        """查询全部条目，按 batch_id 分组返回"""
        results = self.client.query(
            collection_name=self.collection,
            filter="id >= 0",
            output_fields=["id", "text", "batch_id", "chunk_index"],
            limit=4096,
        )

        batches: dict[str, list] = {}
        for r in results:
            bid = r["batch_id"]
            if bid not in batches:
                batches[bid] = []
            batches[bid].append(r)

        grouped = []
        for bid, chunks in batches.items():
            chunks.sort(key=lambda c: c["chunk_index"])
            full_text = "\n".join(c["text"] for c in chunks)
            grouped.append({
                "batch_id": bid,
                "text": full_text,
                "chunk_count": len(chunks),
            })
        return grouped

    def count(self) -> int:
        """返回知识库 chunk 总数"""
        stats = self.client.get_collection_stats(self.collection)
        return stats.get("row_count", 0)
