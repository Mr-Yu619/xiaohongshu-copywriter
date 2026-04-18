import logging

from agents.base import BaseAgent
from models.schemas import State, SearchMaterial, SearchResult
from services.search_client import SearchClient

logger = logging.getLogger(__name__)


class SearcherAgent(BaseAgent):
    """搜索Agent：根据大纲中的关键词搜索网络信息，整合为结构化素材"""

    name = "Searcher"
    description = "根据大纲搜索关键词，调用博查API搜集背景素材"

    def __init__(self):
        super().__init__()
        self.search_client = SearchClient()
        self._kb_service = None

    @property
    def kb_service(self):
        if self._kb_service is None:
            try:
                from services.kb_service import KnowledgeBaseService
                self._kb_service = KnowledgeBaseService()
            except Exception as e:
                logger.warning("知识库初始化失败: %s", e)
        return self._kb_service

    def run(self, state: State, extra_keywords: list[str] = None) -> State:
        """
        从state中读取outline.search_keywords，逐个搜索并整合结果。
        extra_keywords: 补充搜索关键词（来自Evaluator诊断）
        """
        keywords = list(state.outline.search_keywords)
        if extra_keywords:
            keywords.extend(extra_keywords)
        all_results: list[SearchResult] = []
        summaries: list[str] = []

        # 1. 搜本地知识库（毫秒级）
        try:
            if self.kb_service:
                kb_query = " ".join(keywords[:3])
                kb_results = self.kb_service.search(kb_query)
                for item in kb_results:
                    all_results.append(SearchResult(
                        title=f"知识库 #{item['id']}",
                        url="",
                        snippet=item["text"][:200],
                        query="知识库",
                    ))
                if kb_results:
                    logger.info("知识库命中 %d 条结果", len(kb_results))
        except Exception as e:
            logger.warning("知识库搜索失败: %s", e)

        # 2. 搜网络（原有逻辑不变）
        for keyword in keywords:
            logger.info("搜索: %s", keyword)
            search_data = self.search_client.search_with_summary(keyword)

            for item in search_data["results"]:
                all_results.append(SearchResult(
                    title=item["title"],
                    url=item["url"],
                    snippet=item["snippet"],
                    query=keyword,
                ))

            if search_data["summary"]:
                summaries.append(f"【{keyword}】{search_data['summary']}")

        # 3. 合并，写入 state
        state.search_material = SearchMaterial(
            keywords_used=keywords,
            ai_summary="\n\n".join(summaries),
            results=all_results,
        )

        logger.info("共获取 %d 条搜索结果", len(all_results))
