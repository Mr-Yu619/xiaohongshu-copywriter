import logging
from typing import List, Dict

import requests

from config import Config

logger = logging.getLogger(__name__)


class SearchClient:
    """博查AI搜索API封装"""

    def __init__(self):
        self.api_key = Config.BOCHA_API_KEY
        self.base_url = Config.BOCHA_SEARCH_URL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _parse_results(self, data: dict) -> List[Dict]:
        """从API返回的JSON中解析搜索结果列表"""
        results = []
        web_pages = data.get("data", {}).get("webPages", {}).get("value", [])
        if not web_pages:
            web_pages = data.get("data", {}).get("value", [])
        if not web_pages:
            web_pages = data.get("webPages", {}).get("value", [])

        for page in web_pages:
            results.append({
                "title": page.get("name", page.get("title", "")),
                "url": page.get("url", page.get("link", "")),
                "snippet": page.get("snippet", page.get("description", "")),
            })

        return results

    def search(self, query: str, count: int = None) -> List[Dict]:
        """
        调用博查Web Search API进行搜索。

        Args:
            query: 搜索关键词
            count: 返回结果数量

        Returns:
            搜索结果列表，每项包含 title, url, snippet 字段
        """
        count = count or Config.BOCHA_SEARCH_COUNT

        payload = {
            "query": query,
            "count": count,
            "summary": True,
        }

        try:
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            logger.error("搜索请求失败: %s", e)
            return []

        return self._parse_results(data)

    def search_with_summary(self, query: str) -> Dict:
        """
        搜索并返回结果列表和AI摘要。

        Returns:
            {"results": [...], "summary": "AI摘要文本"}
        """
        payload = {
            "query": query,
            "count": Config.BOCHA_SEARCH_COUNT,
            "summary": True,
        }

        try:
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            logger.error("搜索请求失败: %s", e)
            return {"results": [], "summary": ""}

        results = self._parse_results(data)

        summary = data.get("data", {}).get("summary", "")
        if not summary:
            summary = data.get("summary", "")

        return {
            "results": results,
            "summary": summary,
        }
