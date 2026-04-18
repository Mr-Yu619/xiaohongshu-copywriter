from dataclasses import dataclass, field
from typing import Optional, List, Dict

from pydantic import BaseModel


# ============================================================
# Pydantic 模型 — 用于LLM输出的结构化解析
# ============================================================

class OutlineOutput(BaseModel):
    """Planner Agent 的LLM输出结构"""

    target_audience: str = "小红书用户"
    core_points: List[str] = []
    content_direction: str = ""
    tone: str = "干货分享"
    search_keywords: List[str] = []


class ReviewItem(BaseModel):
    """Reviewer Agent 对单条搜索结果的审核"""

    index: int = 0
    credibility: int = 5
    reason: str = ""


class ReviewOutput(BaseModel):
    """Reviewer Agent 的LLM输出结构"""

    items: List[ReviewItem] = []
    summary: str = ""


class DraftOutput(BaseModel):
    """Writer Agent 的LLM输出结构"""

    title: str = ""
    body: str = ""
    tags: List[str] = []


class EvaluationOutput(BaseModel):
    """Evaluator Agent 的LLM输出结构"""

    scores: Dict[str, float] = {}
    strengths: List[str] = []
    weaknesses: List[str] = []
    suggestions: str = ""
    diagnosis: str = ""                   # 问题诊断
    action: str = "rewrite_only"          # "rewrite_only" / "re_search" / "re_plan"
    recommended_keywords: List[str] = []  # action=re_search 时建议搜索的关键词


# ============================================================
# 业务数据模型 — Agent之间传递的数据
# ============================================================

@dataclass
class State:
    """Agent之间共享的状态，在整个Pipeline中流转"""

    topic: str = ""
    outline: Optional[OutlineOutput] = None
    search_material: Optional["SearchMaterial"] = None
    reviewed_material: Optional["ReviewedMaterial"] = None
    draft: Optional["Draft"] = None
    evaluation: Optional["Evaluation"] = None


@dataclass
class SearchResult:
    """搜索Agent返回的单条搜索结果"""

    title: str
    url: str
    snippet: str
    query: str = ""


@dataclass
class SearchMaterial:
    """搜索Agent整合后的搜索素材"""

    keywords_used: List[str] = field(default_factory=list)
    ai_summary: str = ""
    results: List[SearchResult] = field(default_factory=list)


@dataclass
class ReviewedMaterial:
    """审核Agent审核后的素材"""

    verified_results: List[Dict] = field(default_factory=list)
    removed_results: List[Dict] = field(default_factory=list)
    review_summary: str = ""


@dataclass
class Draft:
    """写作Agent生成的文案初稿"""

    title: str
    body: str
    tags: List[str] = field(default_factory=list)
    rewrite_count: int = 0


@dataclass
class Evaluation:
    """评估Agent的评估结果"""

    overall_score: float = 0
    scores: Dict[str, float] = field(default_factory=dict)
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    suggestions: str = ""
    passed: bool = False
    diagnosis: str = ""
    action: str = "rewrite_only"
    recommended_keywords: List[str] = field(default_factory=list)
