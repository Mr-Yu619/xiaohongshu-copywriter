import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # 智谱GLM配置
    ZHIPUAI_API_KEY = os.getenv("ZHIPUAI_API_KEY", "")
    GLM_MODEL = os.getenv("GLM_MODEL", "glm-4-flash")

    # 博查搜索配置
    BOCHA_API_KEY = os.getenv("BOCHA_API_KEY", "")
    BOCHA_SEARCH_URL = "https://api.bochaai.com/v1/web-search"
    BOCHA_SEARCH_COUNT = 8

    # 评估Agent阈值：低于此分数会触发重写
    EVALUATE_PASS_SCORE = 7.0
    # 最大重写次数
    MAX_REWRITE_ROUNDS = 2

    # 知识库配置
    MILVUS_DB_PATH = os.getenv("MILVUS_DB_PATH", "data/milvus_kb.db")
    MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "knowledge_base")
    EMBEDDING_MODEL = "embedding-3"
    EMBEDDING_DIM = 2048
    KB_SEARCH_TOP_K = 5
    MAX_CHUNK_CHARS = 500
    OVERLAP_CHARS = 100
    GROUP_SIMILARITY_THRESHOLD = 0.5

    # LLM调用参数
    LLM_TEMPERATURE = 0.7
    LLM_MAX_TOKENS = 4096

    @classmethod
    def validate(cls) -> list[str]:
        """启动时校验必要配置，返回错误列表"""
        errors = []
        if not cls.ZHIPUAI_API_KEY:
            errors.append("ZHIPUAI_API_KEY 未配置，请在 .env 文件中设置")
        if not cls.BOCHA_API_KEY:
            errors.append("BOCHA_API_KEY 未配置，请在 .env 文件中设置（搜索功能将不可用）")
        return errors
