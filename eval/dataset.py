"""RAG 评估数据集：测试文档 + 查询 + ground truth"""

from dataclasses import dataclass, field


@dataclass
class EvalDocument:
    text: str
    label: str


@dataclass
class EvalQuery:
    query: str
    expected_labels: list[str]
    category: str  # "exact" / "fuzzy" / "noise"


def load_dataset() -> tuple[list[EvalDocument], list[EvalQuery]]:
    """加载评估数据集，返回 (documents, queries)"""

    documents = [
        # ── 1. 短文本：推文风格（多换行，语义连贯） ──
        EvalDocument(
            label="tweet_coffee",
            text=(
                "今天发现了一家超棒的咖啡店\n"
                "环境特别有氛围感，很适合拍照打卡\n"
                "拿铁拉花也太好看了吧\n"
                "关键是味道很正，豆子明显是精品级别\n"
                "下次一定要带闺蜜一起来\n"
                "地址在南京西路，地铁静安寺站步行5分钟\n"
                "人均大概四五十，性价比很高\n"
                "推荐他们的桂花拿铁和抹茶芝士蛋糕"
            ),
        ),

        # ── 2. 长文本：品牌介绍（多段落，话题跳跃） ──
        EvalDocument(
            label="brand_intro",
            text=(
                "小满茶是一个新式茶饮品牌，成立于2022年，总部位于上海。品牌主打鲜果茶和轻乳茶，"
                "目标用户是18-30岁年轻女性群体。\n"
                "\n"
                "品牌名称取自二十四节气中的「小满」，寓意将满未满，一切刚刚好。"
                "这体现了品牌追求平衡、自然、不过度的产品理念。\n"
                "\n"
                "量子计算是下一代计算技术的核心方向，有望在密码学、药物研发等领域带来革命性变化。\n"
                "\n"
                "目前小满茶在全国已开设超过200家门店，覆盖北上广深及新一线城市的核心商圈。"
                "2024年完成B轮融资，估值超10亿人民币。"
            ),
        ),

        # ── 3. 长文本：产品信息 ──
        EvalDocument(
            label="product_info",
            text=(
                "小满茶的产品线分为三大系列：鲜果茶系列、轻乳茶系列和纯茶系列。\n"
                "\n"
                "鲜果茶系列使用当季新鲜水果，坚持0奶精0植脂末的原则，所有饮品均在门店现制。"
                "明星产品包括满杯草莓、霸气芒果、多肉葡萄，价格区间为15-25元。\n"
                "\n"
                "轻乳茶系列选用高山原叶茶底搭配鲜牛奶，口感清爽不腻。"
                "招牌产品桂花乌龙轻乳茶在社交媒体上获得超过50万次晒单推荐。\n"
                "\n"
                "纯茶系列面向养生人群，提供冷泡乌龙、茉莉银针等选择，价格12-18元。"
                "所有产品均可免费调整甜度和冰度。"
            ),
        ),

        # ── 4. 超长单段（>500 字符，无段落分隔） ──
        EvalDocument(
            label="long_paragraph",
            text=(
                "在小红书运营中，文案的标题是决定用户是否点击的第一要素。一个好的标题应该具备以下特征："
                "首先是信息量要足够，让用户一眼就能判断这篇笔记值不值得看；"
                "其次是情绪价值要到位，能够引发用户的共鸣或好奇心；"
                "第三是关键词要精准，有助于平台算法推荐和用户主动搜索。"
                "常见的标题公式包括数字型（如「3个让你惊艳的旅行目的地」）、"
                "反差型（如「月薪3千也能住五星级酒店」）、"
                "疑问型（如「为什么你的皮肤越来越差？」）以及清单型（如「新手必看的10个避坑指南」）。"
                "在实际操作中，建议每篇笔记准备3-5个备选标题，通过AB测试找出点击率最高的那个。"
                "此外，标题中适当加入emoji可以提升视觉吸引力，但不宜超过3个。"
                "记住，标题不是内容的概括，而是内容的钩子，你的目标是让用户忍不住点进来。"
            ),
        ),

        # ── 5. 混合文本（短段+长段交替） ──
        EvalDocument(
            label="marketing_tips",
            text=(
                "小红书爆款文案的核心秘诀就六个字：说人话、给价值。\n"
                "\n"
                "很多品牌在做小红书营销时最大的误区就是把公众号文章直接搬过来。"
                "但小红书的用户心理和公众号完全不同，他们是在「逛」而不是在「读」，"
                "所以你的文案必须像和朋友聊天一样自然。不要用「尊敬的用户」，"
                "要用「姐妹们」「宝子们」这样的称呼拉近距离。"
                "排版上要注意多用空行和分段，每段不超过3句话，让阅读没有压力。\n"
                "\n"
                "内容要有干货\n"
                "\n"
                "不管是种草还是分享经验，都要给用户提供实实在在的价值。"
                "可以是省钱攻略、使用技巧、避坑指南，总之让用户觉得「这篇笔记我收藏了不亏」。\n"
                "\n"
                "发布时间也有讲究，工作日中午12点和晚上8点是流量高峰期，"
                "周末下午3点到5点也不错。发布后前30分钟的互动数据对推荐算法影响最大，"
                "所以可以提前准备好回复话术，及时和评论互动提升笔记权重。"
            ),
        ),
    ]

    queries = [
        # ── 精确查询（明确指向某个文档） ──
        EvalQuery(query="小满茶是什么品牌", expected_labels=["brand_intro"], category="exact"),
        EvalQuery(query="鲜果茶系列有哪些产品", expected_labels=["product_info"], category="exact"),
        EvalQuery(query="小红书标题怎么写", expected_labels=["long_paragraph"], category="exact"),
        EvalQuery(query="小红书文案写作技巧", expected_labels=["marketing_tips"], category="exact"),
        EvalQuery(query="咖啡店推荐", expected_labels=["tweet_coffee"], category="exact"),

        # ── 模糊查询（语义相近但用词不同） ──
        EvalQuery(query="新茶饮品牌有哪些", expected_labels=["brand_intro"], category="fuzzy"),
        EvalQuery(query="茶饮产品的价格和种类", expected_labels=["product_info"], category="fuzzy"),
        EvalQuery(query="怎么写吸引人的标题", expected_labels=["long_paragraph"], category="fuzzy"),
        EvalQuery(query="社交媒体运营的注意事项", expected_labels=["marketing_tips"], category="fuzzy"),
        EvalQuery(query="上海有什么好喝的咖啡", expected_labels=["tweet_coffee"], category="fuzzy"),

        # ── 干扰查询（与某文档部分相关但主要指向另一个） ──
        EvalQuery(
            query="小满茶的桂花乌龙轻乳茶怎么样",
            expected_labels=["product_info"],
            category="noise",
        ),
        EvalQuery(
            query="新茶饮品牌的产品线有哪些",
            expected_labels=["product_info"],
            category="noise",
        ),
        EvalQuery(
            query="笔记发布时间和互动技巧",
            expected_labels=["marketing_tips"],
            category="noise",
        ),
        EvalQuery(
            query="量子计算的发展方向",
            expected_labels=["brand_intro"],
            category="noise",
        ),
        EvalQuery(
            query="南京西路的咖啡店地址",
            expected_labels=["tweet_coffee"],
            category="noise",
        ),
    ]

    return documents, queries
