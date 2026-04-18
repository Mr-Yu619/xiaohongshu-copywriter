import logging

import streamlit as st

from config import Config
from services.chat_service import ChatService

# 配置日志（Streamlit 里不需要在终端打印）
logging.basicConfig(level=logging.WARNING)

# 页面配置
st.set_page_config(
    page_title="小红书文案智能助手",
    page_icon="📝",
    layout="centered",
)

# 初始化 ChatService（整个会话复用同一个实例）
if "chat_service" not in st.session_state:
    st.session_state.chat_service = ChatService()

if "messages" not in st.session_state:
    st.session_state.messages = []

chat = st.session_state.chat_service


def render_draft(result: dict):
    """渲染最终文案结果"""
    content = result["content"]
    lines = content.split("\n")
    title = ""
    body_lines = []
    tags = ""
    meta = ""

    for line in lines:
        if line.startswith("标题："):
            title = line[3:].strip()
        elif line.startswith("标签："):
            tags = line[3:].strip()
        elif "文案生成完成" in line or "文案已根据反馈修改" in line:
            meta = line.strip()
        elif line.strip():
            body_lines.append(line)

    st.markdown(f"<p style='color:gray;font-size:0.85em'>{meta}</p>", unsafe_allow_html=True)
    st.markdown(f"### {title}")
    st.markdown("\n\n".join(body_lines))
    st.markdown(f"<p style='color:#0066cc'>{tags}</p>", unsafe_allow_html=True)
    st.divider()


# ── 侧边栏 ──
with st.sidebar:
    st.header("控制面板")
    if st.button("新对话", use_container_width=True):
        chat.new_session()
        st.session_state.messages = []
        st.rerun()

    st.caption("---")

    # 知识库管理
    with st.expander("知识库管理", expanded=False):
        try:
            from services.kb_service import KnowledgeBaseService
            kb = KnowledgeBaseService()
        except Exception as e:
            st.error(f"知识库不可用: {e}")
            kb = None

        kb_text = st.text_area("添加素材", placeholder="输入品牌介绍、产品信息、历史爆款文案等...", height=120, key="kb_input", disabled=kb is None)
        if st.button("添加到知识库", use_container_width=True, type="primary", disabled=kb is None):
            if kb_text.strip():
                try:
                    batch_id = kb.add(kb_text.strip())
                    st.success(f"已添加")
                except Exception as e:
                    st.error(f"添加失败: {e}")
            else:
                st.warning("请输入内容")

        col_view, col_clear = st.columns(2)
        with col_view:
            if st.button("查看知识库", disabled=kb is None):
                st.session_state["kb_show"] = True
        with col_clear:
            if st.button("清空知识库", type="secondary", disabled=kb is None):
                try:
                    items = kb.list_all()
                    for item in items:
                        kb.delete(item["batch_id"])
                    st.session_state.pop("kb_show", None)
                    st.success("已清空")
                except Exception as e:
                    st.error(f"清空失败: {e}")

        if st.session_state.get("kb_show") and kb:
            try:
                items = kb.list_all()
                total_chunks = kb.count()
                st.caption(f"共 {len(items)} 条素材，{total_chunks} 个分块")
                for idx, item in enumerate(items, 1):
                    with st.container():
                        cols = st.columns([1, 18, 2, 1])
                        with cols[0]:
                            st.caption(f"{idx}")
                        with cols[1]:
                            preview = item["text"][:100] + ("..." if len(item["text"]) > 100 else "")
                            st.text(preview)
                        with cols[2]:
                            st.caption(f"{item['chunk_count']}块")
                        with cols[3]:
                            if st.button("✕", key=f"kb_del_{item['batch_id']}"):
                                kb.delete(item["batch_id"])
                                st.rerun()
            except Exception as e:
                st.error(f"读取失败: {e}")

    st.caption("---")
    st.caption("使用方式：")
    st.caption("• 直接输入消息聊天")
    st.caption("• 输入文案主题自动生成")
    st.caption("• 对文案提反馈进行改进")

# ── 主标题 ──
st.title("📝 小红书文案智能助手")

# ── 历史消息渲染 ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["type"] == "chat":
            st.markdown(msg["content"])
        elif msg["type"] in ("pipeline", "feedback"):
            render_draft(msg)

# ── 用户输入 ──
if prompt := st.chat_input("输入消息..."):
    # 显示用户消息
    st.session_state.messages.append({"role": "user", "type": "chat", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 获取第一个事件判断类型
    with st.chat_message("assistant"):
        with st.spinner("识别意图中..."):
            stream = chat.handle_message_stream(prompt)
            first = next(stream, None)

        if first is None:
            st.error("没有收到回复")
            st.stop()

        # ── 情况1: pipeline / feedback 的 progress 事件 ──
        if isinstance(first, dict) and first.get("type") == "progress":
            label = "正在生成文案..."
            if first.get("step") == "start":
                label = first.get("label", label)

            with st.status(label, expanded=True) as status:
                final_result = None
                for event in stream:
                    etype = event.get("type")
                    elabel = event.get("label", "")

                    if etype == "progress":
                        step = event.get("step")
                        if step == "agent":
                            st.markdown(f"**{elabel}** ...")
                        elif step == "detail":
                            st.markdown(f"  ✓ {elabel}")
                        elif step == "skip":
                            st.markdown(f"  ⚠ {elabel}")
                        elif step == "rewrite":
                            st.markdown(f"🔄 **{elabel}**")
                        elif step == "error":
                            st.markdown(f"❌ {elabel}")
                        elif step == "done":
                            st.markdown(f"✅ **完成** — {elabel}")
                    elif etype == "result":
                        final_result = event

                if final_result:
                    status.update(label="生成完成!", state="complete")

                    # 保存到消息历史
                    st.session_state.messages.append({
                        "role": "assistant",
                        "type": final_result["msg_type"],
                        "content": final_result["content"],
                    })
                    render_draft(final_result)
                else:
                    status.update(label="生成失败", state="error")
                    st.error("生成过程中出现错误")

        # ── 情况2: 简短 chat 回复（单个 dict） ──
        elif isinstance(first, dict):
            result = first
            st.session_state.messages.append({
                "role": "assistant",
                "type": result.get("type", "chat"),
                "content": result["content"],
            })
            st.markdown(result["content"])

        # ── 情况3: 流式 chat（文本片段） ──
        else:
            def text_stream():
                yield first
                for chunk in stream:
                    yield chunk

            full_content = st.write_stream(text_stream())
            st.session_state.messages.append({
                "role": "assistant",
                "type": "chat",
                "content": full_content,
            })
