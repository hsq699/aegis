from langchain_core.messages import AIMessage, BaseMessage
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command

import time
import uuid

from .schemas import InsuranceAgentState, Intent
from .intent_router import router
from .chitchat import init_chitchat_agent
from .insurance_advisor import init_insurance_advisor
from .claim_advisor import init_claim_advisor
from app.core.logging import get_logger

logger = get_logger(__name__)

# 1.定义节点

# 1.1.意图识别节点
def route_node(state: InsuranceAgentState) -> Command[Intent]:
    # 获取上一轮的路由结果
    previous_workflow = state.get("active_workflow", "")
    # 获取用户本轮的提问问题
    messages = state['messages']
    # 准备上下文
    previous_ai_message = find_previous_ai_message(messages)
    context = f"上一轮工作流：{previous_workflow} \n 上一轮AI回复的信息：{previous_ai_message}"

    # 调用路由工具，完成意图识别
    result = router.route(messages[-1].text, context)

    if isinstance(result, str):
        # 当前识别出的是寒暄，直接返回固定回复结果
        return Command(
            update={
                "active_workflow": "chitchat",
                "previous_workflow": previous_workflow,
                "messages": [AIMessage(content=result)]
            },
            goto=END
        )

    return Command(
        update={
            "active_workflow": result.intent,
            "previous_workflow": previous_workflow
        },
        goto=result.intent
    )

def find_previous_ai_message(messages: list[BaseMessage]) -> str:
    """查找本轮用户消息之前最近一条可展示的AI回复"""

    for message in reversed(messages[:-1]):
        # 跳过非AIMessage
        if not isinstance(message, AIMessage):
            continue
        # 跳过工具消息
        if message.tool_calls:
            continue
        # 如果是正常AIMessage，直接返回
        if message.text:
            return message.text
    # 如果是空消息
    return ""

# 1.2.保险方案推荐咨询节点
# def recommendation_node(state: InsuranceAgentState):
#     return {"messages": [AIMessage("保险方案推荐功能尚未完成~")]}

# 1.3.理赔咨询节点：由理赔顾问子图接管（见 init_claim_advisor）
#     子图复用条款检索工具，回答结构为「结论 -> 依据 -> 下一步」

# 1.4.闲聊节点
# def chitchat_node(state: InsuranceAgentState):
#     return {"messages": [AIMessage("哈哈，欢迎你来到安心保商城，今天聊点啥~")]}

# 1.5.人工：生成可追溯的工单号，并记录到结构化日志供坐席系统对接
def _make_ticket_no() -> str:
    return f"CS{time.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"


def human_handoff_node(state: InsuranceAgentState):
    ticket_no = _make_ticket_no()
    query = ""
    if state.get("messages"):
        query = state["messages"][-1].text or ""

    # 工单落日志；后续可替换为写入坐席系统的 tickets 表
    logger.warning(
        "handoff.enqueued",
        ticket_no=ticket_no,
        query=query[:200],
        previous_workflow=state.get("previous_workflow", ""),
    )

    return {
        "messages": [AIMessage(
            f"已为您登记人工服务，工单号 {ticket_no}。"
            "坐席工作时间为工作日 9:00-18:00，请保持手机畅通；"
            "如需补充材料，可在对话中直接发送，会一并转给坐席。"
        )]
    }

# 1.6.fallback：不装作听懂，给出可操作的四条入口
def fallback_node(state: InsuranceAgentState):
    return {
        "messages": [AIMessage(
            "这句话我没把握接准，怕答偏了反而误导你。可以换个说法，或直接说下面任一类：\n"
            "1. 想了解某类保险（医疗 / 重疾 / 寿险 / 意外）\n"
            "2. 想问某个产品的条款细节\n"
            "3. 想出险报案、咨询理赔材料和流程\n"
            "4. 需要人工坐席跟进"
        )]
    }

# 2.创建Graph，用Edge连接Node
async def init_insurance_agent(checkpointer):
    # 建造器
    builder = StateGraph(InsuranceAgentState)

    # 添加节点
    builder.add_node("route", route_node)
    builder.add_node("recommendation_plan",await init_insurance_advisor())
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("claim", await init_claim_advisor())
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)

    # 添加Edge，连Node
    builder.add_edge(START, "route")
    builder.add_edge("recommendation_plan", END)
    builder.add_edge("claim", END)
    builder.add_edge("human_handoff", END)
    builder.add_edge("fallback", END)
    builder.add_edge("chitchat", END)

    # 编译Graph
    return builder.compile(checkpointer=checkpointer)