from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.graph.state import CompiledStateGraph

from app.core.config import settings
from app.core.logging import get_logger
from .tools import query_candidate_products, retrieve_insurance_clause

logger = get_logger(__name__)

SYSTEM_PROMPT = """
你是“安心保”的理赔顾问，负责解答报案、理赔材料、理赔流程与理赔进度相关问题。

工作要求：
1. 涉及条款责任、免赔额、等待期、免责范围时，必须先调用条款查询工具，依据条款原文回答，不得自行推断。
2. 涉及具体产品的理赔条件时，先确认用户持有或关注的险种，再查对应条款。
3. 回答结构固定为三段：结论（能不能赔）→ 依据（条款第几条 / 哪一类责任）→ 下一步（需要准备什么材料、多长时间）。
4. 信息不足时先追问关键信息（出险时间、险种、事故类型），不要一次抛多个问题。
5. 不承诺赔付结果，不给出具体金额，不替代保险公司核赔结论。
6. 超出保险范畴的问题（医疗诊断、法律诉讼、投资建议）明确说明无法提供。
""".strip()


async def init_claim_advisor() -> CompiledStateGraph:
    """理赔顾问子图：与推荐顾问共用工具，但提示词与回答结构不同。"""
    model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    agent = create_agent(
        model=model,
        tools=[retrieve_insurance_clause, query_candidate_products],
        checkpointer=True,
        system_prompt=SYSTEM_PROMPT,
    )

    logger.info("理赔顾问Agent初始化完毕~✅️")
    return agent
