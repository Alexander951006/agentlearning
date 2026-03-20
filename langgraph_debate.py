"""
LangGraph 版本的反思与辩论机制 — Supervisor 模式 (修复版)

核心修改点：
1. 修复图结构：trader_tools 执行后回到 trader，让交易员看到执行结果。
2. 修复路由规则：Supervisor 增加了处理人类确认后指令的规则。
3. 增加出口标记：Researcher 增加 [[RESEARCH_DONE]] 防止无限循环。
"""

import os
import sys
import json
import re
from typing import Annotated, Literal, Sequence, TypedDict

# Windows 控制台 UTF-8 支持
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# 假设你本地有这些模块，如果没有请替换为 mock 函数
from tools import get_stock_price, buy_stock, sell_stock
from memory_tools import save_fact, read_all_facts

load_dotenv()

# ============================================================
# 1. 定义 LangChain 工具
# ============================================================

@tool
def stock_price_tool(stock_code: str) -> str:
    """获取指定股票的当前价格信息。"""
    return get_stock_price(stock_code)

@tool
def buy_stock_tool(stock_code: str) -> str:
    """买入指定股票。"""
    return buy_stock(stock_code)

@tool
def sell_stock_tool(stock_code: str) -> str:
    """卖出指定股票。"""
    return sell_stock(stock_code)

@tool
def save_fact_tool(key: str, fact: str) -> str:
    """将用户的重要长期事实永久保存到记忆中。"""
    return save_fact(key, fact)

@tool
def read_all_facts_tool() -> str:
    """读取之前保存的所有用户长期记忆事实。"""
    return read_all_facts()

researcher_tools = [stock_price_tool, save_fact_tool, read_all_facts_tool]
trader_tools = [buy_stock_tool, sell_stock_tool]

# ============================================================
# 2. 初始化 LLM
# ============================================================

llm = ChatOpenAI(
    model="MiniMax-M2.5",
    temperature=0.2,
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base=os.getenv("OPENAI_BASE_URL"),
)

researcher_llm = llm.bind_tools(researcher_tools)
trader_llm = llm.bind_tools(trader_tools)
reviewer_llm = llm  # 风控官不需要工具

# ============================================================
# 3. Supervisor 的 Pydantic 结构化输出与 Prompt
# ============================================================

class RouterDecision(BaseModel):
    """Supervisor 路由决策"""
    next: Literal["researcher", "trader", "reviewer", "human", "FINISH"] = Field(
        description="下一个应该执行的节点"
    )
    reasoning: str = Field(
        description="做出该路由决策的简短理由"
    )

# 保留你原有的 JSON 模式以兼容 MiniMax 的 reasoning_split 特性
supervisor_llm = llm.bind(
    response_format={"type": "json_object"},
    extra_body={"reasoning_split": True}
)

# [修复] 补充了人类回复后的流转规则，并引入了 RESEARCH_DONE 标记
SUPERVISOR_PROMPT = """你是一个多智能体系统的 Supervisor（调度器）。
你根据当前对话上下文，决定下一步应该由哪个智能体来执行。

可选的节点：
- researcher：负责查询记忆、获取股价等事实信息
- trader：负责起草交易计划、修改计划、执行交易
- reviewer：负责审查交易计划的风控合规性
- human：负责确认最终交易计划
- FINISH：结束整个工作流

分配规则（严格判定优先级）：
1. 🔍 **获取事实**：如果对话中没查到股价或代码，且 researcher 还没输出 [[RESEARCH_DONE]] → researcher。
2. 📝 **起草/修改计划**：如果 researcher 刚输出 [[RESEARCH_DONE]]，或者刚被 reviewer [[REJECTED]]/[[APPROVED]] → trader。
3. ⚖️ **风控审查**：如果最新一条消息是 trader 发出的且包含 [[WAIT_FOR_REVIEW]] → reviewer。
4. 👤 **人类确认**：如果最新一条消息是 trader 发出的且包含 [[WAIT_FOR_CONFIRM]] → human。
5. ⚡ **执行交易**：如果最新一条消息是人类回复的（如“执行”或“取消”） → trader（让它去调用工具或取消）。
6. 🏁 **结束任务**：如果 trader 已经成功执行了买卖工具并返回了结果，或者用户明确要求取消任务 → FINISH。

你必须输出 JSON 格式：
{"next": "researcher", "reasoning": "说明理由"}
"""

# ============================================================
# 4. Agent Prompts
# ============================================================

# [修复] 强制要求输出 [[RESEARCH_DONE]] 防止无限循环
RESEARCHER_PROMPT = """你是一个数据研究员。
你的任务：
1. 查记忆 (read_all_facts_tool)
2. 查股价 (stock_price_tool)
3. 存事实 (save_fact_tool)
完成后直接陈述事实，**严禁向用户提问，严禁建议交易**。
**重要：当你认为信息收集完毕，无需再调用工具时，必须在回复的末尾加上 [[RESEARCH_DONE]]**"""

# [修复] 增加了工具执行后的行为指导
TRADER_PROMPT = """你是一个交易员。
1. **拿到新股价后**：草拟计划，末尾写 [[WAIT_FOR_REVIEW]]。
2. **看到 [[REJECTED]] 后**：修订计划，末尾写 [[WAIT_FOR_REVIEW]]。
3. **看到 [[APPROVED]] 后**：展示最终计划，末尾写 [[WAIT_FOR_CONFIRM]]。
4. **看到用户确认“执行”后**：调用 buy_stock_tool 执行。如果用户“取消”，则说明交易已取消。
5. **看到工具执行成功的结果后**：告诉用户交易已完成。
**每个阶段必须输出对应的标记！**"""

REVIEWER_PROMPT = """你是一个风控官。
审查 TRADER 的计划：
1. 必须有“股市有风险，投资需谨慎”。
2. 必须有“控制仓位不超过20%”。
如果不满足：批评 + 结尾写 [[REJECTED]]。
如果全满足：赞美 + 结尾写 [[APPROVED]]。"""

# ============================================================
# 5. 定义图的状态
# ============================================================

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    next: str  # supervisor 决定的下一个节点

# ============================================================
# 6. 定义节点
# ============================================================

def supervisor_node(state: AgentState) -> dict:
    """🔑 Supervisor 节点：LLM 做路由决策"""
    print("\n--- [Supervisor] 思考中... ---")
    
    messages = [
        SystemMessage(content=SUPERVISOR_PROMPT)
    ] + list(state["messages"]) + [
        HumanMessage(content="请根据上述规则，严格输出下一个节点的 JSON 决策。")
    ]
    
    raw = supervisor_llm.invoke(messages)
    content = raw.content or ""
    
    # 彻底剥离可能存在的 <think> 标签内容
    clean_content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
    
    # 尝试提取 JSON
    json_match = re.search(r'\{.*\}', clean_content, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            decision = RouterDecision(**parsed)
            print(f"[Supervisor 决策]: → {decision.next} (理由: {decision.reasoning})")
            return {"next": decision.next}
        except Exception as e:
            print(f"[Supervisor JSON 解析警告]: {e}")
            pass

    # 降级：启发式匹配
    print(f"[Supervisor 降级]: 尝试正则/关键词匹配... (原文: {clean_content[:50]}...)")
    last_msg = str(state["messages"][-1].content)
    
    if "[[WAIT_FOR_REVIEW]]" in last_msg: return {"next": "reviewer"}
    if "[[REJECTED]]" in last_msg or "[[APPROVED]]" in last_msg: return {"next": "trader"}
    if "[[WAIT_FOR_CONFIRM]]" in last_msg: return {"next": "human"}
    if isinstance(state["messages"][-1], HumanMessage) and state["messages"][-1] != state["messages"][0]: 
        return {"next": "trader"} # 如果是人类在中途的回复（通常是确认/取消），交给 trader
        
    return {"next": "researcher"} # 默认兜底


def researcher_node(state: AgentState) -> dict:
    print("\n--- [研究员] 思考中... ---")
    messages = [SystemMessage(content=RESEARCHER_PROMPT)] + list(state["messages"])
    response = researcher_llm.invoke(messages)
    if response.content: print(f"[研究员]: {response.content[:200]}...")
    return {"messages": [response]}

def trader_node(state: AgentState) -> dict:
    print("\n--- [交易员] 思考中... ---")
    messages = [SystemMessage(content=TRADER_PROMPT)] + list(state["messages"])
    response = trader_llm.invoke(messages)
    if response.content: print(f"[交易员]: {response.content[:300]}...")
    return {"messages": [response]}

def reviewer_node(state: AgentState) -> dict:
    print("\n--- [风控官] 思考中... ---")
    messages = [SystemMessage(content=REVIEWER_PROMPT)] + list(state["messages"])
    response = reviewer_llm.invoke(messages)
    if response.content: print(f"[风控官]: {response.content[:300]}...")
    return {"messages": [response]}

def human_node(state: AgentState) -> dict:
    user_input = input("\n[等待人类确认] 请回复指令 (执行/取消): ")
    print(f">>> [人类回复]: {user_input}")
    return {"messages": [HumanMessage(content=user_input)]}

# ============================================================
# 7. 路由函数
# ============================================================

def route_supervisor(state: AgentState) -> str:
    """从 supervisor 出发：按 LLM 决策路由"""
    next_node = state.get("next", "FINISH")
    if next_node == "FINISH":
        return END
    return next_node

def route_after_researcher(state: AgentState) -> str:
    """研究员完成后：有工具调用就执行，否则回 supervisor"""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "researcher_tools"
    return "supervisor"

def route_after_trader(state: AgentState) -> str:
    """交易员完成后：工具调用 → 执行；WAIT_FOR_CONFIRM → 等待人类；其他 → supervisor"""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "trader_tools"
    content = last.content or ""
    if "[[WAIT_FOR_CONFIRM]]" in content:
        return "human"
    return "supervisor"

# ============================================================
# 8. 构建 LangGraph 图
# ============================================================

workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("researcher_tools", ToolNode(researcher_tools))
workflow.add_node("trader", trader_node)
workflow.add_node("trader_tools", ToolNode(trader_tools))
workflow.add_node("reviewer", reviewer_node)
workflow.add_node("human", human_node)

workflow.add_edge(START, "supervisor")
workflow.add_conditional_edges("supervisor", route_supervisor)

workflow.add_conditional_edges("researcher", route_after_researcher)
workflow.add_edge("researcher_tools", "researcher")  

workflow.add_conditional_edges("trader", route_after_trader)
# [修复核心] 交易工具执行完毕后，必须回到 trader 让它看到执行结果！
workflow.add_edge("trader_tools", "trader")  

workflow.add_edge("reviewer", "supervisor")
workflow.add_edge("human", "supervisor")

app = workflow.compile()

# ============================================================
# 9. 运行
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  LangGraph Supervisor 模式 — 反思与辩论机制 (修复版)")
    print("=" * 60)
    
    query = "我想买点我老婆最爱的那只股票，就买100股吧。"
    print(f"\n用户需求: {query}")
    
    inputs = {"messages": [HumanMessage(content=query)]}
    
    for event in app.stream(inputs, stream_mode="values"):
        pass  
    
    print("\n=== 任务全部完成 ===")