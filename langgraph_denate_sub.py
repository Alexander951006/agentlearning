"""
LangGraph 进阶架构：结构化状态 + 子图(Sub-Graphs) + 并行处理(Parallel)

演进说明：
1. 结构化 State：将关键数据（记忆、股价、计划）作为独立字段存储，提升路由稳定性。
2. 并行处理：在 Research 子图中，同时并发获取“记忆事实”和“股价信息”。
3. 子图封装：Trading 子图内部封装了 Trader 和 Reviewer 的辩论循环，对外只输出最终计划。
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
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

# ============================================================
# 0. 模拟本地工具函数 (为了保证代码直接可运行)
# ============================================================
def get_stock_price(stock_code: str) -> str:
    return f"{stock_code} 的当前价格为 110.5 元。"

def buy_stock(stock_code: str) -> str:
    return f"已成功委托买入 {stock_code}，数量 100 股。"

def read_all_facts() -> str:
    return "系统长期记忆：用户的老婆最爱的股票是茅台(代码: 600519)。"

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
def read_all_facts_tool() -> str:
    """读取之前保存的所有用户长期记忆事实。"""
    return read_all_facts()

# 将工具放入字典方便节点直接调用
tools_map = {
    "stock_price_tool": stock_price_tool,
    "buy_stock_tool": buy_stock_tool,
    "read_all_facts_tool": read_all_facts_tool
}

# ============================================================
# 2. 核心大升级：结构化 State (Structured State)
# ============================================================
class AgentState(TypedDict):
    """全局结构化状态：主图与子图共享"""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    query: str                   # 用户的原始需求
    user_facts: str              # [结构化字段] 提取的长期记忆
    price_info: str              # [结构化字段] 获取的股价信息
    proposed_plan: str           # [结构化字段] 交易员草拟的计划
    review_feedback: str         # [结构化字段] 风控官的反馈意见
    human_decision: str          # [结构化字段] 人类的决定 (执行/取消)
    trade_result: str            # [结构化字段] 交易执行结果

# 初始化空状态的辅助函数
def init_state(query: str) -> dict:
    return {
        "messages": [HumanMessage(content=query)], "query": query,
        "user_facts": "", "price_info": "", "proposed_plan": "",
        "review_feedback": "", "human_decision": "", "trade_result": ""
    }

# ============================================================
# 3. 初始化 LLM
# ============================================================
llm = ChatOpenAI(
    model="MiniMax-M2.5", # 请确保你的环境变量中配置了对应模型
    temperature=0.2,
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base=os.getenv("OPENAI_BASE_URL"),
)

# 绑定了工具的 LLM
researcher_llm = llm.bind_tools([stock_price_tool, read_all_facts_tool])

# ============================================================
# 4. 子图 1：并行研究子图 (Research Sub-Graph)
# 职责：并发调用获取记忆和股价信息
# ============================================================
def memory_researcher_node(state: AgentState):
    """并行分支A：获取记忆"""
    print("  [并行执行] 🔍 记忆研究员开始工作...")
    res = researcher_llm.invoke([SystemMessage("直接调用 read_all_facts_tool 获取记忆。不要说废话。")] + state["messages"])
    facts = ""
    if res.tool_calls:
        tool_msg = tools_map[res.tool_calls[0]["name"]].invoke(res.tool_calls[0]["args"])
        facts = str(tool_msg)
    return {"user_facts": facts}

def market_researcher_node(state: AgentState):
    """并行分支B：获取股价"""
    print("  [并行执行] 📈 市场研究员开始工作...")
    # 为了演示，直接告知 LLM 提取股票代码并查询（实际中可以基于 memory 的结果顺序执行，这里演示独立并行）
    prompt = "如果用户提到了股票名称（如茅台600519），请调用 stock_price_tool。如果没提到，尝试查600519。"
    res = researcher_llm.invoke([SystemMessage(prompt)] + state["messages"])
    price = ""
    if res.tool_calls:
        tool_msg = tools_map[res.tool_calls[0]["name"]].invoke(res.tool_calls[0]["args"])
        price = str(tool_msg)
    return {"price_info": price}

research_graph = StateGraph(AgentState)
research_graph.add_node("memory_researcher", memory_researcher_node)
research_graph.add_node("market_researcher", market_researcher_node)
# 并行起点
research_graph.add_edge(START, "memory_researcher")
research_graph.add_edge(START, "market_researcher")
# 并行终点汇聚
research_graph.add_edge("memory_researcher", END)
research_graph.add_edge("market_researcher", END)
research_subgraph = research_graph.compile()

# ============================================================
# 5. 子图 2：交易与审查子图 (Trading Sub-Graph)
# 职责：内部闭环辩论，直到风控官通过
# ============================================================
def planner_node(state: AgentState):
    print("\n  [子图-交易员] 正在起草/修改计划...")
    prompt = f"""请根据以下信息起草一份股票交易计划：
    - 客户偏好记忆：{state['user_facts']}
    - 当前股价信息：{state['price_info']}
    - 之前的风控驳回意见（如果有）：{state.get('review_feedback', '无')}
    
    计划中明确写出：买入标的、数量、以及风险提示。"""
    res = llm.invoke([SystemMessage("你是专业交易员。")] + [HumanMessage(content=prompt)])
    return {"proposed_plan": res.content}

def reviewer_node(state: AgentState):
    print("  [子图-风控官] 正在审查计划...")
    prompt = f"""审查以下交易计划：
    {state['proposed_plan']}
    
    审查规则：
    1. 必须包含文字“股市有风险，投资需谨慎”。
    2. 必须包含文字“控制仓位不超过20%”。
    
    如果不满足任何一条，请严厉批评指出缺失内容，并在最后输出 [[REJECTED]]。
    如果完全满足，请表示赞许，并在最后输出 [[APPROVED]]。"""
    res = llm.invoke([SystemMessage("你是严格的风控官。")] + [HumanMessage(content=prompt)])
    content = res.content
    print(f"  -> 风控反馈: {content[:100]}...")
    return {"review_feedback": content}

def route_trading_subgraph(state: AgentState) -> str:
    """子图内部路由：根据风控结果决定是重写还是结束子图"""
    if "[[REJECTED]]" in state.get("review_feedback", ""):
        return "planner"
    return END

trade_graph = StateGraph(AgentState)
trade_graph.add_node("planner", planner_node)
trade_graph.add_node("reviewer", reviewer_node)
trade_graph.add_edge(START, "planner")
trade_graph.add_edge("planner", "reviewer")
trade_graph.add_conditional_edges("reviewer", route_trading_subgraph)
trade_subgraph = trade_graph.compile()


# ============================================================
# 6. 主图节点：人类确认与工具执行
# ============================================================
def human_node(state: AgentState):
    print("\n" + "="*40)
    print("🛡️ [人类最终确认请求]")
    print("📝 拟定计划如下：\n" + state["proposed_plan"])
    print("="*40)
    user_input = input("\n请回复指令 (输入 '执行' 或 '取消'): ").strip()
    return {"human_decision": user_input}

def execution_node(state: AgentState):
    print("\n⚡ [执行器] 正在调用交易接口...")
    # 这里直接模拟执行成功，实际可以根据计划内容解析代码后调用
    result = buy_stock_tool.invoke("600519") 
    print(f"  -> 执行结果: {result}")
    return {"trade_result": result}

# ============================================================
# 7. 核心大脑：Supervisor 主路由 (基于结构化 State)
# ============================================================
class RouterDecision(BaseModel):
    next: Literal["Research_Sub", "Trading_Sub", "Human_Node", "Execution_Node", "FINISH"] = Field(description="下一步")
    reasoning: str = Field(description="理由")

# 兼容各种模型的 JSON 输出绑定
# supervisor_llm = llm.bind(response_format={"type": "json_object"})

SUPERVISOR_PROMPT = """你是一个高层系统调度器 (Supervisor)。
请严格根据当前的【结构化状态数据】来决定下一步的工作流节点。不要做任何猜测！

当前系统状态(State)变量情况：
- user_facts (记忆): "{user_facts}"
- price_info (股价): "{price_info}"
- proposed_plan (计划): "{proposed_plan}"
- human_decision (人类确认): "{human_decision}"
- trade_result (交易结果): "{trade_result}"

【严格路由规则（按优先级顺序判断）】：
1. 如果 trade_result 有内容，或者 human_decision 明确包含"取消" -> 必须选择 "FINISH"
2. 如果 user_facts 或 price_info 为空 -> 必须选择 "Research_Sub"
3. 如果 user_facts 和 price_info 都有内容，但 proposed_plan 为空 -> 必须选择 "Trading_Sub"
4. 如果 proposed_plan 有内容，但 human_decision 为空 -> 必须选择 "Human_Node"
5. 如果 human_decision 包含"执行"，且 trade_result 为空 -> 必须选择 "Execution_Node"

输出格式必须为 JSON：{{"next": "节点名称", "reasoning": "决策理由"}}"""

def supervisor_node(state: AgentState) -> dict:
    print("\n👑 [主控 Supervisor] 审视全局状态中...")
    
    # 注入全局状态
    prompt = SUPERVISOR_PROMPT.format(
        user_facts=state.get("user_facts", "")[:50] + "..." if state.get("user_facts") else "",
        price_info=state.get("price_info", "")[:50] + "..." if state.get("price_info") else "",
        proposed_plan="[已生成]" if state.get("proposed_plan") else "",
        human_decision=state.get("human_decision", ""),
        trade_result="[已完成]" if state.get("trade_result") else ""
    )
    
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content="请严格根据当前状态给出下一步流转的 JSON 决策。必须且只能输出包含 next 和 reasoning 字段的 JSON。")
    ]
    
    # 🔴 修复 1：直接使用基础的 llm，不带任何容易报错的 format 绑定
    res = llm.invoke(messages)
    raw_content = res.content or ""
    
    # 剥离可能存在的 <think> 思考过程
    clean_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
    
    # 🔴 修复 2：用正则“精准捕获”大括号包裹的 JSON 部分 (无视模型可能输出的 markdown 标记等废话)
    json_match = re.search(r'\{.*?\}', clean_content, re.DOTALL)
    
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            next_node = parsed.get("next", "FINISH")
            reason = parsed.get("reasoning", "未提供理由")
            print(f"  -> 决策流转: {next_node} (依据: {reason})")
            return {"next": next_node}
        except Exception as e:
            print(f"  -> 捕获到内容但 JSON 解析失败: {e}")
            return {"next": "FINISH"}
    else:
        # 兜底日志，帮你看看模型到底胡言乱语了什么
        print(f"  -> 未找到有效的 JSON 格式，原始输出为:\n{raw_content}")
        return {"next": "FINISH"}

def route_main_graph(state: dict) -> str:
    """主图路由映射"""
    next_node = state.get("next", "FINISH")
    if next_node == "FINISH":
        return END
    return next_node

# ============================================================
# 8. 组装终极主架构 (Main Graph)
# ============================================================
main_workflow = StateGraph(AgentState)

# 注册所有模块 (注意我们把 compile 好的子图作为 Node 塞了进来！)
main_workflow.add_node("Supervisor", supervisor_node)
main_workflow.add_node("Research_Sub", research_subgraph)
main_workflow.add_node("Trading_Sub", trade_subgraph)
main_workflow.add_node("Human_Node", human_node)
main_workflow.add_node("Execution_Node", execution_node)

# 主流程连线
main_workflow.add_edge(START, "Supervisor")

# Supervisor 决定分发给谁
main_workflow.add_conditional_edges("Supervisor", route_main_graph)

# 所有的执行节点，执行完毕后无条件回到 Supervisor 汇报结构化状态！
main_workflow.add_edge("Research_Sub", "Supervisor")
main_workflow.add_edge("Trading_Sub", "Supervisor")
main_workflow.add_edge("Human_Node", "Supervisor")
main_workflow.add_edge("Execution_Node", "Supervisor")

app = main_workflow.compile()

# ============================================================
# 9. 运行测试
# ============================================================
if __name__ == "__main__":
    print("\n" + "🚀 "*20)
    print(" LangGraph 企业级架构: 结构化状态 + 并行 + 子图")
    print("🚀 "*20)
    
    query = "我想买点我老婆最爱的那只股票，就买100股吧。"
    print(f"\n🙋‍♂️ 用户需求: {query}")
    
    # 使用初始化的结构化空状态
    initial_state = init_state(query)
    
    for event in app.stream(initial_state, stream_mode="values"):
        # 流式输出已被内部 print 覆盖，此处 pass
        pass
        
    print("\n✅ === 整个企业级工作流圆满结束 ===")