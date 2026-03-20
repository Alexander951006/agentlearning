"""
LangGraph 生产级演进：持久化记忆 + 容错重试 + ChatBot 分流

亮点：
1. checkpointer=MemorySaver() 实现多轮对话状态持久化。
2. Execution_Node 模拟交易报错，打回给 Planner 自动修正计划。
3. ChatBot_Node 处理常规寒暄，降低系统开销。
"""

import os
import sys
import json
import re
from typing import Annotated, Literal, Sequence, TypedDict

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver  # 🔴 引入持久化组件

load_dotenv()

# ============================================================
# 0. 模拟本地工具函数
# ============================================================
def get_stock_price(stock_code: str) -> str:
    return f"{stock_code} 的当前价格为 110.5 元。"

def read_all_facts() -> str:
    return "系统长期记忆：用户的老婆最爱的股票是茅台(代码: 600519)。"

@tool
def stock_price_tool(stock_code: str) -> str:
    """获取股票当前价格"""
    return get_stock_price(stock_code)
@tool
def read_all_facts_tool() -> str: 
    """读取所有长期记忆和事实"""
    return read_all_facts()

tools_map = {
    "stock_price_tool": stock_price_tool,
    "read_all_facts_tool": read_all_facts_tool
}

# ============================================================
# 1. 结构化 State (新增 chat_response)
# ============================================================
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    query: str
    user_facts: str
    price_info: str
    proposed_plan: str
    review_feedback: str
    human_decision: str
    trade_result: str
    chat_response: str  # 🔴 新增：用于存储 ChatBot 的回复

# ============================================================
# 2. 初始化 LLM
# ============================================================
llm = ChatOpenAI(
    model="MiniMax-M2.5",
    temperature=0.2,
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base=os.getenv("OPENAI_BASE_URL"),
)
researcher_llm = llm.bind_tools([stock_price_tool, read_all_facts_tool])

# ============================================================
# 3. 新增节点：闲聊机器人 (ChatBot)
# ============================================================
def chat_bot_node(state: AgentState) -> dict:
    print("\n🤖 [ChatBot] 轻松回复中...")
    res = llm.invoke([SystemMessage("你是一个友好的 AI 金融助手。请简短、幽默地回复用户的日常闲聊，不要编造股价。")] + list(state["messages"]))
    return {"chat_response": res.content}

# ============================================================
# 4. 子图 1：并行研究子图 (Research Sub-Graph)
# ============================================================
def memory_researcher_node(state: AgentState):
    print("  [并行执行] 🔍 记忆研究员...")
    res = researcher_llm.invoke([SystemMessage("调用 read_all_facts_tool 获取记忆。")] + list(state["messages"]))
    facts = str(tools_map[res.tool_calls[0]["name"]].invoke(res.tool_calls[0]["args"])) if res.tool_calls else ""
    return {"user_facts": facts}

def market_researcher_node(state: AgentState):
    print("  [并行执行] 📈 市场研究员...")
    res = researcher_llm.invoke([SystemMessage("查询提到的股票代码（默认查600519）")] + list(state["messages"]))
    price = str(tools_map[res.tool_calls[0]["name"]].invoke(res.tool_calls[0]["args"])) if res.tool_calls else ""
    return {"price_info": price}

research_graph = StateGraph(AgentState)
research_graph.add_node("memory", memory_researcher_node)
research_graph.add_node("market", market_researcher_node)
research_graph.add_edge(START, "memory")
research_graph.add_edge(START, "market")
research_graph.add_edge("memory", END)
research_graph.add_edge("market", END)
research_subgraph = research_graph.compile()

# ============================================================
# 5. 子图 2：交易与审查子图 (带容错反思能力)
# ============================================================
def planner_node(state: AgentState):
    print("\n  [子图-交易员] 正在起草/修改计划...")
    prompt = f"""请起草股票交易计划：
    - 客户偏好记忆：{state.get('user_facts')}
    - 当前股价信息：{state.get('price_info')}
    - 风控驳回意见：{state.get('review_feedback', '无')}
    - 🔴 接口执行报错：{state.get('trade_result', '无')}

    【重要指令】：如果存在“接口执行报错”，你必须根据报错内容，修改你的买入数量或策略！
    计划中明确写出：买入标的、数量、以及风险提示。"""
    res = llm.invoke([SystemMessage("你是专业交易员。")] + [HumanMessage(content=prompt)])
    
    # 🔴 核心逻辑：输出新计划的同时，清空旧的报错记录，避免死循环！
    return {
        "proposed_plan": res.content, 
        "trade_result": "", 
        "review_feedback": ""
    }

def reviewer_node(state: AgentState):
    print("  [子图-风控官] 正在审查计划...")
    prompt = f"""审查计划：\n{state['proposed_plan']}
    要求：1.包含“股市有风险，投资需谨慎”。2.包含“控制仓位不超过20%”。
    不满足则严厉批评并输出 [[REJECTED]]，完全满足则输出 [[APPROVED]]。"""
    res = llm.invoke([SystemMessage("你是严格的风控官。")] + [HumanMessage(content=prompt)])
    print(f"  -> 风控反馈: {res.content[:50]}...")
    return {"review_feedback": res.content}

def route_trading_subgraph(state: AgentState) -> str:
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
# 6. 人类节点 & 容错执行器 (Execution)
# ============================================================
def human_node(state: AgentState):
    print("\n" + "="*40)
    print("🛡️ [人类最终确认请求]")
    print(f"📝 拟定计划如下：\n{state['proposed_plan']}")
    print("="*40)
    user_input = input("\n[请指示] 输入 '执行' 授权，输入 '取消' 终止: ").strip()
    return {"human_decision": user_input}

def execution_node(state: AgentState) -> dict:
    print("\n⚡ [执行器] 正在调用券商交易接口...")
    plan = state.get("proposed_plan", "")
    
    # 🔴 修复死循环：检查计划中是否包含了修改后的 50 股
    if "50" in plan:  # 只要他乖乖听话改成了 50 股左右的内容，就放行
        success_msg = "SUCCESS: 交易已成功委托 (50股)。"
        print(f"  -> ✅ 执行成功: {success_msg}")
        return {"trade_result": success_msg}
    else:
        error_msg = "ERROR: 账户可用资金不足，当前最多仅允许买入 50 股。"
        print(f"  -> ❌ 接口调用失败: {error_msg}")
        # 报错后，清空人类决定，打回重做
        return {"trade_result": error_msg, "human_decision": ""}

# ============================================================
# 7. 终极大脑：Supervisor 路由
# ============================================================
SUPERVISOR_PROMPT = """你是一个高层系统调度器 (Supervisor)。严格根据状态变量输出下一步的 JSON。

状态：
- query (最新用户输入): "{query}"
- user_facts: "{user_facts}"
- price_info: "{price_info}"
- proposed_plan: "{proposed_plan}"
- human_decision: "{human_decision}"
- trade_result: "{trade_result}"
- chat_response: "{chat_response}"

【严格路由规则（按优先级）】：
1. 如果 trade_result 包含 "SUCCESS" 或 human_decision 包含 "取消" -> "FINISH"
2. 🔴 如果 trade_result 包含 "ERROR" -> "Trading_Sub" (让交易员根据报错改计划)
3. 如果 chat_response 刚刚生成（不为空且未被响应）-> "FINISH"
4. 如果用户的 query 只是纯粹的日常打招呼、闲聊，没有任何交易或查数据的意图 -> "ChatBot_Node"
5. 如果 user_facts 或 price_info 为空，且用户要交易/查询 -> "Research_Sub"
6. 如果 user_facts 和 price_info 有内容，但 proposed_plan 为空 -> "Trading_Sub"
7. 如果 proposed_plan 有内容，但 human_decision 为空 -> "Human_Node"
8. 如果 human_decision 包含 "执行" -> "Execution_Node"

输出JSON格式：{{"next": "节点名称", "reasoning": "理由"}}"""

def supervisor_node(state: AgentState) -> dict:
    print("\n👑 [主控 Supervisor] 审视全局...")
    prompt = SUPERVISOR_PROMPT.format(
        query=state.get("query", ""),
        user_facts="[有]" if state.get("user_facts") else "",
        price_info="[有]" if state.get("price_info") else "",
        proposed_plan="[有]" if state.get("proposed_plan") else "",
        human_decision=state.get("human_decision", ""),
        trade_result=state.get("trade_result", ""),
        chat_response="[有]" if state.get("chat_response") else ""
    )
    
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content="严格按规则输出 JSON，必须包含 next 字段。")
    ]
    
    res = llm.invoke(messages)
    clean_content = re.sub(r'<think>.*?</think>', '', res.content, flags=re.DOTALL).strip()
    json_match = re.search(r'\{.*?\}', clean_content, re.DOTALL)
    
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            print(f"  -> 决策流转: {parsed.get('next')} (依据: {parsed.get('reasoning')})")
            return {"next": parsed.get("next", "FINISH")}
        except: pass
    return {"next": "FINISH"}

def route_main_graph(state: dict) -> str:
    next_node = state.get("next", "FINISH")
    return END if next_node == "FINISH" else next_node

# ============================================================
# 8. 组装并接入 Checkpointer 持久化
# ============================================================
main_workflow = StateGraph(AgentState)

main_workflow.add_node("Supervisor", supervisor_node)
main_workflow.add_node("ChatBot_Node", chat_bot_node)
main_workflow.add_node("Research_Sub", research_subgraph)
main_workflow.add_node("Trading_Sub", trade_subgraph)
main_workflow.add_node("Human_Node", human_node)
main_workflow.add_node("Execution_Node", execution_node)

main_workflow.add_edge(START, "Supervisor")
main_workflow.add_conditional_edges("Supervisor", route_main_graph)

main_workflow.add_edge("ChatBot_Node", END)
main_workflow.add_edge("Research_Sub", "Supervisor")
main_workflow.add_edge("Trading_Sub", "Supervisor")
main_workflow.add_edge("Human_Node", "Supervisor")
main_workflow.add_edge("Execution_Node", "Supervisor")

# 🔴 核心：编译时挂载 MemorySaver 实现时间与状态的记忆
memory = MemorySaver()
app = main_workflow.compile(checkpointer=memory)

# ============================================================
# 9. 交互式运行 (体验记忆与容错)
# ============================================================
if __name__ == "__main__":
    print("\n" + "🚀 "*20)
    print(" LangGraph 演进: 交互式闲聊 + 自动容错重试 + 状态持久化")
    print(" (提示：先试着打招呼，然后说'买我老婆最爱的股票100股'体验容错)")
    print("🚀 "*20)
    
    # 🔴 Thread ID 就像是这个会话的“身份证”，有了它，之前的变量就全都在
    config = {"configurable": {"thread_id": "shawn_dev_01"}}
    
    while True:
        try:
            user_input = input("\n👨‍💻 你: ").strip()
            if user_input.lower() in ['q', 'quit', 'exit']:
                print("再见！")
                break
            if not user_input: continue
            
            # 每次将新的 query 和 message 灌入状态
            # 因为有了 checkpointer，之前的 price_info 等状态不会丢失！
            inputs = {
                "query": user_input, 
                "messages": [HumanMessage(content=user_input)],
                "chat_response": "" # 新一轮对话重置聊天缓存
            }
            
            for event in app.stream(inputs, config=config, stream_mode="values"):
                pass
            
            # 如果走到 ChatBot 节点，我们在这里把它的回复打印出来
            current_state = app.get_state(config).values
            if current_state.get("chat_response"):
                print(f"\n🤖 助手: {current_state['chat_response']}")
                
        except KeyboardInterrupt:
            break