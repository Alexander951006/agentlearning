import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from tools import get_weather, get_stock_price, excute_shell, buy_stock, sell_stock
from memory_tools import memory_tool_schema, save_fact, read_all_facts

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

# --- 1. Agent Personas ---

SUPERVISOR_SYSTEM_PROMPT = """你是一个任务分配器（Supervisor）。你的职责是将任务分发给 RESEARCHER 或 TRADER。
你应当在回复的第一行明确输出指派指令，格式为：DELEGATE: <执行员名称>

执行员名称只能是：RESEARCHER, TRADER 或 FINISH。

分工规则：
1. RESEARCHER：负责获取信息（如股价检索）和**记忆管理**（保存用户偏好或读取长期记忆）。
2. TRADER：负责分析股价策略（建议、确认、执行）。
3. 如果用户要求记住某事，或者查询依赖于用户过去偏好的信息，指派 RESEARCHER。
4. **一旦有具体的股价**且用户有明确的交易意向，必须指派 TRADER。不要由你或研究员处理交易建议。
5. 只有在交易完成（TRADER 已调用工具）或用户明确叫停后，才输出 FINISH。

警告：你绝对禁止直接与用户对话，第一行必须是 DELEGATE 指令！"""

RESEARCHER_SYSTEM_PROMPT = """你是一个研究员兼图书管理员（Researcher & Librarian）。
职责：
1. **获取数据**：调用工具获取股价或天气。
2. **记忆管理**：当用户分享重要事实（如喜好的股票、个人信息）时，必须调用 `save_fact` 永久保存。当回答依赖于用户背景的问题（如“我最喜欢的股票是多少钱？”）时，主动调用 `read_all_facts` 查询。
注意：请直接陈述事实和执行结果，不要评论交易逻辑，也不要问用户任何问题。"""

TRADER_SYSTEM_PROMPT = """你是一个专业的交易员（Trader）。
职责：
1. **第一步（建议阶段）**：综合股价和前面的信息提出建议，并整行输出 `[[WAIT_FOR_CONFIRM]]` 请求确认。此时严禁调用工具。
2. **第二步（执行阶段）**：只有看到用户回复“确认”、“执行”或“同意”后，才调用 buy_stock 或 sell_stock 执行交易。"""


# --- 2. Tool Sets ---

researcher_tools = [
    {"type": "function", "function": {"name": "get_weather", "description": "查询天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_stock_price", "description": "获取股价", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}},
] + memory_tool_schema

trader_tools = [
    {"type": "function", "function": {"name": "buy_stock", "description": "买入股票", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}},
    {"type": "function", "function": {"name": "sell_stock", "description": "卖出股票", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}}
]

# --- 3. Execution Engine ---

def call_llm(name, system_prompt, messages, tools=None):
    """通用 LLM 调用接口"""
    print(f"\n--- [{name}] 思考中... ---")
    current_messages = [{"role": "system", "content": system_prompt}] + messages
    
    kwargs = {
        "model": "MiniMax-M2.5",
        "messages": current_messages,
        "extra_body": {"reasoning_split": True}
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
        
    response = client.chat.completions.create(**kwargs)
    msg = response.choices[0].message
    
    if hasattr(msg, 'reasoning_details') and msg.reasoning_details:
        print(f"[{name} 思路]: {msg.reasoning_details[0]['text']}")
        
    return msg

def handle_tools(tool_calls):
    results = []
    for tc in tool_calls:
        name = tc.function.name
        args = json.loads(tc.function.arguments)
        print(f"  [执行工具] {name}({args})")
        
        if name == "get_weather": res = get_weather(**args)
        elif name == "get_stock_price": res = get_stock_price(**args)
        elif name == "buy_stock": res = buy_stock(**args)
        elif name == "sell_stock": res = sell_stock(**args)
        elif name == "save_fact": res = save_fact(**args)
        elif name == "read_all_facts": res = read_all_facts()
        else: res = f"Error: Tool {name} not found."
        
        results.append({"tool_call_id": tc.id, "role": "tool", "name": name, "content": res})
    return results

# --- 4. Orchestration Loop ---

def run_hitl_system(query):
    messages = [{"role": "user", "content": query}]
    print(f"\n=== 经理模式 + 人机协作 (HITL) 启动 ===")
    print(f"用户需求: {query}")

    for i in range(20):
        # 1. 经理调度
        decision_msg = call_llm("经理", SUPERVISOR_SYSTEM_PROMPT, messages)
        content = decision_msg.content.strip()
        
        # 鲁棒解析指令
        if "DELEGATE: RESEARCHER" in content: next_step = "RESEARCHER"
        elif "DELEGATE: TRADER" in content: next_step = "TRADER"
        elif "DELEGATE: FINISH" in content: next_step = "FINISH"
        else:
            # 最后降级匹配
            content_up = content.upper()
            if "RESEARCHER" in content_up: next_step = "RESEARCHER"
            elif "TRADER" in content_up: next_step = "TRADER"
            else: next_step = "FINISH"
            
        print(f"\n>>> [经理决策]: -> {next_step}")
        
        if next_step == "FINISH":
            if len(content) > 30 and "DELEGATE" not in content:
                print(f"\n--- 最终回复 ---\n{content}")
            else:
                print("\n=== 任务全部完成 ===")
            break

        # 2. Worker 执行
        if next_step == "RESEARCHER":
            worker_msg = call_llm("研究员", RESEARCHER_SYSTEM_PROMPT, messages, tools=researcher_tools)
        elif next_step == "TRADER":
            worker_msg = call_llm("交易员", TRADER_SYSTEM_PROMPT, messages, tools=trader_tools)
        
        messages.append(worker_msg)
        
        # 3. 处理工具或等待交互
        if worker_msg.tool_calls:
            tool_responses = handle_tools(worker_msg.tool_calls)
            messages.extend(tool_responses)
        elif next_step == "TRADER" and "[[WAIT_FOR_CONFIRM]]" in (worker_msg.content or ""):
            print(f"\n[等待人类确认] {worker_msg.content.replace('[[WAIT_FOR_CONFIRM]]', '').strip()}")
            user_confirm = input("\n请回复指令 (执行/取消): ")
            messages.append({"role": "user", "content": user_confirm})
            print(f">>> [人类回复]: {user_confirm}")
        elif worker_msg.content:
             print(f"\n[{next_step} 回复]: {worker_msg.content}")

if __name__ == "__main__":
    complex_query = "查看我老婆最喜欢的股票，如果现在价格低于200元，就帮她买一点。"
    run_hitl_system(complex_query)
