import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from tools import get_weather, get_stock_price, excute_shell, buy_stock, sell_stock

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

# --- 1. Agent Personas ---

SUPERVISOR_SYSTEM_PROMPT = """你是一个智能经理（Supervisor Agent）。
你的职责是协调分工，将用户的复杂任务拆解并分发给合适的执行员。

你有两个执行员：
1. RESEARCHER：负责获取信息（天气、股价、Shell命令）。
2. TRADER：负责执行交易（买入、卖出股票）。

你的工作规则（必须遵守）：
- 你的回复**必须且只能**包含一个单词：RESEARCHER, TRADER 或 FINISH。
- **严禁**输出任何其他文字、解释或尝试调用任何工具。
- 如果需要查询信息（如股价、天气），指派给 RESEARCHER。
- 如果已经获取到了具体的股价（如110元），且用户要求交易，指派给 TRADER。
- 如果所有任务都已完成（信息已查到且交易已执行），输出 FINISH。"""

RESEARCHER_SYSTEM_PROMPT = """你是一个研究员（Researcher Worker）。
你的职责是使用工具获取真实数据。
工具：get_weather, get_stock_price, excute_shell。
请根据用户的需求和经理的指示，调用工具并如实返回结果。"""

TRADER_SYSTEM_PROMPT = """你是一个交易员（Trader Worker）。
你的职责是基于研究员查到的股价执行交易。
交易逻辑：价格 < 100 卖出，价格 > 100 买入，价格 == 100 观望。
工具：buy_stock, sell_stock。
只有当对话历史中存在确切的股价数值时，你才执行操作。"""

# --- 2. Tool Sets ---

researcher_tools = [
    {"type": "function", "function": {"name": "get_weather", "description": "查询天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_stock_price", "description": "获取股价", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}},
    {"type": "function", "function": {"name": "excute_shell", "description": "执行命令", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}
]

trader_tools = [
    {"type": "function", "function": {"name": "buy_stock", "description": "买入股票", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}},
    {"type": "function", "function": {"name": "sell_stock", "description": "卖出股票", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}}
]

# --- 3. Execution Engine ---

def call_llm(name, system_prompt, messages, tools=None, json_format=False):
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
    
    if json_format:
        kwargs["response_format"] = {"type": "json_object"}
        
    response = client.chat.completions.create(**kwargs)
    msg = response.choices[0].message
    
    if hasattr(msg, 'reasoning_details') and msg.reasoning_details:
        print(f"[{name} 思路]: {msg.reasoning_details[0]['text']}")
        
    return msg

def handle_tools(tool_calls):
    """工具处理中心"""
    results = []
    for tc in tool_calls:
        name = tc.function.name
        args = json.loads(tc.function.arguments)
        print(f"  [执行工具] {name}({args})")
        
        if name == "get_weather": res = get_weather(**args)
        elif name == "get_stock_price": res = get_stock_price(**args)
        elif name == "excute_shell": res = excute_shell(**args)
        elif name == "buy_stock": res = buy_stock(**args)
        elif name == "sell_stock": res = sell_stock(**args)
        else: res = f"Error: Tool {name} not found."
        
        results.append({"tool_call_id": tc.id, "role": "tool", "name": name, "content": res})
    return results

# --- 4. Orchestration Loop ---

def run_manager_system(query):
    messages = [{"role": "user", "content": query}]
    print(f"\n=== 经理模式多智能体启动 (JSON 版) ===")
    print(f"用户需求: {query}")

    for i in range(15): # 最大循环步数
        # 1. 经理进行调度
        decision_msg = call_llm("经理", SUPERVISOR_SYSTEM_PROMPT, messages)
        content = decision_msg.content.upper()
        
        # 鲁棒解析：寻找关键字
        if "RESEARCHER" in content: next_step = "RESEARCHER"
        elif "TRADER" in content: next_step = "TRADER"
        elif "FINISH" in content: next_step = "FINISH"
        else:
            print(f"解析决策失败，原始回复: {content}")
            next_step = "FINISH"
            
        print(f"\n>>> [经理决策]: -> {next_step}")
        
        if next_step == "FINISH":
            # 如果经理在结束时提供了内容，则认为是最终回复
            if len(content) > 10: 
                print(f"\n--- 最终回复 ---\n{decision_msg.content}")
            else:
                print("\n=== 任务全部完成 ===")
            break

        # 2. 唤醒 Worker
        if next_step == "RESEARCHER":
            worker_msg = call_llm("研究员", RESEARCHER_SYSTEM_PROMPT, messages, tools=researcher_tools)
        elif next_step == "TRADER":
            worker_msg = call_llm("交易员", TRADER_SYSTEM_PROMPT, messages, tools=trader_tools)
        
        messages.append(worker_msg)
        
        if worker_msg.tool_calls:
            tool_responses = handle_tools(worker_msg.tool_calls)
            messages.extend(tool_responses)
            # 处理完工具后直接回经理进行评估
    else:
        print("达到最大步数限制。")

if __name__ == "__main__":
    # 这是一个复杂的混合任务测试场景
    complex_query = "帮我查下茅台的价格，如果合适就交易；另外帮我也查下明天北京的天气。"
    run_manager_system(complex_query)
