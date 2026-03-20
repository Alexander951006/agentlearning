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

# --- 1. 角色定义与工具配置 ---

RESEARCHER_SYSTEM_PROMPT = """你是一个研究员（Researcher Agent）。
你的职责是收集用户需要的信息。你只能使用以下工具：
- get_weather
- get_stock_price
- excute_shell

注意：
- 如果涉及股票价格查询，一旦你获取了股价，请在回复的末尾明确添加标记 `[[CALL_TRADER]]`，以便将信息移交给交易员进行逻辑处理。
- 如果只是查询普通商品价格（如鸡蛋）或天气，不需要添加该标记。
- 你不能进行买入或卖出决策。"""

TRADER_SYSTEM_PROMPT = """你是一个交易员（Trader Agent）。
你的职责是根据研究员提供的股价执行交易。
交易逻辑：
- 价格 < 100：调用 sell_stock 卖出。
- 价格 > 100：调用 buy_stock 买入。
- 价格 == 100：告知用户观望。

只有当对话历史中已经存在明确的股价信息时，你才执行操作。"""

# 工具定义
researcher_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询天气",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "获取股价",
            "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "excute_shell",
            "description": "执行命令",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
        }
    }
]

trader_tools = [
    {
        "type": "function",
        "function": {
            "name": "buy_stock",
            "description": "买入股票",
            "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "sell_stock",
            "description": "卖出股票",
            "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}
        }
    }
]

# --- 2. 核心调度引擎 ---

def execute_agent_turn(agent_name, system_prompt, messages, tools):
    """单次 Agent 执行逻辑"""
    print(f"\n>>> [{agent_name}] 正在思考...")
    
    # 构造当前 Agent 的消息列表（包含系统提示词）
    current_messages = [{"role": "system", "content": system_prompt}] + messages
    
    response = client.chat.completions.create(
        model="MiniMax-M2.5",
        messages=current_messages,
        tools=tools,
        tool_choice="auto",
        extra_body={"reasoning_split": True},
    )
    
    msg = response.choices[0].message
    
    # 记录推理过程
    if hasattr(msg, 'reasoning_details') and msg.reasoning_details:
        print(f"[{agent_name} 思路]: {msg.reasoning_details[0]['text']}")
        
    return msg

def manage_tools(tool_calls):
    """处理工具调用并返回结果消息列表"""
    results = []
    for tool_call in tool_calls:
        name = tool_call.function.name
        args = json.loads(tool_call.function.arguments)
        print(f"--- 执行工具 [{name}] 参数: {args} ---")
        
        if name == "get_weather": res = get_weather(**args)
        elif name == "get_stock_price": res = get_stock_price(**args)
        elif name == "excute_shell": res = excute_shell(**args)
        elif name == "buy_stock": res = buy_stock(**args)
        elif name == "sell_stock": res = sell_stock(**args)
        else: res = "Error: Tool not found."
        
        results.append({
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": name,
            "content": res
        })
    return results

# --- 3. 运行演示 ---

def run_multi_agent_system(query):
    messages = [{"role": "user", "content": query}]
    current_agent = "Researcher" # 初始 Agent
    
    print(f"=== 多智能体协作开始 (OpenAI 原生实现) ===")
    
    for _ in range(10): # 防止无限循环
        if current_agent == "Researcher":
            msg = execute_agent_turn("研究员", RESEARCHER_SYSTEM_PROMPT, messages, researcher_tools)
        else:
            msg = execute_agent_turn("交易员", TRADER_SYSTEM_PROMPT, messages, trader_tools)
        
        messages.append(msg)
        
        # 处理工具调用
        if msg.tool_calls:
            tool_results = manage_tools(msg.tool_calls)
            messages.extend(tool_results)
            continue # 继续当前 Agent 的下一轮迭代（处理工具返回）
        
        # 结果判定：基于显式标记 [[CALL_TRADER]] 进行切换
        content = msg.content if msg.content else ""
        if current_agent == "Researcher" and "[[CALL_TRADER]]" in content:
            print("\n*** [调度器]: 识别到移交标记 [[CALL_TRADER]]，移交给 交易员 ***")
            current_agent = "Trader"
            continue
            
        # 任务结束打印最终结论
        if msg.content:
            print(f"\n--- 最终回复 ---\n{msg.content}")
            break

if __name__ == "__main__":
    run_multi_agent_system("帮我查询茅台目前的股价，并执行后续操作。")
