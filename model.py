import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# 加载 .env 文件中的环境变量
load_dotenv()

# 获取环境变量
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

# 初始化 OpenAI 客户端
client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

print(f"API Key loaded: {api_key[:10]}...")
print(f"Base URL loaded: {base_url}")

from tools import get_weather, get_stock_price, excute_shell, buy_stock, sell_stock

# 定义工具列表
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称，例如：北京"},
                },
                "required": ["city"],
            },
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "获取指定股票的价格",
            "parameters": {
                "type": "object",
                "properties": {
                    "stock_code": {"type": "string", "description": "股票代码，例如：600519"},
                },
                "required": ["stock_code"],
            },
        },  
    },
    {
        "type": "function",
        "function": {
            "name": "excute_shell",
            "description": "执行 shell 命令",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "shell 命令"},
                },
                "required": ["command"],
            },
        },  
    },
    {
        "type": "function",
        "function": {
            "name": "buy_stock",
            "description": "执行买入股票操作",
            "parameters": {
                "type": "object",
                "properties": {
                    "stock_code": {"type": "string", "description": "股票代码"},
                },
                "required": ["stock_code"],
            },
        },  
    },
    {
        "type": "function",
        "function": {
            "name": "sell_stock",
            "description": "执行卖出股票操作",
            "parameters": {
                "type": "object",
                "properties": {
                    "stock_code": {"type": "string", "description": "股票代码"},
                },
                "required": ["stock_code"],
            },
        },  
    }
]

# 配置交易策略
system_prompt = """你是一个智能助手，具备天气查询、股票查询和交易功能。
请遵循以下交易逻辑：
1. 当用户询问股价或要求操作股票时，先使用 get_stock_price 获取价格。
2. 根据获取的价格数值：
   - 如果价格 < 100：必须调用 sell_stock 工具卖出。
   - 如果价格 > 100：必须调用 buy_stock 工具买入。
   - 如果价格 == 100：直接告知用户当前应“观望”，无需调用买卖工具。
3. 如果用户的提问与天气、股票、shell命令均无关，请直接正常交流。"""

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "帮我看看茅台目前的股价，并根据价格给我交易建议。"},
]

# Agent 运行循环
max_iterations = 5
for i in range(max_iterations):
    response = client.chat.completions.create(
        model="MiniMax-M2.5",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        extra_body={"reasoning_split": True},
    )

    response_message = response.choices[0].message
    messages.append(response_message)

    # 打印思考过程
    if hasattr(response_message, 'reasoning_details') and response_message.reasoning_details:
        print(f"--- 迭代 {i+1} 思考 ---\n{response_message.reasoning_details[0]['text']}\n")

    # 如果有正文结果且没有工具调用，打印并退出
    if not response_message.tool_calls:
        if response_message.content:
            print(f"--- 最终回复 ---\n{response_message.content}\n")
        break

    # 处理所有并行工具调用
    for tool_call in response_message.tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)
        
        print(f"Calling tool: {function_name} with args: {function_args}")
        
        if function_name == "get_weather":
            function_response = get_weather(city=function_args.get("city"))
        elif function_name == "get_stock_price":
            function_response = get_stock_price(stock_code=function_args.get("stock_code"))
        elif function_name == "excute_shell":
            function_response = excute_shell(command=function_args.get("command"))
        elif function_name == "buy_stock":
            function_response = buy_stock(stock_code=function_args.get("stock_code"))
        elif function_name == "sell_stock":
            function_response = sell_stock(stock_code=function_args.get("stock_code"))
        else:
            function_response = f"Error: Tool {function_name} not found."
            
        messages.append({
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": function_name,
            "content": function_response,
        })
else:
    print("达到最大迭代次数。")
