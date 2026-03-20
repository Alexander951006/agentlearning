import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from tools import get_stock_price
from memory_tools import memory_tool_schema, save_fact, read_all_facts

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

# Combine normal tools with memory tools
tools = [
     {"type": "function", "function": {"name": "get_stock_price", "description": "获取股票价格", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}}
] + memory_tool_schema

SYSTEM_PROMPT = """你是一个具备【长期记忆】能力的智能助理。

为了更好地服务用户，你需要遵循以下准则：
1. **主动回忆（Read）**：在开始解决用户的核心问题之前，思考是否需要先调用 `read_all_facts` 了解用户的偏好或历史背景。
2. **主动记忆（Save）**：当用户在对话中透露了长期的、稳定不变的偏好或事实（例如：“我老婆喜欢茅台”、“我叫张三”），你应该主动调用 `save_fact` 将其保存下来，以免以后忘记。
3. **组合运用**：你可以结合普通工具（如查询股价）和记忆工具（如查询用户偏好的股票）来完成复杂任务。

请保持对话自然，在完成动作（保存或读取）后自然地回复用户。"""

def handle_memory_agent(query: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query}
    ]
    
    print(f"\n[用户]: {query}")
    print("--- Agent 思考中 ---")
    
    for _ in range(5): # Limit loops
        response = client.chat.completions.create(
            model="MiniMax-M2.5",
            messages=messages,
            tools=tools,
            tool_choice="auto",
            extra_body={"reasoning_split": True}
        )
        msg = response.choices[0].message
        messages.append(msg)
        
        if hasattr(msg, 'reasoning_details') and msg.reasoning_details:
             print(f"[{'Agent 思路'}]: {msg.reasoning_details[0]['text']}")
             
        if not msg.tool_calls:
            print(f"[Agent 回复]: {msg.content}")
            break
            
        # Execute tools
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            print(f"  [调用工具] {name}({args})")
            
            if name == "save_fact": result = save_fact(**args)
            elif name == "read_all_facts": result = read_all_facts()
            elif name == "get_stock_price": result = get_stock_price(**args)
            else: result = f"Unknown tool: {name}"
            
            print(f"  [工具返回] {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": name, "content": str(result)})

if __name__ == "__main__":
    print("=== 全新会话启动（系统未携带任何前置对话历史） ===")
    import sys
    
    if len(sys.argv) > 1:
        # e.g., python memory_agent.py "我老婆喜欢茅台股票"
        user_input = sys.argv[1]
    else:
        user_input = "你好！"
        
    handle_memory_agent(user_input)
