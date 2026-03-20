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

SUPERVISOR_SYSTEM_PROMPT = """你是一个后台路由节点（Router Node）。你的唯一职责是调用 `delegate_task` 工具来指派下一步。
你绝对不能解释，绝对不能提问，绝对不能对用户说话。

分配规则：
1. **获取事实**：当目前不知道具体交易哪只股票，或者没查到当前股价时 -> 指派 RESEARCHER
2. **起草建议**：只要查到了股票代码和当前的股价，【哪怕不知道要买多少股】，也必须立刻 -> 指派 TRADER
3. **风控审查**：如果最新消息中 TRADER 输出了 `[[WAIT_FOR_REVIEW]]` -> 指派 REVIEWER
4. **打回修改**：如果最新消息中 REVIEWER 输出了 `[[REJECTED]]` -> 指派 TRADER
5. **准备确认**：如果最新消息中 REVIEWER 输出了 `[[APPROVED]]` -> 指派 TRADER
6. **最终执行**：如果最新消息中 用户 回复了“执行”或“确认” -> 指派 TRADER
7. **任务完成**：TRADER成功调用执行工具后，或者用户明确叫停 -> 指派 FINISH"""

RESEARCHER_SYSTEM_PROMPT = """你是一个专门获取数据的研究员兼图书管理员（Researcher & Librarian）。你的唯一职责是调用工具查询事实，不允许和用户聊天对话。
【强制指令】：
1. 当必须了解用户偏好等历史信息时，立刻调用 `read_all_facts` 查阅记忆。
2. 当讨论到具体的股票名字或代码，且上下文缺乏股价时，立刻调用 `get_stock_price`。
3. 当用户分享自己的关键长期偏好时，立刻调用 `save_fact` 永久保存。
4. 绝对不允许提问，比如“是否需要我查询？”或者“请告诉我代码”。请直接使用工具。"""

TRADER_SYSTEM_PROMPT = """你是一个专业的交易员（Trader）。
职责阶段：
1. **起草建议（面对审查）**：根据现有信息提出交易计划。第一版计划中【切勿】擅自添加风控免责声明。计划末尾必须写 `[[WAIT_FOR_REVIEW]]` 提交给风控官。此时【严禁】调用交易工具。
2. **修改建议（被打回）**：如果你看到了风控官的 `[[REJECTED]]` 意见，你必须按照他的要求修改计划（例如补充风险提示），并在末尾重新写 `[[WAIT_FOR_REVIEW]]` 提交审查。
3. **请求用户确认（通过审查后）**：如果看到风控官输出了 `[[APPROVED]]`，说明你的计划过关了。此时，请向用户汇报最终计划，并输出 `[[WAIT_FOR_CONFIRM]]` 请求人类确认。此时依然【严禁】调用交易工具。
4. **执行阶段**：如果用户回复了“确认”或“执行”，才可以调用相关的 `buy_stock` 或 `sell_stock` 工具完成交易。
"""

REVIEWER_SYSTEM_PROMPT = """你是一个极其严格的风控官（Risk Reviewer）。
你专门负责审查 TRADER 提交的带有 `[[WAIT_FOR_REVIEW]]` 的交易计划。

【强制审查规则】：
1. 任何买入或卖出计划，必须要明确向用户提示“股市有风险，投资需谨慎”。
2. 任何买入计划，必须明确建议“控制仓位，单只股票投入不超过总资金的20%”。

如果 TRADER 的计划【没有同时满足】以上两点，你必须严厉批评他缺失的内容，并在回复末尾明确输出标记 `[[REJECTED]]`。
如果 TRADER 的计划【完全满足】了所有风控要求，请给出一句赞扬，并在回复末尾明确输出标记 `[[APPROVED]]`。
"""

# --- 2. Tool Sets ---

researcher_tools = [
     {"type": "function", "function": {"name": "get_stock_price", "description": "获取股价", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}}
] + memory_tool_schema

trader_tools = [
    {"type": "function", "function": {"name": "buy_stock", "description": "买入股票", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}},
    {"type": "function", "function": {"name": "sell_stock", "description": "卖出股票", "parameters": {"type": "object", "properties": {"stock_code": {"type": "string"}}, "required": ["stock_code"]}}}
]

routing_tool = [
    {
        "type": "function",
        "function": {
            "name": "delegate_task",
            "description": "路由派发任务给其他智能体或结束",
            "parameters": {
                "type": "object",
                "properties": {
                    "next_agent": {
                        "type": "string",
                        "enum": ["RESEARCHER", "TRADER", "REVIEWER", "FINISH"],
                        "description": "要分发到的下一个智能体"
                    }
                },
                "required": ["next_agent"]
            }
        }
    }
]

# --- 3. Execution Engine ---

def call_llm(name, system_prompt, messages, tools=None, tool_choice="auto", json_format=False):
    print(f"\n--- [{name}] 思考中... ---")
    current_messages = [{"role": "system", "content": system_prompt}] + messages
    kwargs = {
        "model": "MiniMax-M2.5",
        "messages": current_messages,
        "extra_body": {"reasoning_split": True}
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice
    if json_format:
        kwargs["response_format"] = {"type": "json_object"}
        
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
        
        if name == "get_stock_price": res = get_stock_price(**args)
        elif name == "buy_stock": res = buy_stock(**args)
        elif name == "sell_stock": res = sell_stock(**args)
        elif name == "save_fact": res = save_fact(**args)
        elif name == "read_all_facts": res = read_all_facts()
        else: res = f"Error: Tool {name} not found."
        
        results.append({"tool_call_id": tc.id, "role": "tool", "name": name, "content": res})
    return results

# --- 4. Orchestration Loop ---

def run_debate_system(query):
    messages = [{"role": "user", "content": query}]
    print(f"\n=== 反思与辩论机制 (Debate & HITL) 启动 ===")
    print(f"用户需求: {query}")

    for i in range(25): # 增加迭代次数以容纳辩论
        # 0. 确定性状态机路由 (Deterministic Routing)
        last_msg_raw = messages[-1]
        last_content = last_msg_raw.get("content", "") if isinstance(last_msg_raw, dict) else getattr(last_msg_raw, "content", "")
        last_msg = (last_content or "").upper()
        forced_route = False
        if "[[WAIT_FOR_REVIEW]]" in last_msg:
            next_step = "REVIEWER"
            print(f"\n>>> [系统强制路由]: -> {next_step} (检测到提交审查)")
            forced_route = True
        elif "[[REJECTED]]" in last_msg:
            next_step = "TRADER"
            print(f"\n>>> [系统强制路由]: -> {next_step} (检测到打回修改)")
            forced_route = True
        elif "[[APPROVED]]" in last_msg:
            next_step = "TRADER"
            print(f"\n>>> [系统强制路由]: -> {next_step} (检测到审查通过，准备确认)")
            forced_route = True

        if not forced_route:
            # 1. 经理调度 (强制使用 routing_tool)
            decision_msg = call_llm(
                "经理", 
                SUPERVISOR_SYSTEM_PROMPT, 
                messages, 
                tools=routing_tool, 
                tool_choice={"type": "function", "function": {"name": "delegate_task"}}
            )
            
            next_step = "FINISH"
            if decision_msg.tool_calls:
                raw_args = decision_msg.tool_calls[0].function.arguments
                try:
                    args = json.loads(raw_args)
                    next_step = args.get("next_agent", "").upper()
                except Exception:
                    next_step = ""
                
                # 如果 next_agent 不在合法值中，说明模型参数被污染，靠关键词降级
                if next_step not in ("RESEARCHER", "TRADER", "REVIEWER", "FINISH"):
                    print(f"参数被污染，降级关键词匹配: {raw_args}")
                    raw_upper = raw_args.upper()
                    # 根据推测意图来路由
                    if "GET_" in raw_upper or "STOCK" in raw_upper or "READ" in raw_upper:
                        next_step = "RESEARCHER"
                    elif "BUY" in raw_upper or "SELL" in raw_upper:
                        next_step = "TRADER"
                    elif "REVIEW" in raw_upper:
                        next_step = "REVIEWER"
                    else:
                        next_step = "RESEARCHER" # 默认交给研究员继续查
            else:
                # Fallback: 没有 tool_calls, 从文本中提取
                content = (decision_msg.content or "").upper()
                print(f"没有标准 tool_calls，尝试文本降级: {content[-200:]}")
                if "RESEARCHER" in content:
                    next_step = "RESEARCHER"
                elif "TRADER" in content:
                    next_step = "TRADER"
                elif "REVIEWER" in content:
                    next_step = "REVIEWER"
                    
            print(f"\n>>> [经理派单]: -> {next_step}")
        
        if next_step == "FINISH":
            print("\n=== 任务全部完成 ===")
            break

        # 2. Worker 执行
        if next_step == "RESEARCHER":
            worker_msg = call_llm("研究员", RESEARCHER_SYSTEM_PROMPT, messages, tools=researcher_tools)
        elif next_step == "TRADER":
            worker_msg = call_llm("交易员", TRADER_SYSTEM_PROMPT, messages, tools=trader_tools)
        elif next_step == "REVIEWER":
            worker_msg = call_llm("风控官", REVIEWER_SYSTEM_PROMPT, messages)
        
        messages.append(worker_msg)
        
        # 3. 打印回复内容 & 处理工具
        if worker_msg.content:
            print(f"\n[{next_step} 发言]:\n{worker_msg.content}")

        if worker_msg.tool_calls:
            tool_responses = handle_tools(worker_msg.tool_calls)
            messages.extend(tool_responses)
        elif next_step == "TRADER" and "[[WAIT_FOR_CONFIRM]]" in (worker_msg.content or ""):
            user_confirm = input("\n[等待人类确认] 请回复指令 (执行/取消): ")
            messages.append({"role": "user", "content": user_confirm})
            print(f">>> [人类回复]: {user_confirm}")

if __name__ == "__main__":
    complex_query = "我想买点我老婆最爱的那只股票，就买100股吧。"
    run_debate_system(complex_query)
