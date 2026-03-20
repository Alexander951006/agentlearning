import os
import json
from typing import Annotated, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages

# 导入你的原始工具函数
from tools import get_weather, get_stock_price

# 1. 加载环境变量
load_dotenv()

# 2. 定义 LangChain 格式的工具
@tool
def weather_tool(city: str):
    """获取指定城市的天气信息。"""
    return get_weather(city)

@tool
def stock_tool(stock_code: str):
    """获取指定股票的价格信息。"""
    return get_stock_price(stock_code)

tools = [weather_tool, stock_tool]

# 3. 初始化 LLM 并绑定工具
# 注意：配置 MiniMax 的 base_url
llm = ChatOpenAI(
    model="MiniMax-M2.5",
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base=os.getenv("OPENAI_BASE_URL"),
).bind_tools(tools)

# 4. 定义图的状态
class AgentState(TypedDict):
    # add_messages 会将新消息追加到现有列表中，而不是覆盖
    messages: Annotated[Sequence[BaseMessage], add_messages]

# 5. 定义节点逻辑
def call_model(state: AgentState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}

# 6. 定义条件判断逻辑 (是否需要调用工具)
def should_continue(state: AgentState):
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return "tools"
    return END

# 7. 构建图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))

# 设置入口
workflow.add_edge(START, "agent")

# 设置条件边
workflow.add_conditional_edges(
    "agent",
    should_continue,
)

# 工具调用完后回到 agent 继续思考
workflow.add_edge("tools", "agent")

# 编译图
app = workflow.compile()

# 8. 运行测试
if __name__ == "__main__":
    inputs = {"messages": [HumanMessage(content="今天北京天气怎么样？以及茅台的股价是多少？")]}
    
    # 使用流式输出观察运行过程
    for chunk in app.stream(inputs, stream_mode="values"):
        last_msg = chunk["messages"][-1]
        print(f"[{last_msg.type.upper()}]: {last_msg.content}")
        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
             print(f"Tool Calls: {json.dumps(last_msg.tool_calls, indent=2, ensure_ascii=False)}")
        print("-" * 50)
