# Walkthrough: Debate Multi-Agent System (Hand-written vs LangGraph)

## Architecture Comparison

| Dimension | [multi_agent_debate.py](file:///d:/learning/multi_agent_debate.py) | [langgraph_debate.py](file:///d:/learning/langgraph_debate.py) |
|-----------|------|---------|
| **Routing** | LLM + forced tool + 3-layer fallback | Pure Python conditional edges |
| **Hallucination risk** | High (30+ lines of fallback parsing) | **Zero** (router is a Python function) |
| **State management** | Mixed dict / SDK objects | Unified `TypedDict` + `add_messages` |
| **HITL** | `input()` in main loop | Dedicated [human](file:///d:/learning/langgraph_debate.py#187-194) node |
| **Code lines** | ~226 lines | ~250 lines (but cleaner separation) |
| **Dependencies** | `openai` SDK only | `langgraph` + `langchain` |

## LangGraph Graph Structure

```mermaid
graph LR
    START --> researcher
    researcher -->|tool_calls| researcher_tools
    researcher -->|no tools| trader
    researcher_tools --> researcher
    trader -->|WAIT_FOR_REVIEW| reviewer
    trader -->|WAIT_FOR_CONFIRM| human
    trader -->|tool_calls| trader_tools
    reviewer --> trader
    human -->|执行| trader
    human -->|取消| END
    trader_tools --> END
```

## Verified Execution Flow (LangGraph)

```
1. [研究员] read_all_facts_tool() → 老婆最喜欢茅台(600519)
2. [研究员] stock_price_tool("600519") → 110元/股
3. [研究员] 汇总信息，无更多工具 → router → [交易员]
4. [交易员] 起草交易计划（无风控提示）→ [[WAIT_FOR_REVIEW]]
5. [风控官] ❌ REJECTED（缺少风险提示 + 仓位建议）
6. [交易员] 修正计划（加入⚠️风险提示）→ [[WAIT_FOR_REVIEW]]
7. [风控官] ✅ APPROVED
8. [交易员] 汇报最终计划 → [[WAIT_FOR_CONFIRM]]
9. [人类] "执行"
10. [交易员] buy_stock_tool("600519") → 交易成功
11. → END
```

All 11 transitions handled by Python functions. Zero LLM routing calls. Zero hallucinations.
