# Trading Logic Agent Implementation Plan

This plan describes how to update the current single-agent system to follow specific business logic:
1.  **Chatbot Fallback**: Answer general questions directly.
2.  **Conditional Trading**:
    *   Retrieve stock price via [get_stock_price](file:///d:/learning/tools.py#7-11).
    *   If Price < 100: Call `sell_stock`.
    *   If Price > 100: Call `buy_stock`.
    *   If Price == 100: Output "观望" (Observe).

## Proposed Changes

### [tools.py](file:///d:/learning/tools.py)
*   Add `buy_stock(stock_code)`: Returns a confirmation string.
*   Add `sell_stock(stock_code)`: Returns a confirmation string.

### [model.py](file:///d:/learning/model.py)
*   **Tool Definitions**: Add `buy_stock` and `sell_stock` to the `tools` list.
*   **System Prompt**: Explicitly instruct the model on the trading rules (<100 sell, >100 buy, =100 observe).
*   **Execution Loop**: Replace the two-step request with a `while` loop that continues as long as the model generates `tool_calls`. This is essential for the "Price -> Decision -> Action" flow.

## Verification Plan

### Manual Verification
*   **Scenario 1 (General)**: Ask "你好" or "今天星期几". Verify it chats normally.
*   **Scenario 2 (Trading)**: Ask "茅台的价格是多少，我该怎么办？".
    *   Verify it calls [get_stock_price](file:///d:/learning/tools.py#7-11).
    *   Depending on the price (currently 100), verify it recommends "Observe" or calls the correct buy/sell tool.
