import json
import os

MEMORY_FILE = "d:/learning/user_memory.json"

def _load_memory() -> dict:
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def _save_memory(data: dict):
    with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def save_fact(key: str, fact: str) -> str:
    """保存一条用户事实到长期记忆中"""
    memory = _load_memory()
    memory[key] = fact
    _save_memory(memory)
    return f"已将事实 '{fact}' 存入记忆，键标为 '{key}'。"

def read_all_facts() -> str:
    """读取所有已保存的用户记忆"""
    memory = _load_memory()
    if not memory:
        return "当前没有保存任何记忆事实。"
    
    result = "【用户长期记忆】\n"
    for k, v in memory.items():
        result += f"- {k}: {v}\n"
    return result

# 工具模式定义
memory_tool_schema = [
    {
        "type": "function",
        "function": {
            "name": "save_fact",
            "description": "当用户告诉你一些重要的长期事实（如喜好、持仓、个人信息等）时，调用此工具将其**永久保存**。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "事实的分类或简短标签，例如 'favorite_stock', 'name'"},
                    "fact": {"type": "string", "description": "事实的具体内容"}
                },
                "required": ["key", "fact"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_all_facts",
            "description": "读取之前保存的所有用户长期记忆事实。在服务用户之前，可以调用此工具来了解用户的背景信息。",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    }
]
