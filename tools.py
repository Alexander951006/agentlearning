
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    # 这里可以调用天气 API
    return f"{city}的天气很好，阳光明媚"

def get_stock_price(stock_code: str) -> str:
    """获取指定股票的代码"""
    # 这里可以调用股票 API
    return f"{stock_code}的股价是110元" 

def excute_shell(command: str) -> str:
    """执行 shell 命令"""
    # 这里可以调用 shell 命令
    return f"执行命令: {command}"

def buy_stock(stock_code: str) -> str:
    """买入指定股票"""
    return f"【交易指令】已成功买入股票: {stock_code}"

def sell_stock(stock_code: str) -> str:
    """卖出指定股票"""
    return f"【交易指令】已成功卖出股票: {stock_code}"