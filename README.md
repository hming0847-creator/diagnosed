# diagnosed
message，signal

import requests
import json
import re
import math
from datetime import datetime
from typing import Callable

# ══════════════════════════════════════════
# 1. 配置 LLM
# ══════════════════════════════════════════

API_URL = "https://api.deepseek.com/v1/chat/completions"
API_KEY = "your API"
MODEL = "deepseek-chat"


# ══════════════════════════════════════════
# 2. 工具系统（第 2 课内容，直接内嵌）
# ══════════════════════════════════════════

def tool_calculator(expression: str) -> str:
    try:
        allowed = set("0123456789+-*/().%^ ")
        if not set(expression).issubset(allowed):
            return f"错误: 表达式包含非法字符"
        result = eval(expression, {"__builtins__": {}}, {"sqrt": math.sqrt, "pow": pow, "abs": abs, "pi": math.pi})
        return f"{result}"
    except Exception as e:
        return f"计算错误: {e}"


def tool_get_battery_status(soc: float, temperature: float) -> str:
    status = {
        "soc": soc, "temperature": temperature,
        "voltage": round(3.7 + soc * 0.5, 2),
        "max_discharge_power_kw": 150 if soc > 0.2 else 50,
        "max_charge_power_kw": 100 if soc < 0.9 else 10,
        "health": "正常" if 10 <= temperature <= 45 else "温度异常",
        "soh": 0.92,
    }
    return json.dumps(status, ensure_ascii=False)


def tool_send_uds_request(service_id: int, parameters: list = None) -> str:
    params = parameters or []
    if service_id == 0x10:
        session = {0x01: "默认会话", 0x03: "扩展会话", 0x02: "编程会话"}.get(
            params[0] if params else 0, "未知"
        )
        return json.dumps({"response_sid": 0x50, "session": session})
    elif service_id == 0x22:
        return json.dumps({"response_sid": 0x62, "did": f"0x{params[0]:04X}" if params else "N/A",
                           "data": [0x01, 0x02, 0x03, 0x04]})
    elif service_id == 0x19:
        return json.dumps({"response_sid": 0x59, "dtc_count": 3,
                           "dtcs": ["P0562 - 系统电压低", "U0121 - 与ABS模块失去通信", "P0A0D - 高压互锁开路"]})
    elif service_id == 0x27:
        return json.dumps({"response_sid": 0x67, "seed": [0x01, 0x02, 0x03, 0x04]})
    else:
        return json.dumps({"response_sid": 0x7F, "nrc": 0x11, "reason": "服务不支持"})


def tool_get_current_time(_: str = "") -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# 工具注册表
TOOL_DEFINITIONS = [
    {"type": "function", "function": {
        "name": "calculator", "description": "计算数学表达式。用于换算、统计、单位转换。",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "数学表达式"}}, "required": ["expression"]}
    }},
    {"type": "function", "function": {
        "name": "get_battery_status", "description": "读取电池当前状态: SOC/温度/电压/功率/SOH。需要判断电池能否充放电时调用。",
        "parameters": {"type": "object", "properties": {"soc": {"type": "number", "description": "SOC(0.0~1.0)"}, "temperature": {"type": "number", "description": "温度(°C)"}}, "required": ["soc", "temperature"]}
    }},
    {"type": "function", "function": {
        "name": "send_uds_request", "description": "发送UDS诊断请求: 0x10=会话控制, 0x22=读DID, 0x19=读故障码, 0x27=安全访问",
        "parameters": {"type": "object", "properties": {"service_id": {"type": "integer", "description": "UDS SID"}, "parameters": {"type": "array", "items": {"type": "integer"}, "description": "附加参数"}}, "required": ["service_id"]}
    }},
    {"type": "function", "function": {
        "name": "get_current_time", "description": "获取当前时间",
        "parameters": {"type": "object", "properties": {}, "required": []}
    }},
]

TOOL_MAP: dict[str, Callable] = {
    "calculator": tool_calculator,
    "get_battery_status": tool_get_battery_status,
    "send_uds_request": tool_send_uds_request,
    "get_current_time": tool_get_current_time,
}


def execute_tool(tool_name: str, arguments: dict) -> str:
    func = TOOL_MAP.get(tool_name)
    if func is None:
        return f"错误: 未知工具 '{tool_name}'"
    try:
        result = func(**arguments) if arguments else func()
        return str(result)
    except Exception as e:
        return f"错误: {e}"


# ══════════════════════════════════════════
# 3. LLM 接口（OpenAI 兼容 + native function calling）
# ══════════════════════════════════════════

SYSTEM_PROMPT = """你是一个汽车 HIL 测试智能助手。你可以调用工具来完成用户的请求。

规则:
1. 如果用户的问题需要数据支撑，先调用工具获取数据，再回答
2. 一次只调用一个工具，等待结果后再决定下一步
3. 工具返回错误时，分析原因并告知用户
4. 最终回答使用中文，简洁专业
5. 如果用户问的是简单问题、不需要工具，可以直接回答"""


def llm_chat(messages: list) -> dict:
    """
    调用 LLM，支持 function calling。
    返回: {"role": "assistant", "content": "..."}  或
          {"role": "assistant", "tool_calls": [{"function": {"name": "...", "arguments": "..."}}]}
    """
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOL_DEFINITIONS,
        "temperature": 0.1,  # Agent 用低温，减少随机性
        "max_tokens": 1024,
    }

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    response = requests.post(API_URL, json=payload, headers=headers, timeout=60)

    if response.status_code != 200:
        return {"role": "assistant", "content": f"API 错误 [{response.status_code}]: {response.text[:200]}"}

    data = response.json()
    choice = data["choices"][0]
    msg = choice["message"]

    tokens = data.get("usage", {}).get("total_tokens", 0)
    print(f"  [Token: {tokens}]", end="")

    return msg


# ══════════════════════════════════════════
# 4. Agent 主循环
# ══════════════════════════════════════════

def agent_run(task: str, max_iterations: int = 8) -> str:
    """
    ReAct Agent 主循环。

    这是整个课程的"毕业设计":
      - 调 LLM → 解析意图 → 执行工具 → 喂回结果 → 再调 LLM → ...
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    print("=" * 60)
    print(f"🤖 Agent 启动")
    print(f"📋 任务: {task}")
    print("=" * 60)

    for iteration in range(1, max_iterations + 1):
        print(f"\n--- 第 {iteration} 轮 ---")

        # Step 1: 调 LLM
        print("  💭 LLM 思考中...", end=" ")
        msg = llm_chat(messages)
        print()

        # Step 2: 判断 LLM 是直接回答还是要调工具
        tool_calls = msg.get("tool_calls")

        if not tool_calls:
            # LLM 直接回复 → 任务完成
            content = msg.get("content", "")
            print(f"\n✅ Agent 回复:\n{content}")
            return content

        # Step 3: LLM 请求调用工具
        tool_call = tool_calls[0]
        func_info = tool_call["function"]
        tool_name = func_info["name"]
        tool_id = tool_call.get("id", f"call_{iteration}")

        try:
            arguments = json.loads(func_info.get("arguments", "{}"))
        except json.JSONDecodeError:
            arguments = {}

        print(f"  🔧 调用: {tool_name}({json.dumps(arguments, ensure_ascii=False)})")

        # Step 4: 执行
        result = execute_tool(tool_name, arguments)
        print(f"  📊 结果: {result[:200]}")

        # Step 5: 把 LLM 的请求和工具结果都加入上下文
        messages.append({
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": [tool_call]
        })
        messages.append({
            "role": "tool",
            "content": result,
            "tool_call_id": tool_id
        })

        # → 循环回去，LLM 会看到新结果再决定

    return "⚠ 达到最大循环次数，任务未完成"


# ══════════════════════════════════════════
# 5. 运行
# ══════════════════════════════════════════

if __name__ == "__main__":
    if "你的" in API_KEY:
        print("=" * 50)
        print("⚠ 请先设置 API_KEY")
        print("  DeepSeek: platform.deepseek.com 注册免费领额度")
        print("  Ollama:   本地 ollama pull qwen2.5:7b")
        print("  然后改脚本里的 API_KEY 变量")
        print("=" * 50)
        exit()

    # ---- 单任务模式 ----
    task = input("\n请输入任务 (回车用默认演示): ").strip()
    if not task:
        task = "BMS 状态检查: SOC 75%, 温度 32°C, 帮我判断电池能不能快充，顺便读一下当前故障码"

    agent_run(task)

    # ---- 交互模式 ----
    # 取消下面的注释可以连续对话:
    # while True:
    #     task = input("\n> ").strip()
    #     if task.lower() in ("exit", "quit", "q"):
    #         break
    #     if task:
    #         agent_run(task)
