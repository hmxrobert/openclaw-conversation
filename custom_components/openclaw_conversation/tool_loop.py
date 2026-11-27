"""Bounded Chat Completions client-tool protocol."""
import json

MAX_ROUNDS = 3
MAX_CALLS = 6
MAX_ARGUMENTS = 8192
MAX_RESULT = 64000


async def complete(messages, definitions, request, execute):
    """Execute only advertised calls; preserve tool IDs in follow-ups."""
    allowed = {tool["function"]["name"] for tool in definitions}
    seen = set()
    for round_number in range(MAX_ROUNDS + 1):
        tools = definitions if round_number < MAX_ROUNDS and len(seen) < MAX_CALLS else []
        message = await request(messages, tools)
        calls = message.get("tool_calls") or []
        if not calls:
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
            raise RuntimeError("Gateway returned no final answer")
        if not tools or not isinstance(calls, list) or len(seen) + len(calls) > MAX_CALLS:
            raise RuntimeError("HA tool call limit exceeded")
        parsed = []
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise RuntimeError("Invalid gateway tool call")
            call_id = call.get("id")
            function = call.get("function")
            if not isinstance(call_id, str) or not call_id or len(call_id) > 256 or call_id in seen or not isinstance(function, dict):
                raise RuntimeError("Invalid or repeated gateway tool call ID")
            name, raw = function.get("name"), function.get("arguments")
            if not isinstance(name, str) or name not in allowed or not isinstance(raw, str) or len(raw) > MAX_ARGUMENTS:
                raise RuntimeError("Unadvertised tool or invalid arguments")
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise RuntimeError("Tool arguments must be an object")
            seen.add(call_id)
            parsed.append((call_id, name, args))
        messages.append({"role": "assistant", "content": message.get("content"), "tool_calls": calls})
        for call_id, name, args in parsed:
            result = await execute(call_id, name, args)
            encoded = json.dumps(result, ensure_ascii=False)
            if len(encoded) > MAX_RESULT:
                encoded = '{"error":"Tool result exceeds size limit"}'
            messages.append({"role": "tool", "tool_call_id": call_id, "content": encoded})
    raise RuntimeError("HA tool call limit exceeded")


async def stream_tool_result(chat_log, agent_id, tool_input):
    """Use HA's delta stream so Assist receives the tool result live."""
    async def deltas():
        yield {"role": "assistant"}
        yield {"tool_calls": [tool_input]}

    return [
        content
        async for content in chat_log.async_add_delta_content_stream(agent_id, deltas())
        if content.role == "tool_result"
    ]
