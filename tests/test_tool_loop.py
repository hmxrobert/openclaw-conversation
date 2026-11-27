import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock

path = Path(__file__).resolve().parents[1] / "custom_components/openclaw_conversation/tool_loop.py"
spec = importlib.util.spec_from_file_location("tool_loop", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def call(name="search_wikipedia", id="call_1", arguments='{"query":"坂本龍一"}'):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


class ToolLoopTests(unittest.IsolatedAsyncioTestCase):
    definitions = [{"type": "function", "function": {"name": "search_wikipedia"}}]

    async def test_tool_result_matches_original_call(self):
        request = AsyncMock(side_effect=[{"tool_calls": [call()]}, {"content": "検索できた"}])
        execute = AsyncMock(return_value={"title": "坂本龍一"})
        messages = [{"role": "user", "content": "Wikipediaで調べて"}]
        self.assertEqual(await module.complete(messages, self.definitions, request, execute), "検索できた")
        execute.assert_awaited_once_with("call_1", "search_wikipedia", {"query": "坂本龍一"})
        self.assertEqual(messages[-1]["tool_call_id"], "call_1")
        self.assertEqual(json.loads(messages[-1]["content"]), {"title": "坂本龍一"})

    async def test_batch_with_unadvertised_call_executes_nothing(self):
        request = AsyncMock(return_value={"tool_calls": [call(), call("arbitrary_service", "call_2")]})
        execute = AsyncMock()
        with self.assertRaisesRegex(RuntimeError, "Unadvertised"):
            await module.complete([], self.definitions, request, execute)
        execute.assert_not_awaited()

    async def test_repeated_id_is_not_executed_twice(self):
        request = AsyncMock(return_value={"tool_calls": [call()]})
        execute = AsyncMock(return_value={})
        with self.assertRaisesRegex(RuntimeError, "repeated"):
            await module.complete([], self.definitions, request, execute)
        self.assertEqual(execute.await_count, 1)

    async def test_plain_conversation(self):
        execute = AsyncMock()
        self.assertEqual(await module.complete([], self.definitions,
            AsyncMock(return_value={"content": "こんにちは"}), execute), "こんにちは")
        execute.assert_not_awaited()

    async def test_uses_native_delta_stream(self):
        from types import SimpleNamespace
        result = SimpleNamespace(role="tool_result")
        test = self

        class ChatLog:
            async def async_add_delta_content_stream(self, agent, stream):
                test.assertEqual(agent, "agent")
                test.assertEqual([x async for x in stream],
                                 [{"role": "assistant"}, {"tool_calls": ["input"]}])
                yield SimpleNamespace(role="assistant")
                yield result

        self.assertEqual(await module.stream_tool_result(ChatLog(), "agent", "input"), [result])
