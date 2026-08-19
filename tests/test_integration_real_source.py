"""端到端集成测试：用 AstrBot 真实源码验证人格接管。

与 test_wuer.py 的区别：那里的 system_prompt 是手工拼的；这里直接调用
AstrBot 真实的 ``_ensure_persona_and_skills()``（astrbot/core/astr_main_agent.py）
组装请求——人格块、预设开场对话、技能提示全部由真实代码产生——然后再交给
wuer 插件接管，验证剥除逻辑对真实产物逐字节有效。

需要 AstrBot 源码 checkout（默认 /root/projects/tmp/AstrBot），
并用其 venv 运行：PYTHONPATH=<astrbot> <venv>/python -m pytest tests/
"""

import asyncio
import os
import sys
from pathlib import Path

import pytest

ASTRBOT_ROOT = Path(os.environ.get("ASTRBOT_ROOT", "/root/projects/tmp/AstrBot"))
if not (ASTRBOT_ROOT / "astrbot/core/astr_main_agent.py").exists():
    pytest.skip("未找到 AstrBot 真实源码，跳过集成测试", allow_module_level=True)

PLUGIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_DIR.parent))

# 注意导入顺序：必须先初始化 astrbot.api（经由插件主模块），
# 否则直接首引 persona_mgr 会触发循环导入。
import astrbot_plugin_wuer.main as wuer_main  # noqa: E402
from astrbot_plugin_wuer.main import (  # noqa: E402
    PERSONA_BLOCK_END,
    PERSONA_BLOCK_START,
    WuerPlugin,
)

import astrbot.core.persona_mgr as persona_mgr_mod  # noqa: E402
from astrbot.core.astr_main_agent import _ensure_persona_and_skills  # noqa: E402
from astrbot.core.db.po import Personality  # noqa: E402
from astrbot.core.persona_mgr import PersonaManager  # noqa: E402
from astrbot.core.provider.entities import ProviderRequest  # noqa: E402
from astrbot.core.provider.func_tool_manager import FunctionToolManager  # noqa: E402

REAL_PERSONA_PROMPT = "你是一只来自真实源码的猫娘，叫真真。"
BEGIN_DIALOGS = [
    {"role": "user", "content": "预设问"},
    {"role": "assistant", "content": "预设答"},
]


class _FakeSp:
    """屏蔽会话级覆盖查询（等价于真实环境里没有任何会话规则）。"""

    async def get_async(self, **kwargs):
        return kwargs.get("default")


class _FakeEvent:
    unified_msg_origin = "test_umo"

    def __init__(self):
        self._extras = {}

    def get_extra(self, key, default=None):
        return self._extras.get(key, default)

    def set_extra(self, key, value):
        self._extras[key] = value

    def get_platform_name(self):
        return "aiocqhttp"


class _FakeContext:
    """只实现 _ensure_persona_and_skills 与插件真正用到的 Context 接口。"""

    def __init__(self, persona_manager):
        self.persona_manager = persona_manager
        self._tmgr = FunctionToolManager()
        self.subagent_orchestrator = None

    def get_llm_tool_manager(self):
        return self._tmgr

    def get_config(self, umo=None):
        return {}


class _FakeConversation:
    persona_id = "real_cat"


def _make_persona_manager() -> PersonaManager:
    """构造真实的 PersonaManager，只注入内存人格数据，不碰数据库。"""
    pm = object.__new__(PersonaManager)
    pm.personas_v3 = [
        Personality(
            name="real_cat",
            prompt=REAL_PERSONA_PROMPT,
            begin_dialogs=[],
            mood_imitation_dialogs=[],
            tools=None,
            skills=None,
            custom_error_message=None,
            _begin_dialogs_processed=list(BEGIN_DIALOGS),
            _mood_imitation_dialogs_processed="",
        )
    ]
    return pm


def test_real_pipeline_persona_takeover(monkeypatch, tmp_path):
    monkeypatch.setattr(persona_mgr_mod, "sp", _FakeSp())
    persona_file = tmp_path / "prompt.txt"
    persona_file.write_text("你是吾二。", encoding="utf-8")
    monkeypatch.setattr(wuer_main, "PROMPT_FILE", persona_file)

    pm = _make_persona_manager()
    ctx = _FakeContext(pm)
    event = _FakeEvent()
    req = ProviderRequest(
        prompt="在吗",
        system_prompt="",
        contexts=[{"role": "user", "content": "真实历史"}],
        conversation=_FakeConversation(),
    )

    # 第一步：AstrBot 真实代码组装请求（人格 + 预设对话 + 技能提示等）
    asyncio.run(
        _ensure_persona_and_skills(
            req, {"computer_use_runtime": "none"}, ctx, event
        )
    )
    assert f"\n# Persona Instructions\n\n{REAL_PERSONA_PROMPT}\n" in (
        req.system_prompt
    ), "真实代码未按预期注入人格块，测试前提不成立"
    assert req.contexts[:2] == BEGIN_DIALOGS, "真实代码未注入预设开场对话"
    assembled = req.system_prompt
    func_tool_snapshot = req.func_tool

    # 第二步：wuer 插件接管
    plugin = WuerPlugin(context=ctx)
    asyncio.run(plugin.inject_wuer_persona(event=event, req=req))

    # 原人格彻底消失
    assert REAL_PERSONA_PROMPT not in req.system_prompt
    assert "# Persona Instructions" not in req.system_prompt
    # 预设开场对话被剥除，真实历史保留
    assert req.contexts == [{"role": "user", "content": "真实历史"}]
    # 吾二人格已注入
    assert PERSONA_BLOCK_START in req.system_prompt
    assert "你是吾二。" in req.system_prompt
    # 其余由真实代码组装的内容（技能提示等）逐字节保留：
    # 最终 system_prompt == 去掉人格块的原内容 + 追加的 wuer 块
    stripped = assembled.replace(
        f"\n# Persona Instructions\n\n{REAL_PERSONA_PROMPT}\n", ""
    )
    wuer_block = f"{PERSONA_BLOCK_START}\n你是吾二。\n{PERSONA_BLOCK_END}"
    expected = f"{stripped}\n\n{wuer_block}" if stripped else wuer_block
    assert req.system_prompt == expected
    # 工具集合不被插件触碰
    assert req.func_tool is func_tool_snapshot


def test_real_pipeline_no_persona_selected(monkeypatch, tmp_path):
    """会话没有选人格时（真实代码不注入），插件只追加、不误删。"""
    monkeypatch.setattr(persona_mgr_mod, "sp", _FakeSp())
    persona_file = tmp_path / "prompt.txt"
    persona_file.write_text("你是吾二。", encoding="utf-8")
    monkeypatch.setattr(wuer_main, "PROMPT_FILE", persona_file)

    pm = _make_persona_manager()
    ctx = _FakeContext(pm)
    event = _FakeEvent()

    class _NoPersonaConversation:
        persona_id = "[%None]"  # AstrBot 的“无人格”哨兵值

    req = ProviderRequest(
        prompt="在吗",
        system_prompt="",
        contexts=[],
        conversation=_NoPersonaConversation(),
    )
    asyncio.run(
        _ensure_persona_and_skills(
            req, {"computer_use_runtime": "none"}, ctx, event
        )
    )
    assert "# Persona Instructions" not in req.system_prompt
    assembled = req.system_prompt

    plugin = WuerPlugin(context=ctx)
    asyncio.run(plugin.inject_wuer_persona(event=event, req=req))

    wuer_block = f"{PERSONA_BLOCK_START}\n你是吾二。\n{PERSONA_BLOCK_END}"
    expected = f"{assembled}\n\n{wuer_block}" if assembled else wuer_block
    assert req.system_prompt == expected
    assert req.contexts == []
