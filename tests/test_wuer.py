"""astrbot_plugin_wuer 的纯内存单元测试。

不启动真实模型、QQ 平台或 AstrBot 服务；通过 Dummy Context 直接
实例化插件并调用 hook。运行方式见 README / 计划：
    PYTHONPATH=/root/projects/tmp/AstrBot python -m pytest tests/
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

PLUGIN_DIR = Path(__file__).resolve().parents[1]
# 让 `astrbot_plugin_wuer` 可作为包导入（其父目录即工作区根）。
sys.path.insert(0, str(PLUGIN_DIR.parent))

from astrbot.core.provider.entities import ProviderRequest  # noqa: E402
from astrbot.core.star.star_handler import (  # noqa: E402
    EventType,
    star_handlers_registry,
)

from astrbot_plugin_wuer import main as wuer_main  # noqa: E402
from astrbot_plugin_wuer.main import (  # noqa: E402
    PERSONA_BLOCK_END,
    PERSONA_BLOCK_START,
    WuerPlugin,
)

HANDLER_FULL_NAME = "astrbot_plugin_wuer.main_inject_wuer_persona"


@pytest.fixture()
def plugin():
    # Star.__init__ 在缺少 star_map 元数据时回退到全局 logger，可直接实例化。
    return WuerPlugin(context=SimpleNamespace())


@pytest.fixture()
def persona_file(tmp_path, monkeypatch):
    """把插件的人格文件指向临时路径，返回该路径供用例写入。"""
    path = tmp_path / "prompt.txt"
    monkeypatch.setattr(wuer_main, "PROMPT_FILE", path)
    return path


def run_hook(plugin, req):
    asyncio.run(plugin.inject_wuer_persona(event=None, req=req))


# ---------- metadata.yaml ----------


def _load_metadata():
    with open(PLUGIN_DIR / "metadata.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_metadata_required_fields_present_and_nonempty():
    md = _load_metadata()
    for field in ("name", "desc", "version", "author"):
        assert field in md, f"缺少必填字段 {field}"
        assert str(md[field]).strip(), f"必填字段 {field} 为空"


def test_metadata_name_matches_dir_and_is_identifier():
    md = _load_metadata()
    assert md["name"] == PLUGIN_DIR.name == "astrbot_plugin_wuer"
    assert md["name"].isidentifier()


# ---------- 注入行为 ----------


def test_persona_appended_and_original_system_prompt_preserved(plugin, persona_file):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    original = "AstrBot 安全与工具提示"
    req = ProviderRequest(system_prompt=original)
    run_hook(plugin, req)
    assert req.system_prompt.startswith(original)
    assert PERSONA_BLOCK_START in req.system_prompt
    assert PERSONA_BLOCK_END in req.system_prompt
    assert "你是吾二。" in req.system_prompt
    # 原内容在人格块之前，未被改写
    assert req.system_prompt.index(original) < req.system_prompt.index(
        PERSONA_BLOCK_START
    )


def test_idempotent_within_same_request(plugin, persona_file):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    req = ProviderRequest(system_prompt="base")
    run_hook(plugin, req)
    snapshot = req.system_prompt
    run_hook(plugin, req)
    assert req.system_prompt == snapshot
    assert req.system_prompt.count(PERSONA_BLOCK_START) == 1


def test_empty_persona_leaves_request_untouched(plugin, persona_file):
    persona_file.write_text("   \n  ", encoding="utf-8")
    req = ProviderRequest(system_prompt="base")
    run_hook(plugin, req)
    assert req.system_prompt == "base"


def test_missing_file_does_not_raise(plugin, persona_file):
    # persona_file 指向一个从未创建的路径
    req = ProviderRequest(system_prompt="base")
    run_hook(plugin, req)
    assert req.system_prompt == "base"


def test_read_error_does_not_raise(plugin, monkeypatch, tmp_path):
    # read_text 抛出非文件缺失类异常（如编码/权限/IO 错误）时同样 fail-open
    monkeypatch.setattr(wuer_main, "PROMPT_FILE", tmp_path)  # 目录：read_text 必抛错
    req = ProviderRequest(system_prompt="base")
    run_hook(plugin, req)
    assert req.system_prompt == "base"


def test_inject_into_empty_system_prompt(plugin, persona_file):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    req = ProviderRequest(system_prompt="")
    run_hook(plugin, req)
    assert PERSONA_BLOCK_START in req.system_prompt
    assert "你是吾二。" in req.system_prompt


def test_other_request_fields_untouched(plugin, persona_file):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    req = ProviderRequest(
        prompt="用户消息",
        system_prompt="base",
        contexts=[{"role": "user", "content": "历史"}],
    )
    req.extra_user_content_parts.append({"type": "text", "text": "额外部分"})
    snapshot = (req.prompt, list(req.contexts), list(req.extra_user_content_parts),
                req.func_tool)
    run_hook(plugin, req)
    assert req.prompt == snapshot[0]
    assert req.contexts == snapshot[1]
    assert req.extra_user_content_parts == snapshot[2]
    assert req.func_tool is snapshot[3]


# ---------- hook 注册与覆盖范围 ----------


def test_hook_registered_with_expected_type_and_priority():
    md = star_handlers_registry.get_handler_by_full_name(HANDLER_FULL_NAME)
    assert md is not None, "inject_wuer_persona 未注册到 star_handlers_registry"
    assert md.event_type == EventType.OnLLMRequestEvent
    assert md.extras_configs.get("priority") == -1000


def test_plugin_registers_no_other_handlers():
    """插件只应注册这一个 hook。

    禁用语义由此保证：框架在插件 activated=False 时不再调用其 handler
    （astrbot/core/star/register/star_handler.py 的过滤逻辑），而注入逻辑
    只挂在 on_llm_request 上，因此禁用后不会发生任何注入。
    """
    handlers = [
        md
        for md in star_handlers_registry._handlers
        if md.handler_module_path == "astrbot_plugin_wuer.main"
    ]
    assert len(handlers) == 1
    assert handlers[0].event_type == EventType.OnLLMRequestEvent


def test_llm_generate_path_out_of_scope():
    """Context.llm_generate()/tool_loop_agent() 不触发 on_llm_request 事件
    （astrbot/core/star/context.py），本插件不覆盖该路径。

    结构性断言：插件类不重写 llm_generate，也没有除注入 hook 外的其他
    公开行为入口。
    """
    assert "llm_generate" not in WuerPlugin.__dict__
    assert "tool_loop_agent" not in WuerPlugin.__dict__


# ---------- 人格接管（剥除 AstrBot 原人格） ----------

BUILTIN_PROMPT = "你是 AstrBot 的默认猫娘人格。"
BUILTIN_BLOCK = f"\n# Persona Instructions\n\n{BUILTIN_PROMPT}\n"


class _FakePersonaManager:
    def __init__(self, persona):
        self._persona = persona

    async def resolve_selected_persona(self, **kwargs):
        return ("pid", self._persona, None, False)


class _FakeContext:
    def __init__(self, persona):
        self.persona_manager = _FakePersonaManager(persona)

    def get_config(self, umo=None):
        return {}


class _FakeEvent:
    unified_msg_origin = "test_umo"

    def get_platform_name(self):
        return "test"


class _FakeConversation:
    persona_id = "pid"


def _takeover_plugin(persona):
    return WuerPlugin(context=_FakeContext(persona))


def _takeover_req(begin_dialogs=None):
    contexts = list(begin_dialogs or []) + [{"role": "user", "content": "真实历史"}]
    return ProviderRequest(
        prompt="用户消息",
        system_prompt="安全提示\n\nprompt 前缀" + BUILTIN_BLOCK + "\n技能提示\n",
        contexts=contexts,
        conversation=_FakeConversation(),
    )


def _run_takeover(plugin, req):
    asyncio.run(plugin.inject_wuer_persona(event=_FakeEvent(), req=req))


def test_builtin_persona_block_removed(persona_file):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    plugin = _takeover_plugin({"prompt": BUILTIN_PROMPT})
    req = _takeover_req()
    _run_takeover(plugin, req)
    # 原人格块被剥除，其余内容（安全提示/前缀/技能提示）保留
    assert BUILTIN_PROMPT not in req.system_prompt
    assert "# Persona Instructions" not in req.system_prompt
    assert "安全提示" in req.system_prompt
    assert "prompt 前缀" in req.system_prompt
    assert "技能提示" in req.system_prompt
    # wuer 人格已注入
    assert PERSONA_BLOCK_START in req.system_prompt
    assert "你是吾二。" in req.system_prompt


def test_builtin_persona_begin_dialogs_removed(persona_file):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    begin_dialogs = [
        {"role": "user", "content": "预设问"},
        {"role": "assistant", "content": "预设答"},
    ]
    plugin = _takeover_plugin(
        {"prompt": BUILTIN_PROMPT, "_begin_dialogs_processed": begin_dialogs}
    )
    req = _takeover_req(begin_dialogs=begin_dialogs)
    _run_takeover(plugin, req)
    # 预设开场对话被剥除，真实历史保留
    assert req.contexts == [{"role": "user", "content": "真实历史"}]


def test_strip_failure_is_fail_open(persona_file, monkeypatch):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    plugin = _takeover_plugin({"prompt": BUILTIN_PROMPT})

    async def _boom(**kwargs):
        raise RuntimeError("persona 解析失败")

    monkeypatch.setattr(
        plugin.context.persona_manager, "resolve_selected_persona", _boom
    )
    req = _takeover_req()
    _run_takeover(plugin, req)
    # 剥除失败时原人格保留（不阻断），wuer 人格仍然注入
    assert BUILTIN_PROMPT in req.system_prompt
    assert PERSONA_BLOCK_START in req.system_prompt


def test_no_builtin_persona_nothing_stripped(persona_file):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    plugin = _takeover_plugin(None)
    req = _takeover_req()
    before = req.system_prompt
    _run_takeover(plugin, req)
    # 无人格时不动原有内容，仅追加 wuer 块
    assert req.system_prompt.startswith(before)
    assert PERSONA_BLOCK_START in req.system_prompt


def test_takeover_idempotent(persona_file):
    persona_file.write_text("你是吾二。", encoding="utf-8")
    plugin = _takeover_plugin({"prompt": BUILTIN_PROMPT})
    req = _takeover_req()
    _run_takeover(plugin, req)
    snapshot = req.system_prompt
    _run_takeover(plugin, req)
    assert req.system_prompt == snapshot
    assert req.system_prompt.count(PERSONA_BLOCK_START) == 1


def test_no_conversation_no_strip(persona_file):
    # 第三方 Agent 路径：req 无 conversation，AstrBot 未注入人格，直接注入即可
    persona_file.write_text("你是吾二。", encoding="utf-8")
    plugin = _takeover_plugin({"prompt": BUILTIN_PROMPT})
    req = ProviderRequest(system_prompt="第三方上下文", conversation=None)
    _run_takeover(plugin, req)
    assert req.system_prompt.startswith("第三方上下文")
    assert PERSONA_BLOCK_START in req.system_prompt


# ---------- 与 AstrBot 真实源码对齐的守卫测试 ----------
# 直接读取 /root/projects/tmp/AstrBot 的真实源码做断言，
# AstrBot 升级后若注入格式或 API 变动，这两个测试会立刻报警。

ASTRBOT_ROOT = Path(
    __import__("os").environ.get("ASTRBOT_ROOT", "/root/projects/tmp/AstrBot")
)


def test_persona_block_template_matches_real_source():
    """插件剥除用的人格块格式必须和 AstrBot 真实注入代码完全一致。"""
    src = (ASTRBOT_ROOT / "astrbot/core/astr_main_agent.py").read_text(
        encoding="utf-8"
    )
    needle = 'req.system_prompt += f"\\n# Persona Instructions\\n\\n{prompt}\\n"'
    assert needle in src, "AstrBot 人格注入格式已变化，剥除逻辑需要复查"
    assert wuer_main.PERSONA_BLOCK_TEMPLATE == "\n# Persona Instructions\n\n{prompt}\n"


def test_persona_manager_api_matches_real_source():
    """resolve_selected_persona 的真实签名必须包含插件用到的参数。"""
    import inspect

    from astrbot.core.persona_mgr import PersonaManager

    sig = inspect.signature(PersonaManager.resolve_selected_persona)
    for param in (
        "umo",
        "conversation_persona_id",
        "platform_name",
        "provider_settings",
    ):
        assert param in sig.parameters, f"persona_manager API 变动：缺少 {param}"
    # Context 必须暴露 persona_manager 与 get_config
    from astrbot.core.star.context import Context

    ctx_src = inspect.getsource(Context)
    assert "persona_manager" in ctx_src
    assert "def get_config" in ctx_src
