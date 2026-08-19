"""astrbot_plugin_wuer：吾二人格接管插件。

在每次 LLM 请求前，将 AstrBot 已注入的原人格（``# Persona Instructions``
块及其预设开场对话）从请求中剥除，再把同目录 ``prompt.txt`` 中的
吾二人格写入 ``ProviderRequest.system_prompt``，实现人格的完整接管。
"""

from pathlib import Path

from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star

PROMPT_FILE = Path(__file__).with_name("prompt.txt")

# 固定且唯一的人格块标记，用于幂等检查：同一个 ProviderRequest 中
# 已存在起始标记时不再重复注入。
PERSONA_BLOCK_START = "<!-- wuer_persona_start -->"
PERSONA_BLOCK_END = "<!-- wuer_persona_end -->"

# AstrBot 注入原人格的固定格式（astrbot/core/astr_main_agent.py:
# req.system_prompt += f"\n# Persona Instructions\n\n{prompt}\n"）。
# 本插件按同一格式精确剥除，与 AstrBot 4.27.3 耦合，升级时需复查。
PERSONA_BLOCK_TEMPLATE = "\n# Persona Instructions\n\n{prompt}\n"


class WuerPlugin(Star):
    """wuer 人格接管插件。

    接管语义：AstrBot 默认注入的“人格”（persona 提示词与预设开场对话）
    不再出现在最终请求中，由 prompt.txt 中的 wuer 人格完整替代。
    安全提示、技能、工具、知识库等其余运行时内容不属于“人格”，保留不动。

    priority=-1000 仅表示在 hook 排序中靠后执行（让普通优先级插件
    先完成修改，wuer 最后处理），它不是排他机制：优先级更低的
    其他插件仍可能在其后继续修改请求。
    """

    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context)
        # 加载器会传入插件配置；本插件暂无配置项，保留入参以兼容加载协议。
        self.config = config or {}

    def _load_persona(self) -> str:
        """读取人格文本。任何失败均 fail-open：记录警告并返回空串。"""
        try:
            return PROMPT_FILE.read_text(encoding="utf-8").strip()
        except Exception as e:
            self.logger.warning("wuer: 读取 prompt.txt 失败，跳过本次注入: %s", e)
            return ""

    async def _strip_builtin_persona(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        """剥除 AstrBot 已注入的原人格块与预设开场对话。

        通过 persona_manager 重新解析当前会话人格，得到确切的提示词文本后
        按固定格式精确移除，避免脆弱的字符串切割。任何失败均 fail-open：
        记录警告并保留原样，绝不阻断请求。
        """
        try:
            if not req.conversation:
                # 第三方 Agent 等路径没有 conversation，AstrBot 未注入人格。
                return
            cfg = self.context.get_config(umo=event.unified_msg_origin).get(
                "provider_settings", {}
            )
            _, persona, _, _ = (
                await self.context.persona_manager.resolve_selected_persona(
                    umo=event.unified_msg_origin,
                    conversation_persona_id=req.conversation.persona_id,
                    platform_name=event.get_platform_name(),
                    provider_settings=cfg,
                )
            )
            if not persona:
                return
            prompt = persona.get("prompt") or ""
            if prompt:
                block = PERSONA_BLOCK_TEMPLATE.format(prompt=prompt)
                if block in req.system_prompt:
                    req.system_prompt = req.system_prompt.replace(block, "")
                else:
                    self.logger.warning(
                        "wuer: 未在 system_prompt 中找到原人格块，跳过剥除"
                    )
            begin_dialogs = persona.get("_begin_dialogs_processed")
            if (
                begin_dialogs
                and isinstance(req.contexts, list)
                and req.contexts[: len(begin_dialogs)] == begin_dialogs
            ):
                del req.contexts[: len(begin_dialogs)]
        except Exception as e:
            self.logger.warning(
                "wuer: 剥除原人格失败，本次请求将保留原人格: %s", e
            )

    @filter.on_llm_request(priority=-1000)
    async def inject_wuer_persona(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        """剥除原人格并向 req.system_prompt 注入 wuer 人格块。

        人格相关的修改只涉及 system_prompt 中的人格块与 contexts 开头的
        预设开场对话；不触碰 req.prompt / 其余 contexts /
        req.extra_user_content_parts / 工具集合；不调用
        event.stop_event()；任何异常只记录警告，请求照常继续。
        """
        try:
            persona = self._load_persona()
            if not persona:
                # 人格文件为空/缺失/读取失败：完全不改请求（原人格也保留）。
                return
            if PERSONA_BLOCK_START in req.system_prompt:
                # 同一请求已接管过，保证幂等。
                return
            await self._strip_builtin_persona(event, req)
            block = f"{PERSONA_BLOCK_START}\n{persona}\n{PERSONA_BLOCK_END}"
            if req.system_prompt:
                req.system_prompt = f"{req.system_prompt}\n\n{block}"
            else:
                req.system_prompt = block
        except Exception as e:
            self.logger.warning("wuer: 人格接管失败，请求照常继续: %s", e)
