"""
Agnes AI 图片生成插件
====================
基于 Agnes AI API (agnes-image-2.5-flash) 的文生图/图生图插件。
生成图片后自动发送到聊天，支持合并转发（QQ）和直接发送。
"""

import asyncio
import base64
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Dict

import aiohttp

from core.plugin import BasePlugin, logger, register
from core.chat.message_utils import KiraMessageBatchEvent
from core.chat import MessageChain
from core.chat.message_elements import Image, Text
from core.utils.path_utils import get_data_path


def _supports_timeout(fn) -> bool:
    """客户端 send_action 是否接受 timeout 关键字（老核心没有这个形参）。"""
    try:
        import inspect

        return "timeout" in inspect.signature(fn).parameters
    except Exception:
        return False


# ─── 风格提示词映射 ─────────────────────────────────────────────

STYLE_PROMPTS: dict[str, str] = {
    "anime": "anime illustration style, cel shading, soft lighting, highly detailed, vibrant colors",
    "realistic": "photorealistic, cinematic lighting, 8k resolution, highly detailed, sharp focus, professional photography",
    "oil_painting": "oil painting style, visible brush strokes, classical art composition, rich texture and depth",
    "watercolor": "watercolor painting, soft edges, flowing colors, artistic, delicate washes, paper texture",
}

# ─── 可用尺寸 ────────────────────────────────────────────────────

# 档位式尺寸（Agnes Image 2.1/2.5 Flash 推荐，配合 ratio 使用）
SIZE_TIERS: list[str] = ["1K", "2K", "3K", "4K"]

SIZE_TIER_LABELS: dict[str, str] = {
    "1K": "1K（约1024px）",
    "2K": "2K（约2048px）",
    "3K": "3K（约3072px）",
    "4K": "4K（约4096px）",
}

# 全部合法尺寸（档位；自定义宽高由插件配置 custom_width/custom_height 提供）
SIZE_OPTIONS: list[str] = SIZE_TIERS

SIZE_LABELS: dict[str, str] = {
    **SIZE_TIER_LABELS,
}

# 宽高比（配合档位式尺寸）
RATIO_OPTIONS: list[str] = [
    "1:1", "3:4", "4:3", "16:9", "9:16", "2:3", "3:2", "21:9",
]

RATIO_LABELS: dict[str, str] = {
    "1:1": "正方形",
    "3:4": "竖图",
    "4:3": "横图",
    "16:9": "宽屏",
    "9:16": "手机竖屏",
    "2:3": "竖图 2:3",
    "3:2": "横图 3:2",
    "21:9": "超宽屏",
}

STYLE_LABELS: dict[str, str] = {
    "anime": "动漫",
    "realistic": "写实",
    "oil_painting": "油画",
    "watercolor": "水彩",
}

# ─── 参考图限制与顺序约定 ───────────────────────────────────────

# Agnes 服务端硬限制：参考图 > 6 张直接 400（"输入图数量不能超过 6"）。
# 形象图也占一个名额，所以这里是"总数"而不是"用户参考图数量"。
MAX_REFERENCE_IMAGES = 6

# 中国站 API 地址。platform.agnes-ai.cn 是网页控制台，不是 API；
# 旧配置里写成 platform 会得到 404（HTML），这里自动纠正。
CN_API_BASE = "https://api.agnes-ai.cn/v1/images/generations"

# ─── 工具描述与参数（静态基础；initialize() 按配置动态补充）──────

PLUGIN_ID = "agnes_image_gen"
TOOL_NAME = "agnes_image_gen"

TOOL_DESCRIPTION = (
    "通过 Agnes AI 生成图片。用户要画图、生图、图生图时调用。\n\n"
    "参考图用 reference_images 按顺序传（最多 6 张；'selfie' = Bot 形象图）。\n\n"
    "prompt 由你写，插件原样发送。默认生成后发送到聊天；只需要生成图片、不需要发送时传 send=false"
    "（子代理/无会话上下文默认不发送）。完成后会发送图片，或返回/通知生成结果；"
    "简短告知用户即可，不要用 <file> 重发。"
)

STYLE_HINT_TEMPLATE = (
    "\n\n风格参考（可选，默认：{default_style}；由你写进 prompt，插件不会自动追加；可选用/融合）：\n"
    "动漫：{anime}\n"
    "写实：{realistic}\n"
    "油画：{oil_painting}\n"
    "水彩：{watercolor}"
)

TOOL_PARAMS: dict = {
    "type": "object",
    "properties": {
        "prompt": {
            "type": "string",
            "description": (
                "完整英文生图提示词；插件原样发送，不改写、不追加风格词。\n"
                "用 'reference image 1'、'reference image 2' 指代参考图，并写清从每张图取什么：\n"
                "角色 / 背景 / 服装 / 物体 / 画风 / 构图（如 'the character from reference image 1'）。\n"
                "参考图已带视觉信息，不要反推外貌，文字只需写依照什么来实现目标改变。"
            ),
        },
        "reference_images": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "参考图列表，顺序就是最终顺序。第 1 个 = reference image 1……最多 6 个。\n"
                "每项支持：http(s) URL、KiraAI 相对路径、绝对路径、data:image base64、"
                "'selfie'（Bot 形象图）。\n"
                "用户发图时填消息上下文里的 file_path。纯文生图留空。"
            ),
        },
        "size": {
            "type": "string",
            "description": (
                "尺寸档位：1K/2K/3K/4K。未指定时用插件默认值；"
                "要高清/4K 时用 2K 或 4K；精确分辨率用 custom_size。"
            ),
        },
        "ratio": {
            "type": "string",
            "description": (
                "宽高比：1:1/3:4/4:3/16:9/9:16/2:3/3:2/21:9。"
                "未指定时用插件默认值；custom_size 时无效。"
            ),
        },
        "custom_size": {
            "type": "string",
            "description": (
                "精确尺寸，格式 宽x高（如 1024x768）；仅用户明确要求时用；"
                "未指定时用插件默认配置。"
            ),
        },
        "count": {
            "type": "integer",
            "description": (
                "生成张数，默认 1。Agnes 单次只回 1 张，插件分多次请求，"
                "张数越多越慢。"
            ),
            "default": 1,
        },
        "send": {
            "type": "boolean",
            "description": (
                "是否把生成的图片发送到当前聊天。true=发送；false=只生成并保存，不发送"
                "（结果/通知里给出本地文件路径）。省略时：普通会话默认发送；"
                "子代理和无会话上下文默认不发送。"
            ),
        },
    },
    "required": ["prompt"],
}


# ─── 参考图压缩实现（模块级，便于单测与异常隔离）────────────────

# 实测（q95、细节丰富内容）：JPEG 约 0.676 字节/像素，且与分辨率无关。
# 用于「像素预算被关闭但体积预算启用」时从体积反推目标边长。
_EST_BYTES_PER_PIXEL = 0.676

# 运行期缓存清理时，跳过最近这么多秒内写入的文件（可能正在发送途中）
_CACHE_INFLIGHT_GRACE = 30.0

# 本地参考图读取前的硬上限（防超大文件先读进内存再检查）
_MAX_REFERENCE_FILE_BYTES = 256 * 1024 * 1024

# 生成图片下载的硬上限（防止异常 URL 返回超大内容把内存撑爆）
_MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024


def _safe_int(value, default: int = 1) -> int:
    """把工具参数安全转成 int（失败回退默认值）"""
    try:
        if isinstance(value, bool):
            return int(value)
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _parse_bool(value, default: bool) -> bool:
    """把工具参数安全转成 bool（支持 bool / 数字 / 常见字符串）"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "on", "是", "发", "发送"}:
            return True
        if text in {"0", "false", "no", "n", "off", "否", "不", "不发", "不发送"}:
            return False
    return default


def _compute_target_edge(max_bytes: int, max_pixels: int,
                         orig_w: int, orig_h: int, math_mod) -> int:
    """把预算换算成降采样目标边长

    ⚠️ 两种预算都必须正确处理，否则会把图压成 1x1：
    - 有像素预算：边长 = isqrt(像素预算)
    - **像素预算关闭(=0) 但体积预算启用**：按实测 bytes/pixel 从体积反推边长。
      这里不能退化成 1（历史 bug：6000x4000 的 15MB 图被压成 1x1，等于销毁数据）
    - 两者都未启用：不缩放
    - 结果不超过原图（避免放大）
    """
    longest = max(orig_w, orig_h)
    if max_pixels > 0:
        edge = int(math_mod.isqrt(max(1, max_pixels)))
    elif max_bytes > 0:
        est_pixels = max(1, int(max_bytes / _EST_BYTES_PER_PIXEL))
        edge = int(math_mod.isqrt(est_pixels))
    else:
        return longest
    return max(1, min(edge, longest))


def _shrink_bytes_impl(data, max_bytes, max_pixels, _io, _math,
                       _PILImage, _PILImageOps):
    """实际压缩逻辑（由 _shrink_reference_sync 包裹调用）"""
    out = b""            # 防御性初始化：任何路径提前退出都不会 NameError
    out_mime = ""
    with _PILImage.open(_io.BytesIO(data)) as opened:
        # 像素炸弹保护（与框架一致）：超 PIL 上限的图直接放弃处理，交回原图
        max_pixels_limit = _PILImage.MAX_IMAGE_PIXELS
        if (max_pixels_limit is not None
                and opened.width * opened.height > max_pixels_limit):
            logger.warning("[agnes_image_gen] 参考图像素数超 PIL 上限，跳过压缩")
            return data, ""

        # 动图（GIF/WebP）不做单帧压缩，避免把动图压成静态图
        if getattr(opened, "is_animated", False) or getattr(opened, "n_frames", 1) > 1:
            return data, ""

        if len(data) <= max_bytes and opened.width * opened.height <= max_pixels:
            return data, ""          # 未超限：不解码、不重编码

        edge = _compute_target_edge(
            max_bytes, max_pixels, opened.width, opened.height, _math
        )

        # JPEG 专用快速路径：让解码器直接吐出降尺寸结果，
        # 省掉"全分辨率解码 + 大图 LANCZOS"的开销（实测约快 30%）。
        # 对非 JPEG 是安全的空操作。
        try:
            opened.draft("RGB", (edge, edge))
        except Exception:
            pass

        transposed = _PILImageOps.exif_transpose(opened)
        try:
            has_alpha = transposed.mode in {"RGBA", "LA"} or (
                transposed.mode == "P" and "transparency" in transposed.info
            )
            out_fmt = "PNG" if has_alpha else "JPEG"
            out_mime = "image/png" if has_alpha else "image/jpeg"
            im = transposed.convert("RGBA" if has_alpha else "RGB")
            try:
                im.thumbnail((edge, edge), _PILImage.Resampling.LANCZOS)
                buf = _io.BytesIO()
                save_kwargs: dict = {"optimize": True}
                if out_fmt == "JPEG":
                    save_kwargs["quality"] = 95
                im.save(buf, out_fmt, **save_kwargs)
                out = buf.getvalue()
            finally:
                im.close()
        finally:
            transposed.close()

    # 压缩反而变大就保留原图（异常情况兜底）
    if out and len(out) < len(data):
        return out, out_mime
    return data, ""


class AgnesImageGenPlugin(BasePlugin):
    """Agnes AI 图片生成插件

    通过 Agnes AI API 生成高质量图片，支持：
    - 文生图：纯文本描述生成图片
    - 图生图：基于参考图片 URL 生成变体
    - 多种风格：动漫 / 写实 / 油画 / 水彩
    - 尺寸档位：1K / 2K / 3K / 4K（配合 8 种宽高比），支持自定义宽高
    - 发送模式：合并转发（QQ）/ 逐张直接发送
    """

    # ── 生命周期 ─────────────────────────────────────────────────

    def __init__(self, ctx, cfg: dict):
        super().__init__(ctx, cfg)

        # API 设置
        api_sec = cfg.get("section_api", {})
        self.api_key: str = api_sec.get("api_key", "")
        api_base = str(
            api_sec.get("api_base", "https://apihub.agnes-ai.com/v1/images/generations")
            or ""
        ).strip()
        # 兼容旧配置：platform.agnes-ai.cn 是控制台网页，POST 会 404（返回 HTML）
        if "platform.agnes-ai.cn" in api_base:
            logger.warning(
                "[agnes_image_gen] api_base 指向了中国站控制台（platform.agnes-ai.cn，"
                "不是 API），已自动改为 https://api.agnes-ai.cn/v1/images/generations"
            )
            api_base = CN_API_BASE
        self.api_base: str = api_base or "https://apihub.agnes-ai.com/v1/images/generations"
        self.model: str = api_sec.get("model", "agnes-image-2.5-flash")
        self.timeout: int = max(5, min(360, _safe_int(api_sec.get("timeout", 180), 180)))

        # 生成设置
        gen_sec = cfg.get("section_generation", {})
        self.default_size: str = gen_sec.get("default_size", "2K")
        if self.default_size not in SIZE_OPTIONS:
            self.default_size = "2K"
        self.default_ratio: str = gen_sec.get("default_ratio", "16:9")
        if self.default_ratio not in RATIO_OPTIONS:
            self.default_ratio = "16:9"
        # 自定义宽高（可选）：填了则 LLM 传 custom_size 时使用，宽高分开配置
        self.custom_width: int = max(0, _safe_int(gen_sec.get("custom_width", 0), 0))
        self.custom_height: int = max(0, _safe_int(gen_sec.get("custom_height", 0), 0))
        if self.custom_width and self.custom_height:
            self.custom_size: str = f"{self.custom_width}x{self.custom_height}"
        else:
            self.custom_size: str = ""
        self.default_style: str = gen_sec.get("default_style", "anime")
        if self.default_style not in STYLE_PROMPTS:
            self.default_style = "anime"
        # 是否在工具描述里注入四种风格的英文参考（默认开）
        self.inject_style_hint: bool = _parse_bool(
            gen_sec.get("inject_style_hint", True), True
        )
        self.max_count: int = max(1, min(10, _safe_int(gen_sec.get("max_count", 4), 4)))
        # 参考图预处理阈值：体积（字节）与像素数，超过才降采样。
        # Agnes 官方未公开参考图固定上限（413 的成因含"base64 image is too large"），
        # 故用保守可配阈值提前规避；两者都为 0 则完全不做预处理。
        self.max_reference_bytes: int = max(
            0, _safe_int(gen_sec.get("max_reference_bytes", 20 * 1024 * 1024), 20 * 1024 * 1024)
        )
        self.max_reference_pixels: int = max(
            0, _safe_int(gen_sec.get("max_reference_pixels", 32_000_000), 32_000_000)
        )
        # 参考图 base64 总预算：单张上限挡不住"多张都刚好卡线"的请求体膨胀
        self.max_total_reference_bytes: int = max(
            0,
            _safe_int(
                gen_sec.get("max_total_reference_bytes", 32 * 1024 * 1024),
                32 * 1024 * 1024,
            ),
        )

        # 并发上限：每会话 / 全局（同时进行中的生成任务数，含排队等待的）
        self.max_concurrent_per_session: int = max(
            1, min(50, _safe_int(gen_sec.get("max_concurrent_per_session", 5), 5))
        )
        self.max_concurrent_global: int = max(
            1, min(200, _safe_int(gen_sec.get("max_concurrent_global", 20), 20))
        )

        # 异步生成：工具快速返回，后台生成+发送，完成后 publish_notice 通知 LLM 接话（默认开）
        self.async_generate: bool = _parse_bool(gen_sec.get("async_generate", True), True)

        # 自我形象参考图：优先用插件配置，未配置则自动读取 KiraAI 系统设置
        self._configured_selfie_path: str = gen_sec.get("selfie_image_path", "") or ""
        self.selfie_image_path: str = self._configured_selfie_path
        self._selfie_resolved: bool = bool(self.selfie_image_path)
        # 形象图来源：config（插件显式配置，永不过期）/ bot_config / persona
        self._selfie_source: str = "config" if self.selfie_image_path else ""
        self._selfie_checked_at: float = 0.0
        self._selfie_ttl: float = 60.0

        # 发送设置
        send_sec = cfg.get("section_sending", {})
        self.send_as_forward: bool = _parse_bool(send_sec.get("send_as_forward", True), True)
        # 合并转发等待回包秒数（NapCat 默认 10s，转发要打包上传图片，常不够）
        try:
            self.forward_timeout: float = max(
                0.0, min(300.0, float(send_sec.get("forward_timeout", 60) or 0))
            )
        except (TypeError, ValueError):
            self.forward_timeout = 60.0
        self.image_storage_dir: str = send_sec.get("image_storage_dir", "files/agnes")
        self.save_generated: bool = _parse_bool(send_sec.get("save_generated", True), True)
        self.max_cache_files: int = max(
            0, _safe_int(send_sec.get("max_cache_files", 100), 100)
        )
        self.proxy: str = send_sec.get("proxy", "")

        self._storage_dir: Optional[Path] = None
        # 后台生成任务：按任务 id 管理（同一会话可并发多个），异步模式下工具快速返回
        self._gen_tasks: Dict[str, asyncio.Task] = {}
        # 每个会话正在进行的任务数（含排队等待）
        self._session_counts: Dict[str, int] = {}
        # 会话级发送锁：并发生成，但发送串行（避免消息交错/合并转发互相打断）
        self._send_locks: Dict[str, asyncio.Lock] = {}
        # 发送锁使用计数（引用计数：0 且未锁才回收，避免误删）
        self._send_lock_users: Dict[str, int] = {}
        # 正在发送途中的文件路径（缓存清理跳过，避免删掉正在发的图）
        self._inflight_paths: set = set()
        # 运行期缓存清理任务（合并并发触发，避免清理风暴）
        self._cache_cleanup_task: Optional[asyncio.Task] = None

    def _build_tool_description(self) -> str:
        """静态基础描述 + 可选的风格参考（由 inject_style_hint 控制）"""
        desc = TOOL_DESCRIPTION
        if self.inject_style_hint:
            desc += STYLE_HINT_TEMPLATE.format(
                default_style=STYLE_LABELS.get(self.default_style, self.default_style),
                **STYLE_PROMPTS,
            )
        return desc

    def _build_tool_parameters(self) -> dict:
        """在静态参数基础上填入当前配置的默认值（配置保存后会重新构建）"""
        import copy as _copy

        params = _copy.deepcopy(TOOL_PARAMS)
        props = params["properties"]

        size_desc = (
            "尺寸档位：1K/2K/3K/4K。未指定时用插件默认值"
            f"（当前：{self.default_size}）；要高清/4K 时用 2K 或 4K；"
            "精确分辨率用 custom_size。"
        )
        props["size"]["description"] = size_desc
        props["size"]["default"] = self.default_size

        ratio_desc = (
            "宽高比：1:1/3:4/4:3/16:9/9:16/2:3/3:2/21:9。未指定时用插件默认值"
            f"（当前：{self.default_ratio}）；custom_size 时无效。"
        )
        props["ratio"]["description"] = ratio_desc
        props["ratio"]["default"] = self.default_ratio

        custom = self.custom_size or "未配置"
        props["custom_size"]["description"] = (
            "精确尺寸，格式 宽x高（如 1024x768）；仅用户明确要求时用；"
            f"未指定时用插件默认配置（当前：{custom}）。"
        )

        props["count"]["description"] = (
            f"生成张数，1~{self.max_count}，默认 1。"
            "Agnes 单次只回 1 张，插件分多次请求，张数越多越慢。"
        )
        return params

    def _refresh_tool_schema(self) -> None:
        """在 _register_plugin_tools_for() 之前更新工具 meta

        KiraAI 的 init_plugin 顺序是 initialize() → _register_plugin_tools_for()，
        所以这里改 comp.tools 后，注册进 tool_mgr 的就是按当前配置生成的 schema。
        只在插件加载/配置保存时执行一次，不进入请求热路径。
        """
        try:
            import core.plugin.registry as plugin_registry

            comps = getattr(plugin_registry, "_plugin_components", None) or {}
            comp = comps.get(PLUGIN_ID)
            if not comp:
                return
            tools = getattr(comp, "tools", None) or {}
            meta = tools.get(TOOL_NAME)
            if not meta:
                return
            meta["description"] = self._build_tool_description()
            meta["parameters"] = self._build_tool_parameters()
        except Exception:
            logger.debug(
                "[agnes_image_gen] 刷新工具 schema 失败，使用静态兜底",
                exc_info=True,
            )

    def _resolve_storage_dir(self, data_dir: Path) -> Path:
        """把 image_storage_dir 收敛到 data/ 内（绝对路径/.. 不允许逃出）"""
        raw = str(self.image_storage_dir or "").strip().replace("\\", "/")
        if not raw:
            raw = "files/agnes"
        data_root = data_dir.resolve()
        try:
            candidate = (data_dir / raw).resolve()
            candidate.relative_to(data_root)
            return candidate
        except (ValueError, OSError):
            logger.warning(
                "[agnes_image_gen] image_storage_dir=%r 不在 data/ 目录内，"
                "已回退到 files/agnes",
                self.image_storage_dir,
            )
            return data_root / "files" / "agnes"

    async def initialize(self):
        """初始化存储目录，验证配置，清理缓存"""
        data_dir = Path(get_data_path())
        self._storage_dir = self._resolve_storage_dir(data_dir)
        self._storage_dir.mkdir(parents=True, exist_ok=True)

        if not self.api_key:
            logger.warning(
                "[agnes_image_gen] API Key 未配置，请在插件设置中填写 Agnes AI 密钥"
            )
        else:
            # 形象图解析是异步的（3.0 需读 persona），这里先试一次用于启动日志
            try:
                await self._resolve_selfie_reference()
            except Exception:
                logger.debug("[agnes_image_gen] 启动时解析形象图失败")
            selfie_info = (
                f", 角色形象参考图={'已配置' if self.selfie_image_path else '未配置'}"
            )
            logger.info(
                "[agnes_image_gen] 已就绪 "
                f"(模型={self.model}, 默认尺寸={self.default_size}, "
                f"默认风格={self.default_style}, 合并转发={self.send_as_forward}"
                f"{selfie_info})"
            )

        # 在 _register_plugin_tools_for() 之前刷新工具描述/参数
        self._refresh_tool_schema()

        await self._cleanup_cache()

    async def terminate(self):
        """清理资源（无持久连接需关闭）；取消后台生成任务"""
        for t in list(self._gen_tasks.values()):
            if t is not None and not t.done():
                t.cancel()
        self._gen_tasks.clear()
        self._session_counts.clear()
        self._send_locks.clear()
        self._send_lock_users.clear()
        self._inflight_paths.clear()
        if self._cache_cleanup_task is not None:
            if not self._cache_cleanup_task.done():
                self._cache_cleanup_task.cancel()
            self._cache_cleanup_task = None
        if getattr(self, "_global_sem", None) is not None:
            self._global_sem = None

    # ── 并发控制 ─────────────────────────────────────────────────

    async def _resolve_selfie_reference(self) -> Optional[str]:
        """解析 Bot 角色形象参考图，返回可直接使用的引用（路径或 data URL）

        解析顺序（逐级回退，任何一级失败都继续往下试）：
        1. 插件配置 selfie_image_path（显式配置，最高优先级）
        2. KiraAI 2.x：bot_config.selfie.path
        3. KiraAI 3.0：persona_mgr.get_reference_image()（3.0 已把 selfie 迁移到 persona 表）

        自动来源（bot_config/persona）带 60 秒 TTL：用户在 WebUI 换了形象图后，
        插件不会一直用启动时缓存的旧路径。插件显式配置则永不自动覆盖。

        返回 None 表示确实没有可用形象图。
        """
        now = time.monotonic()

        # 插件显式配置：每次优先重试；文件暂时不存在也不永久清空配置
        if self._configured_selfie_path:
            try:
                if self._resolve_local_reference_path(self._configured_selfie_path) is not None:
                    self.selfie_image_path = self._configured_selfie_path
                    self._selfie_source = "config"
                    self._selfie_resolved = True
                    self._selfie_checked_at = now
                    return self.selfie_image_path
            except Exception:
                pass

        # 自动来源：TTL 内且文件仍存在则复用
        if (
            self._selfie_source != "config"
            and self._selfie_resolved
            and self.selfie_image_path
            and now - self._selfie_checked_at < self._selfie_ttl
        ):
            try:
                if self._resolve_local_reference_path(self.selfie_image_path) is not None:
                    return self.selfie_image_path
            except Exception:
                pass

        # 过期/文件消失：清空后重新走一遍回退链
        self._selfie_resolved = False
        self.selfie_image_path = ""
        if self._selfie_source == "config":
            self._selfie_source = ""

        # 2.x 旧配置（3.0 上该键已被迁移移除，取到 None/"" 自然跳过）
        if not self.selfie_image_path:
            try:
                kira_selfie = (
                    self.ctx.config.get_config("bot_config.selfie.path", None)
                    or (self.ctx.config.get("bot_config", {}) or {}).get("selfie", {}).get("path", "")
                )
                if kira_selfie and kira_selfie != "None":
                    self.selfie_image_path = str(kira_selfie)
                    self._selfie_source = "bot_config"
                    logger.info(
                        "[agnes_image_gen] 自动读取 KiraAI 系统设置中的"
                        f" Bot 角色形象参考图: {self.selfie_image_path}"
                    )
            except Exception:
                logger.debug("[agnes_image_gen] 读取 bot_config.selfie.path 失败")

        # 3.0 persona 参考图（get_reference_image 接受 persona_id=None 表示当前激活角色）
        if not self.selfie_image_path:
            try:
                persona_mgr = getattr(self.ctx, "persona_mgr", None)
                getter = getattr(persona_mgr, "get_reference_image", None)
                if callable(getter):
                    ref_path = await getter()
                    if ref_path:
                        self.selfie_image_path = str(ref_path)
                        self._selfie_source = "persona"
                        logger.info(
                            "[agnes_image_gen] 自动读取 KiraAI 角色形象参考图（persona）:"
                            f" {self.selfie_image_path}"
                        )
            except Exception:
                logger.debug("[agnes_image_gen] 读取 persona 参考图失败", exc_info=True)

        if self.selfie_image_path:
            self._selfie_resolved = True
            self._selfie_checked_at = time.monotonic()
            return self.selfie_image_path
        return None

    @property
    def _global_semaphore(self) -> asyncio.Semaphore:
        """全局并发信号量（延迟创建，确保绑定到当前事件循环）"""
        sem = getattr(self, "_global_sem", None)
        if sem is None:
            sem = asyncio.Semaphore(self.max_concurrent_global)
            self._global_sem = sem
        return sem

    def _reject_reason(self, sid: str) -> str:
        """判断是否应拒绝本次请求，返回拒绝原因（空字符串表示放行）

        注意：计数在**准入时**即 +1（含排队等待），因此这里的判断
        与下面 _run 中的登记是同一口径，不会出现"先放行后超限"。
        """
        if self._session_counts.get(sid, 0) >= self.max_concurrent_per_session:
            return (
                f"⏳ 当前会话已有 {self._session_counts.get(sid, 0)} 个图片生成任务在排队/进行中，"
                f"已达上限（{self.max_concurrent_per_session}）。"
                "请告知用户稍候，不要重复请求。"
            )
        if len(self._gen_tasks) >= self.max_concurrent_global:
            return (
                f"⏳ 系统当前有 {len(self._gen_tasks)} 个图片生成任务在排队/进行中，"
                f"已达全局上限（{self.max_concurrent_global}）。"
                "请告知用户稍候，不要重复请求。"
            )
        return ""

    def _acquire_slot(self, sid: str) -> str:
        """占用一个并发槽位，返回任务 id（调用方保证已通过 _reject_reason 检查）"""
        task_id = uuid.uuid4().hex
        self._gen_tasks[task_id] = None  # type: ignore[assignment]
        self._session_counts[sid] = self._session_counts.get(sid, 0) + 1
        return task_id

    def _release_slot(self, task_id: str, sid: str) -> None:
        """释放并发槽位（幂等：重复调用/已被清理时安全无操作）

        用 task_id 是否仍登记在册作为"是否已释放"的判据，
        这样 terminate() 清空登记表后，迟到的回调不会误扣新任务的额度。
        """
        if task_id not in self._gen_tasks:
            return
        self._gen_tasks.pop(task_id, None)
        left = self._session_counts.get(sid, 0) - 1
        if left > 0:
            self._session_counts[sid] = left
        else:
            self._session_counts.pop(sid, None)

    def _session_busy(self, sid: str) -> int:
        """该会话在途任务数（供状态查询/日志）"""
        return self._session_counts.get(sid, 0)

    @asynccontextmanager
    async def _send_lock_ctx(self, sid: str):
        """会话级发送锁（引用计数：0 且未锁才回收，避免 sync/async 混用误删）

        框架只在发送 LLM 文本输出时持有会话锁（2.x message_manager / 3.0 execute stage），
        插件直接调用 send_message_chain 并不在其保护范围内。
        并发任务若同时发图，消息可能交错、合并转发可能互相打断，
        因此插件侧自行串行化"下载+发送"这一步（生成仍并发）。
        """
        locks = self._send_locks
        users = getattr(self, "_send_lock_users", None)
        if users is None:
            users = {}
            self._send_lock_users = users
        lock = locks.get(sid)
        if lock is None:
            lock = asyncio.Lock()
            locks[sid] = lock
        users[sid] = users.get(sid, 0) + 1
        try:
            async with lock:
                yield
        finally:
            left = users.get(sid, 1) - 1
            if left > 0:
                users[sid] = left
            else:
                users.pop(sid, None)
                if not lock.locked() and locks.get(sid) is lock:
                    locks.pop(sid, None)

    # ── 缓存管理 ─────────────────────────────────────────────────

    async def _cleanup_cache(self):
        """清理超出上限的旧缓存文件（目录扫描/删除放线程池，不阻塞事件循环）"""
        if self.max_cache_files <= 0 or not self._storage_dir:
            return
        try:
            inflight = frozenset(getattr(self, "_inflight_paths", ()) or ())
            removed = await asyncio.to_thread(self._cleanup_cache_sync, inflight)
            if removed:
                logger.info(f"[agnes_image_gen] 清理了 {removed} 个过期缓存文件")
        except Exception as e:
            logger.warning(f"[agnes_image_gen] 缓存清理失败: {e}")

    def _cleanup_cache_sync(self, inflight=frozenset()) -> int:
        """同步实现：按 mtime 排序后删除超出上限的旧文件

        并发安全：同一时刻可能有其他任务刚下载完文件、正准备发送。
        这里跳过"最近 N 秒内被修改过"的文件（in-flight），以及正在发送中的路径，
        确保不会把正在发送途中的图片删掉（否则用户会收到损坏的图片）。
        单个文件 stat/unlink 失败只跳过该文件，不中止整次清理。
        """
        import time as _time
        entries = []
        for f in self._storage_dir.glob("agnes_*"):
            try:
                entries.append((f.stat().st_mtime, f))
            except OSError:
                continue
        entries.sort(key=lambda item: item[0])
        excess = len(entries) - self.max_cache_files
        if excess <= 0:
            return 0
        cutoff = _time.time() - _CACHE_INFLIGHT_GRACE
        removed = 0
        for mtime, f in entries:
            if removed >= excess:
                break
            try:
                if mtime > cutoff:
                    continue          # 刚写入，可能正在发送，跳过
                if str(f.absolute()) in inflight:
                    continue          # 正在发送途中，跳过
                f.unlink()
                removed += 1
            except OSError:
                continue
        return removed

    def _schedule_cache_cleanup(self) -> None:
        """按会话触发的轻量缓存清理（合并并发请求，最多一个在跑）

        旧实现只在 initialize() 清理一次 ⇒ 长期运行的 bot 文件会无限增长。
        这里在每次发送完成后触发，并用合并标志避免清理风暴。
        """
        if self.max_cache_files <= 0 or self._cache_cleanup_task is not None:
            return

        async def _run():
            try:
                await self._cleanup_cache()
            except Exception:
                logger.debug("[agnes_image_gen] 运行期缓存清理失败")
            finally:
                self._cache_cleanup_task = None

        try:
            self._cache_cleanup_task = asyncio.create_task(_run())
        except Exception:
            self._cache_cleanup_task = None

    async def _delete_files(self, paths: List[str]) -> None:
        """删除本地文件（放线程池，避免阻塞事件循环）"""
        def _do():
            for p in paths:
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass
        await asyncio.to_thread(_do)

    # ── Agnes AI API 调用 ────────────────────────────────────────

    # 重试配置
    _API_MAX_RETRIES: int = 3
    _API_RETRY_DELAY: float = 5.0  # 秒

    async def _call_agnes_api(
        self,
        prompt: str,
        size: str = "1K",
        ratio: str = "1:1",
        n: int = 1,
        reference_image_urls: Optional[List[str]] = None,
    ) -> tuple[Optional[List[str]], str]:
        """调用 Agnes AI 图片生成 API（带自动重试）

        Args:
            prompt: 图片描述提示词（英文）
            size: 图片尺寸（档位 1K/2K/3K/4K 或历史精确尺寸）
            ratio: 宽高比（配合档位式尺寸，如 16:9）
            n: 生成数量
            reference_image_urls: 已解析的参考图片列表（URL 或 data URL），
                由调用方先通过 _resolve_reference_image 逐张处理

        Returns:
            (图片 URL 列表, 错误信息)。成功时错误信息为空字符串；
            失败时列表为 None，错误信息为可展示给用户的详细原因
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "size": size,
            "n": n,
        }

        # 档位式尺寸配合 ratio；自定义精确尺寸不传 ratio（服务端自动标准化）
        if size in SIZE_TIERS:
            payload["ratio"] = ratio

        if reference_image_urls:
            payload["extra_body"] = {
                "image": reference_image_urls,
            }

        timeout = aiohttp.ClientTimeout(total=self.timeout)
        kwargs_base = {"headers": headers, "json": payload, "timeout": timeout}
        if self.proxy:
            kwargs_base["proxy"] = self.proxy

        last_error = ""
        for attempt in range(1, self._API_MAX_RETRIES + 1):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(self.api_base, **kwargs_base) as resp:
                        if resp.status == 200:
                            result = await resp.json()
                            urls = [
                                item["url"]
                                for item in result.get("data", [])
                                if item.get("url")
                            ]
                            if not urls:
                                logger.error(
                                    "[agnes_image_gen] API 返回中没有图片 URL"
                                )
                                return None, "API 返回成功但没有图片 URL（响应中 data 为空）"
                            return urls, ""

                        error_text = await resp.text()
                        logger.warning(
                            f"[agnes_image_gen] API 返回 {resp.status} "
                            f"(第 {attempt}/{self._API_MAX_RETRIES} 次): "
                            f"{error_text[:200]}"
                        )

                        # 4xx 客户端错误不重试（401/403/400 等是参数或认证问题）
                        if 400 <= resp.status < 500 and resp.status != 429:
                            logger.error(
                                f"[agnes_image_gen] 客户端错误 {resp.status}，"
                                f"不重试: {error_text[:200]}"
                            )
                            return None, self._format_api_error(resp.status, error_text)

                        # 429 限流 / 5xx 服务端错误 → 等待后重试
                        if attempt < self._API_MAX_RETRIES:
                            delay = self._API_RETRY_DELAY * attempt
                            logger.info(
                                f"[agnes_image_gen] "
                                f"{'限流' if resp.status == 429 else '服务端异常'}，"
                                f"{delay:.0f} 秒后重试..."
                            )
                            await asyncio.sleep(delay)
                            continue

                        last_error = self._format_api_error(resp.status, error_text)
                        return None, last_error

            except asyncio.TimeoutError:
                logger.warning(
                    f"[agnes_image_gen] 请求超时 "
                    f"(第 {attempt}/{self._API_MAX_RETRIES} 次)"
                )
                if attempt < self._API_MAX_RETRIES:
                    await asyncio.sleep(self._API_RETRY_DELAY)
                    continue
                last_error = f"请求超时（{self.timeout} 秒无响应）"
                return None, last_error

            except aiohttp.ClientError as e:
                logger.warning(
                    f"[agnes_image_gen] 网络异常 (第 {attempt}/{self._API_MAX_RETRIES} 次): {e}"
                )
                if attempt < self._API_MAX_RETRIES:
                    await asyncio.sleep(self._API_RETRY_DELAY)
                    continue
                last_error = f"网络错误: {e}"
                return None, last_error

            except Exception as e:
                logger.error(f"[agnes_image_gen] API 调用异常: {e}")
                return None, f"API 调用异常: {e}"

        logger.error(
            f"[agnes_image_gen] 重试 {self._API_MAX_RETRIES} 次后仍失败: {last_error}"
        )
        return None, last_error or "未知错误"

    async def _generate_images(
        self,
        prompt: str,
        size: str,
        ratio: str,
        count: int,
        reference_image_urls: Optional[List[str]] = None,
    ) -> tuple[Optional[List[str]], str]:
        """生成 count 张图（Agnes 单次请求只返回 1 张）

        中国站实测：n>1 时文生图直接 400（"n 必须为 1"），图生图则静默只回 1 张。
        因此这里固定 n=1，需要多张时由插件串行发多次请求。
        任一批失败：已成功的照常返回（并附带错误说明），全失败才返回 None。
        """
        if count <= 1:
            return await self._call_agnes_api(
                prompt=prompt,
                size=size,
                ratio=ratio,
                n=1,
                reference_image_urls=reference_image_urls,
            )

        logger.info(
            f"[agnes_image_gen] 请求 {count} 张：Agnes 单次只回 1 张，将分 {count} 次请求"
        )
        urls: List[str] = []
        last_error = ""
        for i in range(count):
            batch, err = await self._call_agnes_api(
                prompt=prompt,
                size=size,
                ratio=ratio,
                n=1,
                reference_image_urls=reference_image_urls,
            )
            if batch:
                urls.extend(batch)
            else:
                last_error = f"第 {i + 1}/{count} 张失败：{err}"
                logger.warning(f"[agnes_image_gen] {last_error}")
                if not urls:
                    return None, last_error
                break
        return urls, last_error

    @staticmethod
    def _format_api_error(status: int, error_text: str) -> str:
        """把 API 错误响应整理成可读的错误信息（供 LLM 转述给用户）"""
        detail = error_text.strip()[:300]
        # 尝试从 JSON 错误体里提取 message 字段
        try:
            parsed = json.loads(error_text)
            if isinstance(parsed, dict):
                msg = parsed.get("message")
                if not msg:
                    err_obj = parsed.get("error")
                    if isinstance(err_obj, dict):
                        msg = err_obj.get("message")
                if msg:
                    detail = str(msg)[:300]
        except (json.JSONDecodeError, AttributeError):
            pass

        return f"HTTP {status}：{detail}" if detail else f"HTTP {status}"

    @staticmethod
    def _resolve_local_reference_path(reference: str) -> Optional[Path]:
        """把参考图路径解析为真实存在的本地文件（多候选）

        KiraAI 生态中 LLM 可能给出几种相对路径写法：
        - ``data/temp/xxx.jpg``  → 相对 KiraAI 根目录（含 data 前缀）
        - ``temp/xxx.jpg``       → 相对 data/ 目录（无 data 前缀）
        - 绝对路径 ``C:\\...\\data\\temp\\xxx.jpg``

        逐个尝试，返回第一个存在的文件；都不存在返回 None。
        """
        if not reference:
            return None

        ref = Path(reference)
        if ref.is_absolute():
            return ref if ref.is_file() else None

        data_dir = Path(get_data_path())
        root_dir = data_dir.parent  # KiraAI 根目录
        rel = reference.replace("\\", "/")

        candidates: List[Path] = []
        # 候选1: 相对 data/ 目录，如 "temp/xxx.jpg"
        candidates.append(data_dir / rel)
        # 候选2: 去掉 data/ 前缀后相对 data/ 目录，如 "data/temp/xxx.jpg" → "temp/xxx.jpg"
        if rel.startswith("data/"):
            candidates.append(data_dir / rel[len("data/"):])
        # 候选3: 相对根目录（含 data 前缀），如 "data/temp/xxx.jpg"
        candidates.append(root_dir / rel)

        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    @staticmethod
    def _sniff_image_mime(data: bytes) -> Optional[str]:
        """按魔数判断图片类型（比扩展名可靠：模型可能把 png 存成 .jpg）"""
        if len(data) < 12:
            return None
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return "image/png"
        if data[:3] == b"GIF":
            return "image/gif"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
        if data[:2] == b"\xff\xd8":
            return "image/jpeg"
        if data[:2] == b"BM":
            return "image/bmp"
        return None

    @staticmethod
    def _ext_for_mime(mime: Optional[str]) -> str:
        """把 MIME 映射为文件扩展名（未知时返回空串）"""
        return {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
            "image/bmp": ".bmp",
        }.get(mime or "", "")

    @staticmethod
    def _shrink_reference_sync(
        data: bytes, max_bytes: int, max_pixels: int
    ) -> tuple[bytes, str]:
        """同步降采样（只应通过 asyncio.to_thread 调用）

        与 KiraAI 框架 core/utils/image_compression.py 同款策略：
        EXIF 方向矫正、保留 alpha（透明图存 PNG，避免变黑底）、LANCZOS 重采样、
        optimize 保存。仅在**体积或像素数超限**时才真正解码。

        ⚠️ ``max_pixels`` 是**像素总数**预算，不是边长；且**可能为 0（未启用）**，
        两种预算都必须正确处理，否则会把图压成 1x1（等于销毁数据）。

        任何异常都不外泄：返回原图交给调用方照常发送。

        Returns: (处理后的字节, MIME)。未处理时 MIME 返回空串。
        """
        try:
            import io as _io
            import math as _math
            from PIL import Image as _PILImage, ImageOps as _PILImageOps
        except Exception:
            return data, ""
        try:
            return _shrink_bytes_impl(
                data, max_bytes, max_pixels, _io, _math, _PILImage, _PILImageOps
            )
        except Exception as exc:
            logger.warning(
                f"[agnes_image_gen] 参考图压缩失败（{type(exc).__name__}），保留原图"
            )
            return data, ""

    async def _prepare_reference_bytes(
        self, data: bytes, mime: str
    ) -> tuple[bytes, str]:
        """参考图预处理：超限才降采样，且放到线程池执行

        Agnes 官方文档未给出参考图的固定体积上限（413 的成因包含
        "base64 image is too large / uploaded file exceeds the limit"），
        因此这里用**可配置的保守阈值**提前规避，而不是等 API 报 413。

        返回 (字节, MIME)；未做处理时 MIME 原样返回。
        """
        if not self.max_reference_bytes and not self.max_reference_pixels:
            return data, mime

        # 体积与像素数都在限内 => 零开销直接放行（不解码）
        over_bytes = bool(self.max_reference_bytes) and len(data) > self.max_reference_bytes
        over_pixels = False
        if self.max_reference_pixels:
            dims = self._peek_image_size(data)
            if dims and dims[0] * dims[1] > self.max_reference_pixels:
                over_pixels = True
        if not over_bytes and not over_pixels:
            return data, mime

        logger.info(
            f"[agnes_image_gen] 参考图超限（{len(data)} bytes, "
            f"{'像素过多' if over_pixels else '体积过大'}），正在压缩…"
        )
        # 关键：解码/重采样是 CPU 密集操作，必须丢线程池，否则阻塞事件循环
        out, out_mime = await asyncio.to_thread(
            self._shrink_reference_sync,
            data,
            self.max_reference_bytes,
            self.max_reference_pixels,
        )
        if out is not data and len(out) < len(data):
            logger.info(
                f"[agnes_image_gen] 参考图已压缩: {len(data)} -> {len(out)} bytes "
                f"({out_mime})"
            )
            return out, out_mime
        return data, mime

    @staticmethod
    def _peek_image_size(data: bytes) -> Optional[tuple[int, int]]:
        """只读图片头部拿尺寸，不完整解码（失败返回 None）"""
        try:
            import io as _io
            from PIL import Image as _PILImage
            with _PILImage.open(_io.BytesIO(data)) as im:
                return im.size
        except Exception:
            return None

    @staticmethod
    def _gif_to_png_sync(data: bytes) -> Optional[bytes]:
        """把 GIF 第一帧转成 PNG（同步实现，只在线程池调用）

        Agnes 服务端明确拒绝 GIF（400 "GIF image is not supported"），
        而 QQ 表情/动图很常见。作为参考图只需要静态一帧，转 PNG 最稳。
        """
        try:
            import io as _io
            from PIL import Image as _PILImage

            with _PILImage.open(_io.BytesIO(data)) as im:
                im.seek(0)
                frame = im.convert("RGBA")
                try:
                    buf = _io.BytesIO()
                    frame.save(buf, "PNG", optimize=True)
                    return buf.getvalue()
                finally:
                    frame.close()
        except Exception as exc:
            logger.warning(
                f"[agnes_image_gen] GIF 参考图转 PNG 失败（{type(exc).__name__}）"
            )
            return None

    async def _normalize_reference_bytes(
        self, data: bytes, mime: str
    ) -> tuple[Optional[bytes], str]:
        """参考图格式/体积归一化：GIF→PNG，再按体积/像素预算降采样

        Returns: (处理后的字节, MIME)；失败返回 (None, "")。
        """
        if mime == "image/gif":
            converted = await asyncio.to_thread(self._gif_to_png_sync, data)
            if converted is None:
                return None, ""
            data, mime = converted, "image/png"
        return await self._prepare_reference_bytes(data, mime)

    async def _fetch_reference_url(self, url: str) -> Optional[str]:
        """把 http(s) 参考图下载后转成 data URL（失败时返回 None，由调用方回退）

        这样做的原因：
        - 部分 CDN 链接会过期/需要 Referer，服务端拉取会 400
          （"media URL could not be downloaded"）；
        - 下载到本地后，体积/像素预算和 GIF 归一化才能真正生效。
        安全：只允许 http(s)，并拒绝解析到内网/环回地址的主机（防 SSRF）。
        """
        try:
            from urllib.parse import urlparse
            import ipaddress
            import socket

            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                return None
            host = parsed.hostname
            # 解析一次所有地址；任何一个落在内网/环回就直接放弃本地拉取
            infos = await asyncio.to_thread(socket.getaddrinfo, host, None)
            for info in infos:
                try:
                    ip = ipaddress.ip_address(info[4][0])
                except ValueError:
                    continue
                if not ip.is_global:
                    logger.warning(
                        f"[agnes_image_gen] 参考图 URL 指向非公网地址，跳过本地下载: {host}"
                    )
                    return None

            cap = self.max_reference_bytes or 20 * 1024 * 1024
            timeout = aiohttp.ClientTimeout(total=30)
            kwargs: dict = {"timeout": timeout}
            if self.proxy:
                kwargs["proxy"] = self.proxy
            async with aiohttp.ClientSession() as session:
                async with session.get(url, allow_redirects=False, **kwargs) as resp:
                    if resp.status != 200:
                        # 不跟随 3xx：避免公网 URL 跳转到内网（SSRF）。
                        # 3xx/非 200 一律回退给服务端拉取原 URL。
                        logger.warning(
                            f"[agnes_image_gen] 参考图 URL 下载失败 HTTP {resp.status}: {url[:120]}"
                        )
                        return None
                    chunks: List[bytes] = []
                    size = 0
                    async for chunk in resp.content.iter_chunked(1024 * 1024):
                        size += len(chunk)
                        if size > cap:
                            logger.warning(
                                f"[agnes_image_gen] 参考图 URL 超过 {cap} 字节，回退给服务端拉取"
                            )
                            return None
                        chunks.append(chunk)
                    raw = b"".join(chunks)

            mime = self._sniff_image_mime(raw)
            if not mime:
                logger.warning(
                    f"[agnes_image_gen] 参考图 URL 不是可识别的图片: {url[:120]}"
                )
                return None
            out, out_mime = await self._normalize_reference_bytes(raw, mime)
            if out is None:
                return None
            b64 = await asyncio.to_thread(
                lambda d: base64.b64encode(d).decode("ascii"), out
            )
            return f"data:{out_mime};base64,{b64}"
        except Exception as exc:
            logger.debug(
                f"[agnes_image_gen] 参考图 URL 预下载失败（{type(exc).__name__}），回退给服务端: {url[:120]}"
            )
            return None

    async def _resolve_reference_image(self, reference: str) -> Optional[str]:
        """解析参考图片来源，支持 URL、data URL 和本地文件路径

        - http(s)：优先下载后转 data URL（失败回退原 URL，让服务端再试一次）
        - data:image/...：解码后统一走格式/体积归一化（避免绕过体积上限）
        - 本地路径：多候选解析 → 魔数识别 → GIF 转 PNG → 超限降采样 → base64

        Returns:
            可用的 URL 字符串（http(s) 或 data URL），解析失败返回 None
        """
        if not reference:
            return None

        # 已经是 data URL：解码后归一化（GIF 转 PNG、超限压缩），避免大图绕过预算
        if reference.startswith("data:"):
            try:
                header, b64_data = reference.split(",", 1)
                if ";base64" not in header:
                    return None
                # 去掉换行/空白（粘贴的 data URL 常见）
                raw = base64.b64decode("".join(b64_data.split()), validate=True)
            except Exception:
                logger.warning("[agnes_image_gen] 参考图 data URL 解析失败")
                return None
            header_mime = (
                header[5:].split(";")[0].strip().lower()
                if header.startswith("data:")
                else ""
            )
            mime = self._sniff_image_mime(raw) or header_mime
            if not mime:
                return None
            out, out_mime = await self._normalize_reference_bytes(raw, mime)
            if out is None:
                return None
            # 未做任何处理且 header MIME 也一致时直接复用原字符串，省一次 base64 编码
            if out is raw and out_mime == mime and header_mime == mime:
                return reference
            b64 = await asyncio.to_thread(
                lambda d: base64.b64encode(d).decode("ascii"), out
            )
            return f"data:{out_mime};base64,{b64}"

        # http(s)：优先本地下载（防过期/防盗链导致的 400），失败回退原 URL
        if reference.startswith(("http://", "https://")):
            fetched = await self._fetch_reference_url(reference)
            return fetched or reference

        # 本地文件路径：多候选解析
        try:
            ref_path = self._resolve_local_reference_path(reference)
            if ref_path is None:
                logger.warning(
                    f"[agnes_image_gen] 参考图文件不存在: {reference}"
                )
                return None

            # 读取并转换为 base64 data URL
            # 读盘 + base64 编码都是同步阻塞操作：20MB 图会让事件循环停摆约 100ms，
            # 统一丢线程池执行（小文件同样走这里，开销可忽略）
            # 读前先看文件大小，避免超大文件先整个读进内存再检查
            try:
                file_stat = await asyncio.to_thread(ref_path.stat)
            except OSError:
                file_stat = None
            if file_stat is not None and file_stat.st_size > _MAX_REFERENCE_FILE_BYTES:
                logger.warning(
                    f"[agnes_image_gen] 参考图文件过大（{file_stat.st_size} bytes > "
                    f"{_MAX_REFERENCE_FILE_BYTES}），已拒绝: {ref_path}"
                )
                return None
            img_data = await asyncio.to_thread(ref_path.read_bytes)
            # MIME 以魔数为准，扩展名只作兜底（模型常把 png 存成 .jpg）
            mime = self._sniff_image_mime(img_data)
            if not mime:
                suffix = ref_path.suffix.lower().lstrip(".")
                mime = {
                    "png": "image/png",
                    "jpg": "image/jpeg",
                    "jpeg": "image/jpeg",
                    "webp": "image/webp",
                    "bmp": "image/bmp",
                }.get(suffix, "")
            if not mime:
                logger.warning(
                    f"[agnes_image_gen] 参考图格式无法识别: {ref_path}"
                )
                return None
            # 参考图预处理（GIF→PNG、体积/像素超限才动，且一律丢线程池）
            img_data, mime = await self._normalize_reference_bytes(img_data, mime)
            if img_data is None:
                return None
            # base64 编码同样是 CPU 操作（20MB 约 72ms），放线程池
            b64 = await asyncio.to_thread(
                lambda d: base64.b64encode(d).decode("ascii"), img_data
            )
            data_url = f"data:{mime};base64,{b64}"
            logger.info(
                f"[agnes_image_gen] 本地参考图已转换: {ref_path} "
                f"({len(img_data)} bytes, {mime})"
            )
            return data_url
        except Exception as e:
            logger.error(f"[agnes_image_gen] 参考图解析失败: {e}")
            return None

    # ── 图片下载 ─────────────────────────────────────────────────

    async def _download_image(self, url: str, filename: str) -> tuple[Optional[str], str]:
        """下载单张图片到本地存储目录

        Returns:
            (本地绝对路径, 错误信息)。成功时错误信息为空字符串
        """
        timeout = aiohttp.ClientTimeout(total=60)
        kwargs: dict = {"timeout": timeout}
        if self.proxy:
            kwargs["proxy"] = self.proxy

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, **kwargs) as resp:
                    if resp.status != 200:
                        err = f"下载失败 HTTP {resp.status}: {url[:100]}"
                        logger.error(f"[agnes_image_gen] {err}")
                        return None, err

                    content_length = resp.content_length
                    if content_length is not None and content_length > _MAX_DOWNLOAD_BYTES:
                        err = f"下载文件过大（{content_length} bytes > {_MAX_DOWNLOAD_BYTES}）: {url[:100]}"
                        logger.error(f"[agnes_image_gen] {err}")
                        return None, err
                    chunks: List[bytes] = []
                    size = 0
                    async for chunk in resp.content.iter_chunked(1024 * 1024):
                        size += len(chunk)
                        if size > _MAX_DOWNLOAD_BYTES:
                            err = f"下载文件过大（超过 {_MAX_DOWNLOAD_BYTES} bytes）: {url[:100]}"
                            logger.error(f"[agnes_image_gen] {err}")
                            return None, err
                        chunks.append(chunk)
                    data = b"".join(chunks)
                    local_path = self._storage_dir / filename
                    # 让文件名与真实内容一致：官方 QQ 适配器会把文件名作为
                    # file_name 上报给平台，扩展名与内容不符可能被拒或误判格式。
                    # 同时把缓存清理的 glob（agnes_*.png）放宽为匹配任意图片扩展名。
                    real_ext = self._ext_for_mime(self._sniff_image_mime(data))
                    if real_ext and local_path.suffix.lower() != real_ext:
                        local_path = local_path.with_suffix(real_ext)
                    # 磁盘写入是同步阻塞操作，大图（20MB）会让事件循环停摆
                    # 数十毫秒，必须丢线程池
                    await asyncio.to_thread(local_path.write_bytes, data)
                    return str(local_path.absolute()), ""
        except asyncio.TimeoutError:
            err = f"下载超时: {url[:100]}"
            logger.error(f"[agnes_image_gen] {err}")
            return None, err
        except Exception as e:
            err = f"下载异常: {e} ({url[:100]})"
            logger.error(f"[agnes_image_gen] {err}")
            return None, err

    # ── Session ID 构造 ──────────────────────────────────────────

    @staticmethod
    def _is_subagent_event(event) -> bool:
        """官方子代理事件（SubAgentEvent 带 agent_session 字段）"""
        return event is not None and getattr(event, "agent_session", None) is not None

    @staticmethod
    def _get_sid(event) -> str:
        """从批量事件中提取 session_id

        格式: {adapter_name}:{session_type}:{target_id}
        例: qq:gm:123456789 或 qq:dm:987654321
        """
        if event is None:
            return ""
        try:
            sid = getattr(event, "sid", "")
        except Exception:
            sid = ""
        if sid:
            return str(sid)

        adapter_obj = getattr(event, "adapter", None)
        adapter = getattr(adapter_obj, "name", None) or "qq"

        messages = getattr(event, "messages", None) or []
        if messages:
            last_msg = messages[-1]
            group = getattr(last_msg, "group", None)
            if group:
                return f"{adapter}:gm:{getattr(group, 'group_id', '0')}"
            sender = getattr(last_msg, "sender", None)
            sender_id = getattr(sender, "user_id", "0") if sender else "0"
            return f"{adapter}:dm:{sender_id}"

        return f"{adapter}:dm:0"

    @staticmethod
    def _snapshot_event(event: KiraMessageBatchEvent) -> KiraMessageBatchEvent:
        """为后台任务做事件快照

        异步模式下生成/下载耗时数十秒，原批次事件可能早已走完生命周期；
        这里只复制发送所需的字段（adapter/session/self_id/最后一条消息），
        既保证后台发送可用，又不长期持有整个事件对象及其消息列表。
        """
        try:
            import copy as _copy
            snap = _copy.copy(event)          # 浅拷贝：保留 adapter/session 等引用
            snap.messages = list(event.messages)[-1:] if event.messages else []
            return snap
        except Exception:
            logger.debug("[agnes_image_gen] 事件快照失败，回退使用原事件")
            return event

    # ── 后台任务通知 ────────────────────────────────────────────

    async def _publish_notice(self, sid: str, text: str) -> None:
        """publish_notice：构造合成事件进主线路，LLM 接话完成回复（消息合并进会话）。

        用于后台生成任务完成后，让 LLM 补一句"图片已生成"并自然合并消息。
        """
        try:
            await self.ctx.publish_notice(sid, MessageChain([Text(text)]), is_mentioned=True)
        except Exception:
            logger.exception("[agnes_image_gen] publish_notice failed")

    # ── 消息发送 ─────────────────────────────────────────────────

    async def _send_image_directly(
        self, event: KiraMessageBatchEvent, local_path: str
    ) -> tuple[bool, str]:
        """通过 MessageChain 直接发送单张图片，返回 (是否成功, 错误信息)"""
        try:
            sid = self._get_sid(event)
            img = Image(local_path, caption="")
            chain = MessageChain([img])
            result = await self.ctx.send_message_chain(sid, chain)
            if not getattr(result, "ok", False):
                err = getattr(result, "err", "") or "未知错误"
                logger.warning(f"[agnes_image_gen] 直接发送失败: {err}")
                return False, err
            return True, ""
        except Exception as e:
            logger.error(f"[agnes_image_gen] 直接发送失败: {e}")
            return False, str(e)

    async def _send_forward_images(
        self, event: KiraMessageBatchEvent, local_paths: List[str]
    ) -> bool:
        """以合并转发形式发送多张图片（仅 QQ 平台）

        参考 pixiv_image_searcher 插件的实现模式。
        非 QQ 平台或不支持时返回 False，调用方应回退到直接发送。
        """
        # 平台筛选：合并转发仅 QQ 支持（event.adapter 可能为 None）
        adapter_info = getattr(event, "adapter", None)
        if getattr(adapter_info, "platform", None) != "QQ":
            logger.debug("[agnes_image_gen] 非 QQ 平台，跳过合并转发")
            return False

        sid = self._get_sid(event)
        try:
            parts = sid.split(":")
            if len(parts) < 3:
                return False
            adapter_name = parts[0]
            session_type = parts[1]
            target_id = parts[2]
        except (ValueError, IndexError):
            return False

        if session_type not in ("gm", "dm"):
            return False

        # 获取 QQ 客户端
        try:
            adapter_inst = self.ctx.adapter_mgr.get_adapter(adapter_name)
            if not adapter_inst:
                logger.error(f"[agnes_image_gen] 未找到适配器: {adapter_name}")
                return False
            client = adapter_inst.get_client()
            if not client:
                logger.error(f"[agnes_image_gen] 适配器 {adapter_name} 无可用客户端")
                return False
        except Exception as e:
            logger.error(f"[agnes_image_gen] 获取适配器失败: {e}")
            return False

        # 获取机器人信息
        adapter_config = getattr(adapter_inst, "config", None) or {}
        bot_nick = (
            adapter_config.get("nickname", "")
            or adapter_config.get("bot_name", "")
            or "Kira"
        )

        self_id = ""
        messages = getattr(event, "messages", None) or []
        if messages:
            last_msg = messages[-1]
            last_self_id = getattr(last_msg, "self_id", "")
            if last_self_id:
                self_id = str(last_self_id)
        if not self_id:
            try:
                self_id = str(getattr(event, "self_id", "") or "")
            except Exception:
                self_id = ""
        if not self_id:
            # 子代理事件可能没有 bot 信息，用适配器配置的机器人 QQ 兜底
            self_id = str(adapter_config.get("bot_pid", "") or "")

        # 构造合并转发节点
        nodes = []
        for path in local_paths:
            abs_path = os.path.abspath(path)
            nodes.append({
                "type": "node",
                "data": {
                    "name": bot_nick,
                    "uin": self_id,
                    "content": [
                        {"type": "image", "data": {"file": abs_path}}
                    ],
                },
            })

        # 发送合并转发消息
        try:
            fwd_timeout = float(getattr(self, "forward_timeout", 0) or 0)
            kw = {"timeout": fwd_timeout} if fwd_timeout > 0 and _supports_timeout(
                client.send_action) else {}
            params = {"group_id": int(target_id)} if session_type == "gm" else {"user_id": int(target_id)}
            params["messages"] = nodes
            resp = await client.send_action("send_forward_msg", params, **kw)
            # NapCat 等 OneBot 实现失败时返回 {"status": "failed"} 而不是抛异常
            if not isinstance(resp, dict) or resp.get("status") != "ok":
                logger.error(
                    f"[agnes_image_gen] 合并转发返回失败: {str(resp)[:200]}"
                )
                return False
            logger.info(
                f"[agnes_image_gen] 合并转发成功 ({len(local_paths)} 张) -> {sid}"
            )
            return True
        except Exception as e:
            logger.error(f"[agnes_image_gen] 合并转发失败: {e}")
            return False

    # ── 下载 + 发送（统一入口）──────────────────────────────────

    async def _download_and_send_locked(
        self, sid: str, event: KiraMessageBatchEvent, image_urls: List[str]
    ) -> tuple[List[str], List[str], List[str], str]:
        """并发下载 + 串行发送

        下载是纯 I/O，各任务并行进行（互不阻塞，吞吐最高）；
        只有"发送"这一步按会话持锁，保证同一会话的消息顺序与合并转发完整性。

        Returns:
            (下载成功的本地路径, 发送成功的路径, 错误列表, 实际发送方式)
        """
        local_paths, errors = await self._download_all(image_urls)
        if not local_paths:
            return [], [], errors, ""

        inflight = getattr(self, "_inflight_paths", None)
        if inflight is None:
            inflight = set()
            self._inflight_paths = inflight
        inflight.update(local_paths)
        try:
            async with self._send_lock_ctx(sid):
                try:
                    sent_paths, send_errors, send_mode = await self._send_paths(
                        event, local_paths
                    )
                except Exception as e:
                    logger.exception("[agnes_image_gen] 发送过程异常")
                    sent_paths, send_errors, send_mode = [], [f"发送异常: {e}"], ""
        finally:
            inflight.difference_update(local_paths)

        errors.extend(send_errors)

        # 不保留则删除本地文件：全部下载都发送成功才删，有失败则保留以便重试
        if not self.save_generated and len(sent_paths) == len(local_paths):
            await self._delete_files(local_paths)

        # 运行期缓存清理（旧实现只在启动时清理一次，长期运行会无限增长）
        self._schedule_cache_cleanup()

        return local_paths, sent_paths, errors, send_mode

    async def _download_all(self, image_urls: List[str]) -> tuple[List[str], List[str]]:
        """并发下载所有图片，返回 (成功路径, 错误列表)（保持原顺序）"""
        stamp = int(time.time() * 1000)
        tasks = []
        for i, url in enumerate(image_urls):
            filename = f"agnes_{stamp}_{i}_{uuid.uuid4().hex[:6]}.png"
            tasks.append(self._download_image(url, filename))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        local_paths: List[str] = []
        errors: List[str] = []
        for i, res in enumerate(results):
            if isinstance(res, BaseException):
                errors.append(f"第 {i + 1} 张图片下载失败: {res}")
                logger.warning(f"[agnes_image_gen] 第 {i + 1} 张图片下载异常: {res}")
                continue
            local_path, err = res
            if local_path:
                local_paths.append(local_path)
            else:
                errors.append(err or f"第 {i + 1} 张图片下载失败")
                logger.warning(f"[agnes_image_gen] 第 {i + 1} 张图片下载失败: {err}")
        return local_paths, errors

    async def _send_paths(
        self, event: KiraMessageBatchEvent, local_paths: List[str]
    ) -> tuple[List[str], List[str], str]:
        """按配置发送已下载的图片

        Returns:
            (发送成功的路径列表, 错误列表, 实际发送方式)
        """
        if self.send_as_forward and len(local_paths) > 1:
            ok = await self._send_forward_images(event, local_paths)
            if ok:
                return list(local_paths), [], "合并转发"
            logger.info("[agnes_image_gen] 合并转发失败，回退到逐张直接发送")

        sent_paths: List[str] = []
        errors: List[str] = []
        for path in local_paths:
            ok, err = await self._send_image_directly(event, path)
            if ok:
                sent_paths.append(path)
            else:
                errors.append(f"直接发送失败: {path}（{err}）")
        return sent_paths, errors, "直接发送"

    # ── LLM 工具 ─────────────────────────────────────────────────

    @staticmethod
    def _paths_block(paths: List[str]) -> str:
        return "\n".join(f"  - {p}" for p in paths)

    @staticmethod
    def _join_errors(errors: List[str], default: str = "未知错误") -> str:
        text = "；".join(str(e) for e in errors if e)
        return text or default

    @register.tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        params=TOOL_PARAMS,
    )
    async def agnes_image_gen(
        self,
        event: Optional[KiraMessageBatchEvent] = None,
        prompt: str = "",
        size: Optional[str] = None,
        ratio: Optional[str] = None,
        custom_size: Optional[str] = None,
        count: int = 1,
        reference_images: Optional[List[str]] = None,
        send: Optional[bool] = None,
    ) -> str:
        """Agnes AI 图片生成工具

        由 LLM 通过 function calling 自动调用。
        send=true（默认）：生成 → 下载 → 发送 → 返回结果提示给 LLM。
        send=false：只生成并保存到本地，不发送；同步返回路径（主会话异步模式下完成通知）。
        """
        # 配置校验
        if not self.api_key:
            return (
                "错误：Agnes AI API Key 未配置。"
                "请管理员在 KiraAI WebUI 的插件设置中填写 API Key。"
            )

        if not isinstance(prompt, str) or not prompt.strip():
            return "错误：prompt 不能为空，请填写完整的生图提示词。"

        # 参数校验：未传或非法时回退到插件配置的默认值
        raw_size = size
        if size is None or size not in SIZE_OPTIONS:
            size = self.default_size
        if ratio is None or ratio not in RATIO_OPTIONS:
            ratio = self.default_ratio
        count = max(1, min(self.max_count, _safe_int(count, 1)))

        # 自定义精确尺寸：LLM 传了合法值优先用；size 传了 WxH 也兼容；
        # 否则用插件配置的宽高；都没有则用档位
        custom_size = (
            custom_size.strip().lower() if isinstance(custom_size, str) else ""
        )
        if not custom_size and isinstance(raw_size, str):
            maybe_size = raw_size.strip().lower()
            if re.fullmatch(r"\d{2,5}x\d{2,5}", maybe_size):
                custom_size = maybe_size
        if not re.fullmatch(r"\d{2,5}x\d{2,5}", custom_size):
            custom_size = self.custom_size

        # 是否发送 / 是否异步
        is_subagent = self._is_subagent_event(event)
        if event is None:
            send_enabled = False
        else:
            send_enabled = _parse_bool(send, not is_subagent)
        # 主会话 send=false 跟随 async_generate；子代理 send=false 一律同步；无会话同步
        async_mode = (
            bool(self.async_generate)
            and event is not None
            and not (is_subagent and not send_enabled)
        )

        # 收集参考图：reference_images 的顺序就是最终顺序（不重排、不去重）
        if isinstance(reference_images, str):
            # 防御：个别模型会把数组序列化成 JSON 字符串
            text = reference_images.strip()
            if text.startswith("[") and text.endswith("]"):
                try:
                    parsed = json.loads(text)
                    reference_images = parsed if isinstance(parsed, list) else [text]
                except Exception:
                    reference_images = [text]
            else:
                reference_images = [text]
        raw_refs: List[str] = []
        has_selfie = False
        for item in (reference_images or []):
            item = str(item).strip()
            if not item:
                continue
            if item.lower() == "selfie":
                has_selfie = True
            raw_refs.append(item)

        # 参考图数量上限：Agnes 服务端硬限制 6 张，超了直接 400
        if len(raw_refs) > MAX_REFERENCE_IMAGES:
            return (
                f"错误：reference_images 最多支持 {MAX_REFERENCE_IMAGES} 张，当前收到 "
                f"{len(raw_refs)} 张。请减少参考图数量后重试。"
            )

        # 解析 'selfie' 令牌（重复出现时仍按重复传，索引不变）
        if has_selfie:
            selfie_ref = await self._resolve_selfie_reference()
            if not selfie_ref:
                return (
                    "错误：reference_images 里用了 'selfie'，但未配置 Bot 形象参考图。"
                    "请在 KiraAI 系统设置（角色形象参考图）或插件设置中配置后重试。"
                )
            raw_refs = [
                selfie_ref if str(r).strip().lower() == "selfie" else r
                for r in raw_refs
            ]

        # 解析每张参考图（URL/本地路径/data URL），失败时带上下标，方便 LLM 修正
        ref_urls: List[str] = []
        for i, ref in enumerate(raw_refs, 1):
            resolved = await self._resolve_reference_image(ref)
            if resolved is None:
                return (
                    f"错误：reference_images[{i}] 解析失败"
                    "（文件不存在、不是有效图片，或格式不支持）："
                    f"{ref}\n"
                    "支持的形式：\n"
                    "- http(s):// 图片 URL\n"
                    "- KiraAI 相对路径（如 data/temp/xxx.jpg 或 temp/xxx.jpg）\n"
                    "- 绝对路径（如 C:/.../data/temp/xxx.jpg）\n"
                    "- data:image/...;base64,...\n"
                    "- 特殊值 'selfie'\n"
                    "GIF 会自动取第一帧转 PNG；如果用户刚发来图片，"
                    "请优先使用消息上下文中记录的 file_path。"
                )
            ref_urls.append(resolved)

        # 参考图总预算：单张不超限，但多张叠加后 base64 仍可能把请求体撑爆
        encoded_total = sum(len(u) for u in ref_urls if u.startswith("data:"))
        if (
            self.max_total_reference_bytes
            and encoded_total > self.max_total_reference_bytes
        ):
            return (
                "错误：参考图总大小 "
                f"{encoded_total / 1048576:.1f}MB（base64）超过上限 "
                f"{self.max_total_reference_bytes / 1048576:.0f}MB。"
                "请减少参考图张数，或让用户发送更小的图片后重试。"
            )

        # prompt 原样发送：不锚定、不追加风格词、不改写
        full_prompt = prompt

        if has_selfie:
            mode_str = "角色形象图生图"
        elif ref_urls:
            mode_str = "图生图"
        else:
            mode_str = "文生图"
        ratio_label = RATIO_LABELS.get(ratio, ratio)

        # 实际请求尺寸：自定义精确尺寸优先，否则用档位（档位才带 ratio）
        req_size = custom_size if custom_size else size
        use_ratio = size in SIZE_TIERS and not custom_size
        if custom_size:
            size_desc = f"{custom_size}（自定义）"
        else:
            size_desc = f"{SIZE_LABELS.get(size, size)}（{ratio_label}）"

        logger.info(
            f"[agnes_image_gen] 开始生成: "
            f"模式={mode_str}, 尺寸={size_desc}, "
            f"数量={count}, 参考图={len(ref_urls)}张, "
            f"send={'true' if send_enabled else 'false'}, "
            f"prompt={full_prompt[:100]}..."
        )

        # ── 同步模式（async_generate=false / 子代理 send=false / 无会话）──
        if not async_mode:
            sid = self._get_sid(event)
            urls, gen_err = await self._generate_images(
                prompt=full_prompt,
                size=req_size,
                ratio=ratio if use_ratio else "1:1",
                count=count,
                reference_image_urls=ref_urls if ref_urls else None,
            )
            if not urls:
                return (
                    "生成失败：Agnes AI API 调用失败（已自动重试 3 次）。\n"
                    f"具体错误：{gen_err}\n"
                    "请把具体错误转述给用户。"
                )

            if not send_enabled:
                local_paths, errors = await self._download_all(urls)
                if not local_paths:
                    return (
                        "生成失败：API 返回了图片链接，但所有图片下载失败。\n"
                        f"具体错误：{self._join_errors(errors)}\n"
                        "请把具体错误转述给用户。"
                    )
                self._schedule_cache_cleanup()
                paths_str = self._paths_block(local_paths)
                n = len(local_paths)
                partial = bool(errors) or bool(gen_err)
                n_label = f"{n}/{count}" if partial else str(n)
                notes = ""
                if gen_err:
                    notes += f"\n部分生成失败：{gen_err}"
                if errors:
                    notes += f"\n部分失败：{self._join_errors(errors)}"
                return (
                    f"已生成并保存 {n_label} 张图片（未发送到聊天）。\n"
                    "──────────────────────\n"
                    f"模式：{mode_str}  尺寸：{size_desc}\n"
                    "──────────────────────\n"
                    f"生成的文件：\n{paths_str}{notes}"
                )

            local_paths, sent_paths, errors, send_mode = (
                await self._download_and_send_locked(sid, event, urls)
            )
            if not local_paths:
                return (
                    "生成失败：API 返回了图片链接，但所有图片下载或发送均失败。\n"
                    f"具体错误：{self._join_errors(errors)}\n"
                    "请把具体错误转述给用户。"
                )
            paths_str = self._paths_block(local_paths)
            sent = len(sent_paths)
            downloaded = len(local_paths)
            gen_note = f"\n部分生成失败：{gen_err}" if gen_err else ""
            if sent == 0:
                return (
                    "图片已生成并保存，但发送到聊天失败。\n"
                    "──────────────────────\n"
                    f"模式：{mode_str}  尺寸：{size_desc}\n"
                    "──────────────────────\n"
                    f"具体错误：{self._join_errors(errors)}\n"
                    f"生成的文件：\n{paths_str}{gen_note}\n"
                    "请把具体错误转述给用户。"
                )
            if sent < downloaded:
                return (
                    f"已发送 {sent}/{downloaded} 张图片到当前聊天，部分发送失败。\n"
                    "──────────────────────\n"
                    f"模式：{mode_str}  尺寸：{size_desc}\n"
                    "──────────────────────\n"
                    f"具体错误：{self._join_errors(errors)}\n"
                    f"生成的文件：\n{paths_str}{gen_note}\n"
                    "请把具体错误转述给用户。"
                )
            partial = bool(errors) or bool(gen_err)
            n_label = f"{sent}/{count}" if partial else str(sent)
            notes = ""
            if gen_err:
                notes += f"\n部分生成失败：{gen_err}"
            if errors:
                notes += f"\n部分失败：{self._join_errors(errors)}"
            return (
                f"已成功以「{send_mode}」发送 {n_label} 张图片到当前聊天。\n"
                "──────────────────────\n"
                f"模式：{mode_str}  尺寸：{size_desc}\n"
                "──────────────────────\n"
                "这些图片已由工具直接发送完毕，你无需再次发送，也禁止使用 <file> 标签。\n"
                "请用中文简短告知用户图片已生成即可，不要重复描述图片内容。\n"
                f"生成的文件：\n{paths_str}{notes}"
            )

        # ── 异步模式（主 IM 会话 async_generate=true）────────────────
        # 并发：同一会话允许 max_concurrent_per_session 个任务，全局 max_concurrent_global 个
        sid = self._get_sid(event)
        reject = self._reject_reason(sid)
        if reject:
            return reject

        # 事件快照：后台任务可能在原批次生命周期结束后才发图，
        # 只保留发送所需的字段，避免长期持有整个事件对象
        event_snapshot = self._snapshot_event(event)
        task_id = self._acquire_slot(sid)

        async def _run():
            try:
                # 全局并发闸门：排队等待期间槽位已占用，因此上限判断是准确的
                async with self._global_semaphore:
                    urls, gen_err = await self._generate_images(
                        prompt=full_prompt,
                        size=req_size,
                        ratio=ratio if use_ratio else "1:1",
                        count=count,
                        reference_image_urls=ref_urls if ref_urls else None,
                    )
                    if not urls:
                        await self._publish_notice(
                            sid,
                            "系统通知：图片生成失败（Agnes API 调用失败，已自动重试3次）。\n"
                            f"具体错误：{gen_err}\n"
                            "请把具体错误转述给用户。",
                        )
                        return

                    if not send_enabled:
                        local_paths, errors = await self._download_all(urls)
                        if not local_paths:
                            await self._publish_notice(
                                sid,
                                "系统通知：图片生成成功但下载失败（未发送到聊天）。"
                                f"具体错误：{self._join_errors(errors)}。"
                                "请把具体错误转述给用户。",
                            )
                            return
                        self._schedule_cache_cleanup()
                        paths_str = self._paths_block(local_paths)
                        n = len(local_paths)
                        partial = bool(errors) or bool(gen_err)
                        n_label = f"{n}/{count}" if partial else str(n)
                        notes = ""
                        if gen_err:
                            notes += f"\n部分生成失败：{gen_err}"
                        if errors:
                            notes += f"\n部分失败：{self._join_errors(errors)}"
                        await self._publish_notice(
                            sid,
                            f"系统通知：{mode_str}完成，已生成并保存 {n_label} 张图片"
                            f"（未发送到聊天），尺寸 {size_desc}。"
                            f"请告知用户图片已生成，文件路径：\n{paths_str}{notes}",
                        )
                        return

                    local_paths, sent_paths, errors, send_mode = (
                        await self._download_and_send_locked(sid, event_snapshot, urls)
                    )
                    if not local_paths:
                        await self._publish_notice(
                            sid,
                            "系统通知：图片生成成功但下载/发送失败。"
                            f"具体错误：{self._join_errors(errors)}。"
                            "请把具体错误转述给用户。",
                        )
                        return
                    paths_str = self._paths_block(local_paths)
                    sent = len(sent_paths)
                    downloaded = len(local_paths)
                    gen_note = f"\n部分生成失败：{gen_err}" if gen_err else ""
                    if sent == 0:
                        notice = (
                            f"系统通知：{mode_str}完成，但图片发送到聊天失败。"
                            f"具体错误：{self._join_errors(errors)}。"
                            "请把具体错误转述给用户。"
                            f"生成的文件：\n{paths_str}{gen_note}"
                        )
                    elif sent < downloaded:
                        notice = (
                            f"系统通知：{mode_str}完成，已发送 {sent}/{downloaded} 张图片到聊天，"
                            f"部分发送失败。具体错误：{self._join_errors(errors)}。"
                            "请把具体错误转述给用户。"
                            f"生成的文件：\n{paths_str}{gen_note}"
                        )
                    else:
                        partial = bool(errors) or bool(gen_err)
                        n_label = f"{sent}/{count}" if partial else str(sent)
                        notes = ""
                        if gen_err:
                            notes += f"\n部分生成失败：{gen_err}"
                        if errors:
                            notes += f"\n部分失败：{self._join_errors(errors)}"
                        notice = (
                            f"系统通知：{mode_str}完成，{n_label} 张图片已以「{send_mode}」"
                            f"发送到聊天，尺寸 {size_desc}。"
                            "请用一两句话告知用户图片已生成，不要重复发送、不要使用 <file> 标签。"
                            f"生成的文件：\n{paths_str}{notes}"
                        )
                    await self._publish_notice(sid, notice)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[agnes_image_gen] 后台生成失败")
                try:
                    await self._publish_notice(
                        sid, "系统通知：图片生成失败，请告知用户稍后重试。")
                except Exception:
                    logger.exception("[agnes_image_gen] 失败通知发送失败")
            finally:
                self._release_slot(task_id, sid)

        try:
            task = asyncio.create_task(_run())
        except Exception:
            # 任务创建失败必须归还槽位，否则该会话的并发额度会被永久占用
            self._release_slot(task_id, sid)
            logger.exception("[agnes_image_gen] 创建后台任务失败")
            return "生成失败：无法启动后台任务，请稍后重试。"
        # 兜底释放：任务在**尚未开始执行**时就被取消（例如插件卸载/服务关闭），
        # 协程体根本不会运行，其 finally 也就不会触发 ⇒ 槽位会永久泄漏。
        # 完成回调无论任务如何结束（正常/异常/取消）都会被调用，
        # _release_slot 幂等，因此不会与 _run 内的释放重复扣减。
        task.add_done_callback(
            lambda _t, _tid=task_id, _sid=sid: self._release_slot(_tid, _sid)
        )
        self._gen_tasks[task_id] = task
        busy = self._session_busy(sid)
        if send_enabled:
            return (
                f"✅ 已开始生成图片（{mode_str}，{size_desc}），需要一点时间，"
                f"完成后会自动发送到聊天，请告知用户稍候。"
                f"（本会话在途任务 {busy}/{self.max_concurrent_per_session}）"
            )
        return (
            f"✅ 已开始生成图片（{mode_str}，{size_desc}），需要一点时间，"
            f"完成后会通知（不发送到聊天），请告知用户稍候。"
            f"（本会话在途任务 {busy}/{self.max_concurrent_per_session}）"
        )
