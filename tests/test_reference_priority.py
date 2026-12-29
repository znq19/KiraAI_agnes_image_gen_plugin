"""agnes_image_gen：有序参考图 / prompt 原样 / 动态工具描述 / 无系统提示。

    python3 tests/test_reference_priority.py
"""
import asyncio
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


class _Logger:
    def debug(self, m, *a): pass
    def info(self, m, *a): pass
    def warning(self, m, *a): pass
    def error(self, m, *a): pass
    def exception(self, m, *a): pass


LOGGER = _Logger()


class BasePlugin:
    def __init__(self, ctx=None, cfg=None):
        self.ctx = ctx
        self.cfg = cfg or {}


class _Reg:
    def tool(self, **kw):
        def deco(fn): return fn
        return deco

    def __getattr__(self, _):
        def deco(*a, **kw):
            if a and callable(a[0]): return a[0]
            def inner(fn): return fn
            return inner
        return deco


class _On:
    def __getattr__(self, _):
        def deco(*a, **kw):
            if a and callable(a[0]): return a[0]
            def inner(fn): return fn
            return inner
        return deco


_mod("core")
_mod("core.plugin", BasePlugin=BasePlugin, logger=LOGGER, on=_On(), register=_Reg())
# _refresh_tool_schema 会 import core.plugin.registry
FAKE_COMPONENTS = {}
_mod("core.plugin.registry", _plugin_components=FAKE_COMPONENTS)
_mod("core.chat", MessageChain=lambda els: els)
_mod("core.chat.message_elements", Image=lambda *a, **kw: a, Text=lambda *a, **kw: a)
_mod("core.chat.message_utils", KiraMessageBatchEvent=object)
_mod("core.provider", LLMRequest=object)
_mod("core.utils")
_mod("core.utils.path_utils", get_data_path=lambda: "/tmp/agnes_test_data")

import importlib.util
spec = importlib.util.spec_from_file_location("agnes_main", ROOT / "main.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
Plugin = mod.AgnesImageGenPlugin

FAILS = []


def check(label, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + label + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(label)
    return cond


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def make_plugin(**over):
    cfg = {
        "section_api": {
            "api_key": "sk-test",
            "api_base": "https://api.agnes-ai.cn/v1/images/generations",
            "model": "agnes-image-2.5-flash",
            "timeout": 60,
        },
        "section_generation": {
            "default_size": "2K", "default_ratio": "16:9",
            "max_reference_bytes": 20 * 1024 * 1024,
            "max_reference_pixels": 32_000_000,
            "max_total_reference_bytes": 32 * 1024 * 1024,
        },
        "section_sending": {},
    }
    for k, v in over.items():
        cfg.setdefault(k, {}).update(v)
    return Plugin(None, cfg)


class Ev:
    sid = "qq:gm:1"
    messages = []


SELFIE = "/tmp/selfie.png"
A = "/tmp/user_a.png"
B = "/tmp/user_b.png"


async def case(refs, prompt="a girl", has_persona=True):
    """跑一遍工具，返回 (结果文本, 传给 API 的参考图, 完整 prompt, 调用参数)。"""
    p = make_plugin()
    p.async_generate = False
    captured = {}

    async def fake_selfie():
        return SELFIE if has_persona else None

    async def fake_resolve(ref):
        if ref == "missing.png":
            return None
        return f"resolved:{ref}"

    async def fake_gen(**kw):
        captured.update(kw)
        return ["https://example.com/x.png"], ""

    async def fake_send(sid, event, urls):
        return ["/tmp/x.png"], ["/tmp/x.png"], [], "直接发送"

    p._resolve_selfie_reference = fake_selfie
    p._resolve_reference_image = fake_resolve
    p._generate_images = fake_gen
    p._download_and_send_locked = fake_send
    result = await p.agnes_image_gen(Ev(), prompt=prompt, reference_images=refs)
    return result, captured.get("reference_image_urls") or [], captured.get("prompt", ""), captured


print("═══ 1) 顺序就是最终顺序；不重排、不去重、不追加")
r, refs, prompt, _ = run(case([A, "selfie", B]))
check("A / selfie / B 原样",
      refs == [f"resolved:{A}", f"resolved:{SELFIE}", f"resolved:{B}"], str(refs))
check("没有自动追加", len(refs) == 3, str(refs))
check("成功返回", "已成功" in r, r[:80])

r, refs, prompt, _ = run(case([B, A, "selfie"]))
check("B / A / selfie 原样",
      refs == [f"resolved:{B}", f"resolved:{A}", f"resolved:{SELFIE}"], str(refs))

r, refs, prompt, _ = run(case([A, A]))
check("重复图两张都保留", refs == [f"resolved:{A}", f"resolved:{A}"], str(refs))

r, refs, prompt, _ = run(case('["/tmp/user_a.png","selfie"]'))
check("JSON 字符串数组兼容",
      refs == [f"resolved:{A}", f"resolved:{SELFIE}"], str(refs))

print()
print("═══ 2) prompt 原样发送：不锚定、不追加风格词")
r, refs, prompt, _ = run(case([A, "selfie"], prompt="a girl standing in a cafe"))
check("prompt 原样", prompt == "a girl standing in a cafe", repr(prompt))
check("没有 anchor", "main subject" not in prompt.lower(), prompt)
check("没有风格词", "cel shading" not in prompt.lower(), prompt)

r, refs, prompt, _ = run(case([], prompt="a cat"))
check("无参考图 = 文生图", refs == [], str(refs))
check("无参考图 prompt 原样", prompt == "a cat", repr(prompt))

print()
print("═══ 3) 校验：超过 6 张 / selfie 未配置 / 解析失败")
r, refs, prompt, _ = run(case([A] * 7))
check("超过 6 张报错", "最多支持 6 张" in r, r[:100])

r, refs, prompt, _ = run(case(["selfie"], has_persona=False))
check("selfie 未配置报错", "未配置 Bot 形象参考图" in r, r[:100])

r, refs, prompt, _ = run(case(["missing.png"]))
check("解析失败带下标", "reference_images[1]" in r, r[:120])

print()
print("═══ 4) 动态工具描述：风格开关与配置默认值")
p = make_plugin(section_generation={
    "inject_style_hint": True,
    "default_style": "anime",
    "default_size": "1K",
    "default_ratio": "1:1",
    "custom_width": 1024,
    "custom_height": 768,
    "max_count": 6,
})
desc = p._build_tool_description()
check("风格开关开：包含风格参考", "风格参考" in desc, desc[:100])
check("风格参考标了默认", "默认：动漫" in desc, desc[:200])
check("包含动漫风格词", "cel shading" in desc, desc[:200])
params = p._build_tool_parameters()
check("size 默认跟随配置", params["properties"]["size"]["default"] == "1K",
      str(params["properties"]["size"]))
check("size 描述带当前值", "当前：1K" in params["properties"]["size"]["description"],
      params["properties"]["size"]["description"])
check("ratio 默认跟随配置", params["properties"]["ratio"]["default"] == "1:1",
      str(params["properties"]["ratio"]))
check("custom_size 描述带当前值",
      "1024x768" in params["properties"]["custom_size"]["description"],
      params["properties"]["custom_size"]["description"])
check("count 描述跟随上限", "1~6" in params["properties"]["count"]["description"],
      params["properties"]["count"]["description"])

p2 = make_plugin(section_generation={"inject_style_hint": False})
desc2 = p2._build_tool_description()
check("风格开关关：不包含风格参考", "风格参考" not in desc2, desc2[:100])
check("开关关：不包含风格词", "cel shading" not in desc2, desc2[:100])

print()
print("═══ 5) initialize 前刷新 comp.tools（配置保存后重新注册）")
FAKE_COMPONENTS.clear()
FAKE_COMPONENTS["agnes_image_gen"] = types.SimpleNamespace(
    tools={"agnes_image_gen": {"description": "old", "parameters": {}}}
)
p3 = make_plugin(section_generation={
    "inject_style_hint": True, "default_style": "watercolor",
    "default_size": "3K", "default_ratio": "4:3", "max_count": 2,
})
p3._refresh_tool_schema()
meta = FAKE_COMPONENTS["agnes_image_gen"].tools["agnes_image_gen"]
check("description 已更新", "风格参考" in meta["description"], meta["description"][:80])
check("参数默认值已更新", meta["parameters"]["properties"]["size"]["default"] == "3K",
      str(meta["parameters"]["properties"]["size"]))
check("风格默认标记已更新", "默认：水彩" in meta["description"], meta["description"][:200])

# 完整 initialize() 也应在注册前更新 comp.tools
FAKE_COMPONENTS.clear()
FAKE_COMPONENTS["agnes_image_gen"] = types.SimpleNamespace(
    tools={"agnes_image_gen": {"description": "old", "parameters": {}}}
)
p5 = make_plugin(section_generation={
    "inject_style_hint": False, "default_size": "4K", "default_ratio": "9:16",
})
run(p5.initialize())
meta2 = FAKE_COMPONENTS["agnes_image_gen"].tools["agnes_image_gen"]
check("initialize 后 description 已更新（风格关）",
      "风格参考" not in meta2["description"], meta2["description"][:80])
check("initialize 后 size 默认 4K",
      meta2["parameters"]["properties"]["size"]["default"] == "4K",
      str(meta2["parameters"]["properties"]["size"]))

print()
print("═══ 6) 工具结果：只删风格，路径等信息保留")
r, _, _, _ = run(case([A]))
check("成功消息没有风格段", "风格：" not in r, r)
check("成功消息仍有模式/尺寸", "模式：" in r and "尺寸：" in r, r)
check("成功消息仍有文件路径", "/tmp/x.png" in r, r)
check("成功消息仍有禁止重发提示", "不要重复描述图片内容" in r, r)

print()
print("═══ 7) 多张生成：n 必须为 1，count 由插件串行补足")
p = make_plugin()
calls = []


async def fake_call(**kw):
    calls.append(kw)
    return [f"https://example.com/{len(calls)}.png"], ""


p._call_agnes_api = fake_call
urls, err = run(p._generate_images("a girl", "1K", "1:1", 3))
check("3 张 → 3 次请求", len(calls) == 3, str(len(calls)))
check("每次 n=1", all(c.get("n") == 1 for c in calls), str([c.get("n") for c in calls]))
check("收集 3 个 URL", len(urls or []) == 3, str(urls))

calls.clear()


async def partial_call(**kw):
    calls.append(kw)
    if len(calls) == 2:
        return None, "boom"
    return [f"https://example.com/{len(calls)}.png"], ""


p._call_agnes_api = partial_call
urls, err = run(p._generate_images("a girl", "1K", "1:1", 3))
check("部分失败保留已成功图片", len(urls or []) == 1, str(urls))
check("部分失败返回原因", "第 2/3 张失败" in err, err)

print()
print("═══ 8) GIF → PNG（Agnes 拒绝 GIF）")
try:
    from PIL import Image as PILImage
    import io

    frames = [PILImage.new("RGB", (32, 32), (255, 0, 0)),
              PILImage.new("RGB", (32, 32), (0, 0, 255))]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:], duration=100)
    png = Plugin._gif_to_png_sync(buf.getvalue())
    check("GIF 转出 PNG 魔数", bool(png) and png[:8] == b"\x89PNG\r\n\x1a\n")
except Exception as exc:  # pragma: no cover
    check("GIF 转换", False, repr(exc))

print()
print("═══ 9) 错误提示与 CN 地址纠正")
msg400 = Plugin._format_api_error(400, '{"error":{"message":"n 必须为 1"}}')
check("400 只保留服务端 detail", msg400 == "HTTP 400：n 必须为 1", msg400)
check("400 不再加推测性提示", "常见" not in msg400 and "GIF" not in msg400, msg400)
msg401 = Plugin._format_api_error(401, '{"error":{"message":"Invalid token"}}')
check("401 不加括号提示", msg401 == "HTTP 401：Invalid token", msg401)

p4 = Plugin(None, {
    "section_api": {"api_key": "sk", "api_base": "https://platform.agnes-ai.cn/v1/images/generations"},
    "section_generation": {}, "section_sending": {},
})
check("platform.agnes-ai.cn → api.agnes-ai.cn",
      p4.api_base == "https://api.agnes-ai.cn/v1/images/generations", p4.api_base)

print()
if FAILS:
    print(f"✗ 失败 {len(FAILS)} 项: {FAILS}")
    sys.exit(1)
print("✓ 全部通过")
