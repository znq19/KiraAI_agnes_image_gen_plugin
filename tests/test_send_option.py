"""agnes_image_gen：send 参数（只生成不发送）+ 同步/异步分支 + 健壮性回归。

    python3 tests/test_send_option.py
"""
import asyncio
import base64
import pathlib
import shutil
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parent.parent
TMP_DATA = Path(tempfile.mkdtemp(prefix="agnes_send_test_"))
(TMP_DATA / "files" / "agnes").mkdir(parents=True, exist_ok=True)


def _mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


class _Logger:
    def debug(self, *a): pass
    def info(self, *a): pass
    def warning(self, *a): pass
    def error(self, *a): pass
    def exception(self, *a): pass


class BasePlugin:
    def __init__(self, ctx=None, cfg=None):
        self.ctx = ctx
        self.cfg = cfg or {}


class _Reg:
    def tool(self, **kw):
        def deco(fn):
            return fn
        return deco

    def __getattr__(self, _):
        def deco(*a, **kw):
            if a and callable(a[0]):
                return a[0]
            def inner(fn):
                return fn
            return inner
        return deco


class _On:
    def __getattr__(self, _):
        def deco(*a, **kw):
            if a and callable(a[0]):
                return a[0]
            def inner(fn):
                return fn
            return inner
        return deco


_mod("core")
_mod("core.plugin", BasePlugin=BasePlugin, logger=_Logger(), on=_On(), register=_Reg())
_mod("core.plugin.registry", _plugin_components={})
_mod("core.chat", MessageChain=lambda els: list(els))
_mod("core.chat.message_elements", Image=lambda *a, **kw: ("image", a, kw), Text=lambda *a, **kw: ("text", a))
_mod("core.chat.message_utils", KiraMessageBatchEvent=object)
_mod("core.provider", LLMRequest=object)
_mod("core.utils")
_mod("core.utils.path_utils", get_data_path=lambda: str(TMP_DATA))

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


class FakeCtx:
    def __init__(self):
        self.sent = []
        self.notices = []
        self.send_ok = True
        self.adapter_mgr = SimpleNamespace(get_adapter=lambda name: None)

    async def send_message_chain(self, sid, chain):
        self.sent.append((sid, chain))
        return SimpleNamespace(ok=self.send_ok, err="" if self.send_ok else "mock send failure")

    async def publish_notice(self, sid, chain, is_mentioned=True):
        self.notices.append((sid, chain, is_mentioned))


class FakeEvent:
    def __init__(self, sid="qq:gm:1", adapter=True, subagent=False):
        self.sid = sid
        self.session = SimpleNamespace(sid=sid, internal_id="sess1", session_title="子代理任务")
        self.adapter = SimpleNamespace(platform="QQ", name="qq") if adapter else None
        self.messages = []
        self.self_id = "10001"
        if subagent:
            self.agent_session = SimpleNamespace(sid="subagent:dm:abc", internal_id="sub1")


def make_plugin(ctx=None, async_generate=True, **cfg_over):
    cfg = {
        "section_api": {
            "api_key": "sk-test",
            "api_base": "https://api.agnes-ai.cn/v1/images/generations",
            "model": "agnes-image-2.5-flash",
            "timeout": 60,
        },
        "section_generation": {
            "default_size": "2K",
            "default_ratio": "16:9",
            "max_reference_bytes": 20 * 1024 * 1024,
            "max_reference_pixels": 32_000_000,
            "max_total_reference_bytes": 32 * 1024 * 1024,
        },
        "section_sending": {},
    }
    for k, v in cfg_over.items():
        cfg.setdefault(k, {}).update(v)
    p = Plugin(ctx or FakeCtx(), cfg)
    p.async_generate = async_generate
    p._storage_dir = TMP_DATA / "files" / "agnes"
    p._storage_dir.mkdir(parents=True, exist_ok=True)
    p.max_cache_files = 100
    p.save_generated = True
    p.send_as_forward = False
    p._cleanup_calls = 0

    async def fake_cleanup(*a, **kw):
        p._cleanup_calls += 1

    p._cleanup_cache = fake_cleanup
    return p


def stub_pipeline(p, urls=None, paths=None, gen_err="", dl_errors=None):
    urls = list(urls if urls is not None else ["https://example.com/x.png"])
    paths = list(paths if paths is not None else [str(TMP_DATA / "files" / "agnes" / "agnes_fake.png")])
    dl_errors = list(dl_errors or [])
    for path in paths:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"fake")
    captured = {}

    async def fake_gen(**kw):
        captured.update(kw)
        return urls, gen_err

    async def fake_dl(image_urls):
        return paths, dl_errors

    p._generate_images = fake_gen
    p._download_all = fake_dl
    return captured


async def call_and_wait(p, event, **kwargs):
    result = await p.agnes_image_gen(event, **kwargs)
    tasks = [t for t in list(p._gen_tasks.values()) if t is not None]
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)
    return result


# ─── 1) 主会话 send=false 异步 ───────────────────────────────────
print("═══ 1) 主会话 send=false + 异步：后台生成、不发送、通知路径、保留文件")
p = make_plugin(async_generate=True)
ctx = p.ctx
p.save_generated = False
path = str(TMP_DATA / "files" / "agnes" / "agnes_async_false.png")
stub_pipeline(p, paths=[path])

r = run(call_and_wait(p, FakeEvent(), prompt="cat", send=False))
check("开始返回 R8", "已开始生成图片" in r and "不发送到聊天" in r, r)
check("未发送图片", len(ctx.sent) == 0, str(len(ctx.sent)))
check("有完成通知", len(ctx.notices) == 1, str(len(ctx.notices)))
notice_text = ctx.notices[0][1][0][1][0] if ctx.notices else ""
check("通知为 R12", "已生成并保存 1 张图片（未发送到聊天）" in notice_text and path in notice_text, notice_text)
check("通知目标 sid", bool(ctx.notices) and ctx.notices[0][0] == "qq:gm:1")
check("send=false 保留文件（即使 save_generated=false）", Path(path).exists())
check("触发缓存清理", p._cleanup_calls >= 1, str(p._cleanup_calls))

# ─── 2) 主会话 send=false 同步 ───────────────────────────────────
print()
print("═══ 2) 主会话 send=false + 同步：直接返回路径")
p = make_plugin(async_generate=False)
ctx = p.ctx
path = str(TMP_DATA / "files" / "agnes" / "agnes_sync_false.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(), prompt="cat", send=False))
check("返回 R4", "已生成并保存 1 张图片（未发送到聊天）" in r and path in r, r)
check("未发送", len(ctx.sent) == 0)
check("未通知", len(ctx.notices) == 0)

# ─── 3) 子代理 send=false 默认：一律同步 ─────────────────────────
print()
print("═══ 3) 子代理 send=false（默认）：即使 async_generate=true 也同步")
p = make_plugin(async_generate=True)
ctx = p.ctx
path = str(TMP_DATA / "files" / "agnes" / "agnes_sub_false.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(subagent=True), prompt="cat"))
check("同步返回 R4（无开始提示）", "已生成并保存" in r and "已开始生成" not in r, r)
check("子代理路径在工具结果里", path in r, r)
check("未发送", len(ctx.sent) == 0)
check("未通知", len(ctx.notices) == 0)

# ─── 4) 子代理显式 send=true ─────────────────────────────────────
print()
print("═══ 4) 子代理显式 send=true（同步模式）：照常发送")
p = make_plugin(async_generate=False)
ctx = p.ctx
path = str(TMP_DATA / "files" / "agnes" / "agnes_sub_true.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(subagent=True), prompt="cat", send=True))
check("已发送", "已成功以「直接发送」发送 1 张图片" in r, r)
check("send_message_chain 调用 1 次", len(ctx.sent) == 1, str(len(ctx.sent)))
check("发送目标为父会话 sid", bool(ctx.sent) and ctx.sent[0][0] == "qq:gm:1")

# ─── 5) event=None ───────────────────────────────────────────────
print()
print("═══ 5) event=None（run_agent）：不崩、自动不发送、返回路径")
p = make_plugin(async_generate=True)
ctx = p.ctx
path = str(TMP_DATA / "files" / "agnes" / "agnes_none.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, None, prompt="cat"))
check("返回 R4", "已生成并保存" in r and path in r, r)
check("未发送", len(ctx.sent) == 0)
check("未通知", len(ctx.notices) == 0)

# ─── 6) 主会话 send 省略默认 true ────────────────────────────────
print()
print("═══ 6) 主会话 send 省略：默认发送（现有行为）")
p = make_plugin(async_generate=False)
ctx = p.ctx
path = str(TMP_DATA / "files" / "agnes" / "agnes_default.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(), prompt="cat"))
check("R1 成功", "已成功以「直接发送」发送 1 张图片" in r, r)
check("发送 1 次", len(ctx.sent) == 1)

# ─── 7) 发送失败不再报成功（B1）──────────────────────────────────
print()
print("═══ 7) B1：发送失败不报成功，且 save_generated=false 时保留文件")
p = make_plugin(async_generate=False)
ctx = p.ctx
ctx.send_ok = False
p.save_generated = False
path = str(TMP_DATA / "files" / "agnes" / "agnes_send_fail.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(), prompt="cat", send=True))
check("R3 全部发送失败", "图片已生成并保存，但发送到聊天失败" in r, r)
check("不再出现已成功", "已成功" not in r, r)
check("失败时保留文件", Path(path).exists())

# ─── 8) 部分发送失败（B1）────────────────────────────────────────
print()
print("═══ 8) B1：部分发送失败 → R2")
p = make_plugin(async_generate=False)
ctx = p.ctx
paths = [
    str(TMP_DATA / "files" / "agnes" / "agnes_p1.png"),
    str(TMP_DATA / "files" / "agnes" / "agnes_p2.png"),
]
stub_pipeline(p, urls=["u1", "u2"], paths=paths)
calls = {"n": 0}


async def flaky_send(sid, chain):
    calls["n"] += 1
    ok = calls["n"] == 1
    ctx.sent.append((sid, chain))
    return SimpleNamespace(ok=ok, err="" if ok else "second failed")


ctx.send_message_chain = flaky_send
r = run(call_and_wait(p, FakeEvent(), prompt="cat", send=True))
check("R2 部分发送失败", "已发送 1/2 张图片到当前聊天，部分发送失败" in r, r)
check("带具体错误", "second failed" in r, r)

# ─── 9) 异步 send=true 发送失败通知（B1）─────────────────────────
print()
print("═══ 9) B1：异步 send=true 发送失败通知不报成功")
p = make_plugin(async_generate=True)
ctx = p.ctx
ctx.send_ok = False
path = str(TMP_DATA / "files" / "agnes" / "agnes_async_send_fail.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(), prompt="cat"))
check("开始提示 R7", "已开始生成图片" in r, r)
check("通知 1 条", len(ctx.notices) == 1, str(len(ctx.notices)))
notice_text = ctx.notices[0][1][0][1][0] if ctx.notices else ""
check("R11 全部发送失败", "但图片发送到聊天失败" in notice_text and "已以「" not in notice_text, notice_text)

# ─── 10) 参数兼容：send 字符串 / count 字符串 / size WxH ─────────
print()
print("═══ 10) 参数解析：send='false' / count='2' / size='1024x768'")
p = make_plugin(async_generate=False)
ctx = p.ctx
path = str(TMP_DATA / "files" / "agnes" / "agnes_param.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(), prompt="cat", send="false", count="2"))
check("send 字符串 false 生效", "未发送到聊天" in r, r)
check("未发送", len(ctx.sent) == 0)

p = make_plugin(async_generate=False)
path = str(TMP_DATA / "files" / "agnes" / "agnes_size.png")
captured = stub_pipeline(p, paths=[path])
run(call_and_wait(p, FakeEvent(), prompt="cat", size="1024x768", send=False))
check("size WxH 当 custom_size", captured.get("size") == "1024x768", str(captured.get("size")))
check("custom_size 不带 ratio", captured.get("ratio") == "1:1", str(captured.get("ratio")))

# ─── 11) 部分生成失败附加行 ──────────────────────────────────────
print()
print("═══ 11) 部分生成失败：标题 n/total + 附加行")
p = make_plugin(async_generate=False)
path = str(TMP_DATA / "files" / "agnes" / "agnes_partial_gen.png")
stub_pipeline(p, urls=["u1"], paths=[path], gen_err="第 2/2 张失败：HTTP 500")
r = run(call_and_wait(p, FakeEvent(), prompt="cat", send=False, count=2))
check("标题 1/2", "已生成并保存 1/2 张图片" in r, r)
check("附加行", "部分生成失败：第 2/2 张失败" in r, r)

# ─── 12) 空 prompt 校验 ──────────────────────────────────────────
print()
print("═══ 12) 空 prompt 校验")
p = make_plugin(async_generate=False)
r = run(call_and_wait(p, FakeEvent(), prompt="   "))
check("空 prompt 报错", "prompt 不能为空" in r, r)

# ─── 13) 存储目录 containment ────────────────────────────────────
print()
print("═══ 13) image_storage_dir containment")
p = make_plugin(async_generate=False)
p.image_storage_dir = "../escape"
resolved = p._resolve_storage_dir(TMP_DATA)
check("逃出 data/ 被回退", resolved == (TMP_DATA / "files" / "agnes").resolve(), str(resolved))
p.image_storage_dir = ""
resolved2 = p._resolve_storage_dir(TMP_DATA)
check("空串回退 files/agnes", resolved2 == (TMP_DATA / "files" / "agnes").resolve(), str(resolved2))

# ─── 14) data URL 空白容忍 ───────────────────────────────────────
print()
print("═══ 14) data URL 含换行仍可解析")
p = make_plugin(async_generate=False)
png = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
b64 = base64.b64encode(png).decode()
broken = "data:image/png;base64," + b64[:10] + "\n" + b64[10:]
resolved = run(p._resolve_reference_image(broken))
check("换行 data URL 解析成功", resolved is not None and resolved.startswith("data:image/png;base64,"), str(resolved)[:60])

# ─── 15) 发送锁引用计数（B7）─────────────────────────────────────
print()
print("═══ 15) 发送锁引用计数：用完回收，不误删")


async def lock_test():
    p = make_plugin(async_generate=False)
    async with p._send_lock_ctx("sid-x"):
        check("锁已创建", "sid-x" in p._send_locks)
    await asyncio.sleep(0)
    check("退出后回收", "sid-x" not in p._send_locks, str(p._send_locks))
    check("计数清零", "sid-x" not in p._send_lock_users, str(p._send_lock_users))


run(lock_test())

# ─── 16) 异步 send=true 成功通知（R9）────────────────────────────
print()
print("═══ 16) 异步 send=true 成功通知（R9）")
p = make_plugin(async_generate=True)
ctx = p.ctx
path = str(TMP_DATA / "files" / "agnes" / "agnes_async_send_ok.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(), prompt="cat"))
check("开始提示 R7", "完成后会自动发送到聊天" in r, r)
check("发送 1 次", len(ctx.sent) == 1, str(len(ctx.sent)))
notice_text = ctx.notices[0][1][0][1][0] if ctx.notices else ""
check("R9 成功通知", "1 张图片已以「直接发送」发送到聊天" in notice_text and path in notice_text, notice_text)

# ─── 17) 槽位占位释放（create_task 失败不泄漏）────────────────────
print()
print("═══ 17) 槽位占位释放：_acquire_slot 后立即 _release_slot 不泄漏计数")
p = make_plugin(async_generate=False)
tid = p._acquire_slot("sid-slot")
check("占位已登记", p._session_counts.get("sid-slot") == 1, str(p._session_counts))
p._release_slot(tid, "sid-slot")
check("占位释放后计数归零", "sid-slot" not in p._session_counts, str(p._session_counts))
check("占位已移除", tid not in p._gen_tasks, str(p._gen_tasks))
p._release_slot(tid, "sid-slot")  # 幂等
check("重复释放安全", "sid-slot" not in p._session_counts)

# ─── 18) 压力/清理：连续调用后状态表归零 ─────────────────────────
print()
print("═══ 18) 压力清理：100 次同步 + 100 次异步后无残留状态")


async def stress_test():
    p = make_plugin(async_generate=False)
    path = str(TMP_DATA / "files" / "agnes" / "agnes_stress.png")
    stub_pipeline(p, paths=[path])
    for _ in range(100):
        r = await p.agnes_image_gen(FakeEvent(), prompt="cat", send=False)
        assert "已生成并保存" in r
    check("同步后无会话计数", not p._session_counts, str(p._session_counts))
    check("同步后无锁", not p._send_locks, str(p._send_locks))
    check("同步后无锁计数", not p._send_lock_users, str(p._send_lock_users))
    check("同步后无 inflight", not p._inflight_paths, str(p._inflight_paths))

    p2 = make_plugin(async_generate=True)
    path2 = str(TMP_DATA / "files" / "agnes" / "agnes_stress_async.png")
    stub_pipeline(p2, paths=[path2])
    for _ in range(100):
        r = await p2.agnes_image_gen(FakeEvent(), prompt="cat", send=False)
        assert "已开始生成" in r
        tasks = [t for t in list(p2._gen_tasks.values()) if t]
        await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.sleep(0.05)
    check("异步后无任务登记", not p2._gen_tasks, str(p2._gen_tasks))
    check("异步后无会话计数", not p2._session_counts, str(p2._session_counts))
    check("异步后无锁", not p2._send_locks, str(p2._send_locks))
    check("异步后无锁计数", not p2._send_lock_users, str(p2._send_lock_users))
    check("异步后无 inflight", not p2._inflight_paths, str(p2._inflight_paths))
    check("异步通知 100 条", len(p2.ctx.notices) == 100, str(len(p2.ctx.notices)))


run(stress_test())

# ─── 19) 多事件/多用户隔离 ───────────────────────────────────────
print()
print("═══ 19) 多事件隔离：各自 sid 不串")


async def isolation_test():
    p = make_plugin(async_generate=True)
    path = str(TMP_DATA / "files" / "agnes" / "agnes_iso.png")
    stub_pipeline(p, paths=[path])
    for sid in ("qq:gm:1", "qq:gm:2"):
        r = await p.agnes_image_gen(FakeEvent(sid=sid), prompt="cat", send=False)
        assert "已开始生成" in r
    tasks = [t for t in list(p._gen_tasks.values()) if t]
    await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.sleep(0.02)
    sids = sorted(n[0] for n in p.ctx.notices)
    check("异步通知各归各 sid", sids == ["qq:gm:1", "qq:gm:2"], str(sids))

    p2 = make_plugin(async_generate=False)
    stub_pipeline(p2, paths=[path])
    await p2.agnes_image_gen(FakeEvent(sid="qq:gm:1"), prompt="cat", send=True)
    await p2.agnes_image_gen(FakeEvent(sid="qq:gm:2"), prompt="cat", send=True)
    sent_sids = [x[0] for x in p2.ctx.sent]
    check("同步发送各归各 sid", sent_sids == ["qq:gm:1", "qq:gm:2"], str(sent_sids))


run(isolation_test())

# ─── 20) 缓存清理：旧文件按上限删、inflight/最近写入跳过 ────────────
print()
print("═══ 20) 缓存清理：删最旧、跳过 inflight 与最近写入")
p = make_plugin(async_generate=False)
p.max_cache_files = 2
import os as _os
import time as _time
base = TMP_DATA / "files" / "agnes"
old1 = base / "agnes_old1.png"
old2 = base / "agnes_old2.png"
new1 = base / "agnes_new1.png"
for f in (old1, old2, new1):
    f.write_bytes(b"x")
now = _time.time()
_os.utime(old1, (now - 1000, now - 1000))
_os.utime(old2, (now - 900, now - 900))
_os.utime(new1, (now, now))
p._inflight_paths = {str(old1.absolute())}
removed = p._cleanup_cache_sync(frozenset(p._inflight_paths))
check("清理 1 个最旧非 inflight", removed == 1, str(removed))
check("inflight 保留", old1.exists())
check("旧文件被删", not old2.exists())
check("最近写入保留", new1.exists())
for f in (old1, old2, new1):
    f.unlink(missing_ok=True)

# ─── 21) SSRF：内网 URL 不本地下载 ────────────────────────────────
print()
print("═══ 21) SSRF：内网/环回 URL 跳过本地下载")
p = make_plugin(async_generate=False)
res = run(p._fetch_reference_url("http://127.0.0.1:9/x.png"))
check("内网 URL 返回 None", res is None, str(res))

# ─── 22) selfie 配置路径临时缺失不永久清空 ────────────────────────
print()
print("═══ 22) selfie 配置路径：文件后来出现仍能命中")
p = make_plugin(async_generate=False)
selfie = TMP_DATA / "selfie_cfg.png"
p._configured_selfie_path = str(selfie)
p.selfie_image_path = str(selfie)
p._selfie_source = "config"
p._selfie_resolved = True
first = run(p._resolve_selfie_reference())
check("文件不存在时回退 None", first is None, str(first))
selfie.write_bytes(b"x")
second = run(p._resolve_selfie_reference())
check("文件出现后命中配置路径", second == str(selfie), str(second))
check("来源恢复 config", p._selfie_source == "config", p._selfie_source)

# ─── 23) adapter=None + send=true 多张：不崩，走直发 ────────────────
print()
print("═══ 23) adapter=None + send=true 多张：不崩，直接发送")
p = make_plugin(async_generate=False)
p.send_as_forward = True
paths = [
    str(TMP_DATA / "files" / "agnes" / "agnes_na1.png"),
    str(TMP_DATA / "files" / "agnes" / "agnes_na2.png"),
]
stub_pipeline(p, urls=["u1", "u2"], paths=paths)
r = run(call_and_wait(p, FakeEvent(adapter=False), prompt="cat", send=True))
check("直发 2 张", "已成功以「直接发送」发送 2 张图片" in r, r)
check("send_message_chain 2 次", len(p.ctx.sent) == 2, str(len(p.ctx.sent)))

# ─── 24) 热重载/卸载：运行中任务被取消、状态清空 ───────────────────
print()
print("═══ 24) terminate：运行中的后台任务取消、状态清空")


async def terminate_test():
    p = make_plugin(async_generate=True)

    async def slow_gen(**kw):
        await asyncio.sleep(5)
        return ["u"], ""

    p._generate_images = slow_gen
    r = await p.agnes_image_gen(FakeEvent(), prompt="cat", send=False)
    assert "已开始生成" in r
    tasks = [t for t in list(p._gen_tasks.values()) if t]
    assert tasks
    await p.terminate()
    await asyncio.sleep(0.05)
    check("任务已取消/结束", all(t.cancelled() or t.done() for t in tasks), str([t.done() for t in tasks]))
    check("任务表清空", not p._gen_tasks, str(p._gen_tasks))
    check("会话计数清空", not p._session_counts, str(p._session_counts))
    check("锁表清空", not p._send_locks, str(p._send_locks))


run(terminate_test())

# ─── 25) 非 QQ 适配器：不限制平台，直发/通知正常 ──────────────────
print()
print("═══ 25) 非 QQ 平台（Telegram）：合并转发跳过，直接发送正常")
p = make_plugin(async_generate=False)
p.send_as_forward = True
paths = [
    str(TMP_DATA / "files" / "agnes" / "agnes_tg1.png"),
    str(TMP_DATA / "files" / "agnes" / "agnes_tg2.png"),
]
stub_pipeline(p, urls=["u1", "u2"], paths=paths)
tg_event = FakeEvent()
tg_event.adapter = SimpleNamespace(platform="Telegram", name="tg")
r = run(call_and_wait(p, tg_event, prompt="cat", send=True))
check("非 QQ 多张直发 2 张", "已成功以「直接发送」发送 2 张图片" in r, r)
check("send_message_chain 2 次", len(p.ctx.sent) == 2, str(len(p.ctx.sent)))

p2 = make_plugin(async_generate=True)
path = str(TMP_DATA / "files" / "agnes" / "agnes_tg_false.png")
stub_pipeline(p2, paths=[path])
tg2 = FakeEvent(sid="tg:dm:user1")
tg2.adapter = SimpleNamespace(platform="Telegram", name="tg")
r2 = run(call_and_wait(p2, tg2, prompt="cat", send=False))
check("非 QQ send=false 异步通知", len(p2.ctx.notices) == 1 and p2.ctx.notices[0][0] == "tg:dm:user1", r2)

# ─── 26) 提示词一致性（1.6.1）────────────────────────────────────
print()
print("═══ 26) 提示词一致性：工具描述/参数/结果")
p = make_plugin(async_generate=False)
desc = p._build_tool_description()
params = p._build_tool_parameters()["properties"]
check("工具描述含 send=false", "send=false" in desc)
check("工具描述不再重复参考图段", "参考图用 reference_images" not in desc)
check("工具描述 <img>/<file> 仅发送后", "发送后不要用 <img>/<file> 标签重发" in desc, desc[:160])
check("send 描述完整", "子代理和无会话上下文默认不发送" in params["send"]["description"])
check("size 描述简化", "高清/4K 用 2K/4K" in params["size"]["description"], params["size"]["description"])
check("custom_size 未配置说明", "未配置，将使用尺寸档位" in params["custom_size"]["description"], params["custom_size"]["description"])

p = make_plugin(async_generate=False)
path = str(TMP_DATA / "files" / "agnes" / "agnes_prompt_r1.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(), prompt="cat", send=True))
check("R1 不再强制中文", "请用中文" not in r and "请简短告知用户图片已生成" in r, r)
check("R1 保留禁止 <file> 标签", "禁止使用 <file> 标签" in r, r)

p = make_plugin(async_generate=True)
path = str(TMP_DATA / "files" / "agnes" / "agnes_prompt_r9.png")
stub_pipeline(p, paths=[path])
r = run(call_and_wait(p, FakeEvent(), prompt="cat"))
notice_text = p.ctx.notices[0][1][0][1][0] if p.ctx.notices else ""
check("R9 含 <img>/<file> 且不强制中文", "不要再用 <img>/<file> 标签重发" in notice_text and "请用中文" not in notice_text, notice_text)

p = make_plugin(async_generate=True)
async def fail_gen(**kw):
    return None, "HTTP 500"

async def no_dl(urls):
    return [], []
p._generate_images = fail_gen
p._download_all = no_dl
r = run(call_and_wait(p, FakeEvent(), prompt="cat"))
notice_text = p.ctx.notices[0][1][0][1][0] if p.ctx.notices else ""
check("R13 重试次数空格统一", "已自动重试 3 次" in notice_text, notice_text)

print()
if FAILS:
    print(f"✗ 失败 {len(FAILS)} 项: {FAILS}")
    shutil.rmtree(TMP_DATA, ignore_errors=True)
    sys.exit(1)
print("✓ 全部通过")
shutil.rmtree(TMP_DATA, ignore_errors=True)
