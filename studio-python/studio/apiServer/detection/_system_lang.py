"""告警描述用的系统语言（zh/en）。从本地 config/config.yml 的 system.language 读取，
不走 Go 服务——浏览器端可能同时存在多个区域各自切语言，Go 端只存一个全局值会被
互相覆盖，无法代表"这个 Python 进程该用哪种语言"。语言是静态配置值，读一次即可，
不需要后台刷新线程。浏览器界面语言由前端 link_lang cookie 决定，与此处独立。

（原先实现是周期性 GET Go 服务的 /v1/config/language 缓存到内存，目的是让告警
描述语言跟前端切换保持一致；但 Go 端只存单一全局值，多区域同时切会互相覆盖，
而且这个值在 Go 侧也没有任何告警邮件/通知路径真正读取，沦为 store-and-return 的
stub。改成本地 config 后，Python 端语言跟浏览器 tab 无关、完全确定。）
"""
import threading

import config as _cfg
from logger import logger as LOGGER

# 与前端默认一致（lang/lang.js 的 curLocale 默认 "zh"）；config 未配置该项或配置
# 非法时使用
_DEFAULT_LANGUAGE = "zh"
_SUPPORTED_LANGUAGES = ("zh", "en")

# 模块加载时读一次。config 在进程启动后不再变化，无需后台刷新（区别于 _face_gallery
# 那种数据会运行时变化、需要周期拉取的场景）。非法值直接回退默认并告警，不抛异常，
# 保证告警描述生成路径不会因为配置笔误而失败
_language = _cfg.get('system', 'language', _DEFAULT_LANGUAGE)
if _language not in _SUPPORTED_LANGUAGES:
    LOGGER.warning(f"[system_lang] 配置 system.language={_language!r} 不在支持列表 "
                   f"{_SUPPORTED_LANGUAGES}，回退默认 {_DEFAULT_LANGUAGE}")
    _language = _DEFAULT_LANGUAGE

# 锁保留以兼容 get_language 的调用契约；实际无写操作，仅做读返回
_lock = threading.Lock()


def get_language() -> str:
    with _lock:
        return _language
