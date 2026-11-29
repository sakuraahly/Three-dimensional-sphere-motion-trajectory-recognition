"""把 `HarvesterSource.rejected` 接到使用点 —— 唯一实现。

## 为什么需要它（2026-11-29）

`HarvesterSource._node_set()` 对设备节点的写入失败是**静默**的（返回 False 但
调用方不看）。2026-11-29 加上了 `applied` / `rejected` 两个 dict 记录这件事，
但**没有任何消费点读取它们** —— 于是"设了 720×300 ROI 却拿到全幅"、
"设了 100 us 曝光却仍是 5000 us" 依然不会出现在界面上。

这个模块是那层薄包装：调用方在打开相机后调一次 `report_rejected(src, tag)`，
把失效的设置打印成**可执行的**警告。三处调用点（录制 / 拍标定图 / 双目实时）
共用它，避免各写一份措辞。

## 为什么在 `apps/` 而不在 `sphere_tracker/`

它是**展示层**逻辑（决定怎么把技术细节说成人话）。库层只负责如实记录，
不该包含"该不该打印、用什么口吻"这种界面决策。
"""
from __future__ import annotations


#: 哪些节点失效会**直接影响数据正确性**（必须说得重一点）。
#: `Width/Height` 影响内参与视场；`PixelFormat` 影响颜色/检测；
#: `ExposureTime` 影响运动模糊与帧率。其余（帧率上限等）只提示。
_CRITICAL = ("Width", "Height", "PixelFormat", "ExposureTime", "OffsetX", "OffsetY")


def report_rejected(src, *, tag: str = "", strict: bool = False) -> list[str]:
    """把 `HarvesterSource.rejected` 里的失效设置打印成警告，返回打印过的行。

    `tag` 是前缀（如 `"left"`），让多路相机的输出分得清是谁。
    `strict=True` 时对"影响数据正确性"的节点返回非空（供调用方决定是否中断）；
    默认只警告 —— 大多数情况下相机能用，只是没按期望的档位。

    返回的字符串列表便于测试断言"到底说了什么"，不用去抓 stdout。
    """
    rejected = getattr(src, "rejected", None) or {}
    if not rejected:
        return []
    label = f"{tag}：" if tag else ""
    printed: list[str] = []
    critical_hit = [k for k in rejected if k in _CRITICAL]

    if critical_hit:
        head = (f"[警告] {label}相机**没有按请求的设置生效**"
                f"（{len(rejected)} 项）：")
    else:
        head = f"[提示] {label}相机有 {len(rejected)} 项设置没生效（不影响使用）："
    print(head, flush=True)
    printed.append(head)

    for name, why in rejected.items():
        line = f"        · {why}"
        print(line, flush=True)
        printed.append(line)

    if critical_hit:
        # 只说"没生效"不够 —— 要说清后果与下一步，否则用户不知道该不该管。
        tail = ("      后果：这一路的画面尺寸/颜色/曝光与请求不同，"
                "标定与录制会按**实际**尺寸记录；若与已有标定档不一致，"
                "实时入口会拒绝启动。")
        print(tail, flush=True)
        printed.append(tail)
        hint = ("      下一步：在 MVS 客户端里确认该相机支持这个档位/曝光范围，"
                "或改用相机支持的档位（cameras.py list 的 GenTL 段会列出 serial）。")
        print(hint, flush=True)
        printed.append(hint)

    if strict and critical_hit:
        return printed
    return printed


def has_critical(src) -> bool:
    """这台相机有没有"影响数据正确性"的设置失效（供调用方决定要不要继续）。"""
    rejected = getattr(src, "rejected", None) or {}
    return any(k in _CRITICAL for k in rejected)


__all__ = ["has_critical", "report_rejected"]
