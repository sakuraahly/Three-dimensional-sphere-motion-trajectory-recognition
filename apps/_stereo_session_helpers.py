"""双目会话/方法清单的纯逻辑（**不依赖 Tkinter**）。

为什么单独成模块（Stage 10，高内聚低耦合）
------------------------------------------
这些函数原来住在 ``_gui_stereo.py`` 里，和 Tk 布局混在一份近 3500 行的文件中。
它们只读 JSON / 目录 / 注册表，不碰任何控件 —— 判据可以直接调用，窗口只负责
把结果显示出来。迁出后 ``_gui_stereo`` 从这份模块**原名重导出**，所有既有
``from apps._gui_stereo import scan_sessions, METHODS, ...`` 的调用方零断裂。

唯一依赖例外：``candidate_session_dirs`` / ``effective_mode`` / ``layout_mode_of`` /
``is_legacy_flat`` 来自 ``apps._stereo_layout`` —— 那份模块同样是纯 Python，
不引入 Tkinter，因此本模块保持"可在无界面环境 import"的性质。
"""

from __future__ import annotations

import json
from pathlib import Path

from apps._stereo_layout import (
    candidate_session_dirs,
    effective_mode,
    is_legacy_flat,
    layout_mode_of,
)
from sphere_tracker.config import ColorConfig
from sphere_tracker.paths import STEREO_ROOT, stereo_mode_root
from sphere_tracker.plugins import names as plugin_names

__all__ = [
    "METHODS",
    "PICKER_METHODS",
    "detector_methods",
    "preset_choices",
    "picker_methods_for",
    "record_out_dir",
    "session_name_of",
    "realtime_session_blocker",
    "scan_sessions",
    "_row_of",
]


def detector_methods() -> tuple[str, ...]:
    """双目/工作台的检测方法候选：**注册表里的全部实现**，一个不多一个不少。

    为什么不在界面里写一份名字清单（R7）：这份清单以前在手抄的四份里漂过
    （GUI 7 项 / ``run_stereo_video`` 5 项 / ``run_all`` 4 项）。判据
    （``tests/selftest_gui_budget.py``）断言的就是"下拉项 == 注册表"，
    所以这里**只准**转发，不许过滤、不许补字面量。

    不带单目那个 ``smart``：它是单目窗自己的"0 检出换 hough 重跑"行为，
    ``run_stereo_video --method`` 的 choices 里没有它。
    """
    if not plugin_names("detector"):
        import sphere_tracker.detectors  # noqa: F401
    return tuple(plugin_names("detector"))


def preset_choices() -> tuple[str, ...]:
    """取色候选：唯一来源 ``ColorConfig.preset_choices()``（含 auto）。"""
    return tuple(ColorConfig.preset_choices())


#: 方法在界面上的说法。键与 `calibrate_stereo.py --method` 一致（chain_dual 是
#: 界面专用键，底层仍是 chain，只是双板模式：--board-b-dir + --pair-frame）。
#:
#: **每条文案必须说清"需要多少共视"**。三条路的差别就在这一点上，而它决定
#: 用户该选哪条、以及他在自己的装置上到底能不能拍出来：
#:
#:   joint      每个姿态都要共视          -> 需要**大**共视区（近平行/充分重叠）
#:   chain 单板  仅参考图那一处要共视      -> 需要**小**共视区（两路都能看到整块板）
#:   chain 双板  零共视（同框图单相机拍）   -> 真 90° 装置唯一可行的路
#:
#: 历史上 `chain` 的说明写成"90 度这类几乎看不到同一区域的装置用它"——**是错的**。
#: 它的参考段要求两路各自完整检出整块棋盘（`_ref_board_poses` 检不出就抛错），
#: 光轴垂直时一块平板从侧向只能看到边缘，那个位置根本不存在。
METHODS = {
    "joint": ("两路共视（joint）",
              "两路在**每个姿态**都要同时看到同一块板。只有两路重叠区足够大时才成立"
              "（近平行、或夹角不大）。"),
    # 仅保留给既有调用方/CLI：大角度窗的 mode 本来就是 angled，它把
    # --stereo-mode 再写死一遍，产出的 argv 与 joint **逐字相同**；平行窗又
    # 没有方法下拉。也就是说它在任何窗口都是空操作，已从下拉里移除。
    "joint_skip_fov": ("两路共视，跳过视场裁剪（joint + no FOV）",
                       "（已并入「两路共视」：angled 模式本来就跳过 FOV 对齐，"
                       "这一项与它产出的命令完全相同。）"),
    "chain": ("单板链式（chain）",
              "各拍一组内参图，再在**一处两路都能看到整块板**的位置拍参考图。"
              "仍需一小块共视区——真 90° 装置通常没有这样的位置，"
              "那种情况请用下面的双板。"),
    "chain_dual": ("双板链式（两板固定在同一支架）",
                   "① 左相机拍 A 板 ② 右相机拍 B 板（板随便挪）③ 支架摆好别动、"
                   "两路同时各拍 3 张 ④ 一台相机同时拍到两板。"
                   "**全程不需要两路看到同一块板**；第 ③ 步不能省。"),
    "axial": ("轴向大板（前后推）",
              "板正对相机、只沿光轴推进已知距离。把图按深度分目录："
              "<根目录>/z000mm/{left,right}/、<根目录>/z010mm/{left,right}/…，"
              "标定时自动从目录名解析推进量（也支持 z000/z010mm/0mm/10 等写法）。"
              "采集端不用改：现有怎么拍就怎么拍，拍完按深度归档即可。"),
    "device90": ("中轴90°装置（每相机各一次）",
                 "板 A 正对相机 1 拍一组（①），绕板的中轴转 90° 后正对相机 2 拍一组（②）。"
                 "不需要同框图（③④跳过）。需要已知内参（轴向标定产物或既有标定）和预期基线；"
                 "预期基线务必填机械实测值，装反检测只靠它。"),
}

#: 下拉里**真正列出来**的键（顺序即展示顺序）。
#: `joint_skip_fov` 不在这里：它是空操作，列出来只会让人以为两种选法有区别。
PICKER_METHODS = ("joint", "chain", "chain_dual")


def picker_methods_for(mode: str) -> tuple[str, ...]:
    """按窗口模式给方法下拉项：**轴向只进平行窗，中轴90°与链式只进大角度窗**。

    平行窗（parallel）可选 ``joint`` / ``axial``；
    大角度窗（angled）可选 ``joint``（30–60° 部分共视）/ ``chain`` / ``chain_dual`` / ``device90``。
    """
    if mode == "parallel":
        return ("joint", "axial")
    return ("joint", "chain", "chain_dual", "device90")


def record_out_dir(mode: str | None = None, root: Path | None = None) -> Path:
    """录制的 ``--out``：**该装置几何的分区根**（时间戳子目录由录制程序建）。

    为什么是根、不是 ``<根>/<时间戳>``（2026-10-31 修，缺陷 #3）
    ----------------------------------------------------------
    ``record_stereo.py`` 的 ``--out`` 是**根**：它自己调
    ``stereo.sessions.create_session(root)``，在 root 下新建
    ``YYYYMMDD-HHMMSS``（同名已存在则加 ``-01`` 后缀）。传具体会话目录
    反而会再套一层 —— 除非在这里另写一份命名与去重逻辑，那就成了
    "目录名有两处来源"。

    为什么要按 mode 分区（2026-11-04，用户报"两种装置的会话没隔离"）
    ------------------------------------------------------------
    以前所有会话都落 ``data/stereo/<时间戳>``，平行和 90° 装置物理混在一起，
    只能靠 ``session.json`` 的 ``stereo_mode`` 在列表里过滤 —— 而 29/43 段
    老会话没有这个字段，于是两个窗口都列得出来。现在按窗口的装置几何落到
    ``data/stereo/<mode>/<时间戳>``：**哪段属于哪套装置成了目录结构本身**。

    ``mode`` 不传（或非法）= 落旧扁平根 ``data/stereo``。这条兜底只给测试和
    老调用方用；界面一律传本窗的 mode（``parallel``/``angled``）。
    """
    if root is not None:
        return root
    try:
        return stereo_mode_root(str(mode or ""))
    except ValueError:
        return STEREO_ROOT


def session_name_of(visualization: Path | str) -> str:
    """一份 ``visualization.json`` 属于**哪一段会话**。

    为什么不能直接 ``path.parent.name``（2026-10-31 走查缺陷 #6/#7）：
    离线重建把结果写在 ``<会话>/derived/visualization.json``，于是
    ``parent.name`` 永远是 ``derived`` —— 状态条说"正在打开 3D 查看器：derived"，
    用户看不出打开的是哪一段。``derived`` 是会话里的**子目录**，不是会话。
    """
    p = Path(visualization).parent
    return p.parent.name if p.name == "derived" else p.name


def _video_field(video) -> str:
    """``session.json`` 里一路的 ``video`` 字段（非字符串 / 空 → 空串）。"""
    return video.strip() if isinstance(video, str) else ""


def _resolve_video(session_dir, video) -> Path | None:
    """把 ``video`` 解析成真实路径（相对会话目录；绝对路径原样），空串返回 None。

    与 ``stereo.sessions._session_relative`` 同一语义：session.json 的契约是"相对
    会话目录"，绝对路径只是容忍形式。这里不 import 那个模块 —— 它会把 cv2 拉进来，
    而本模块要保持"无界面、无重依赖"（见模块文档串）。
    """
    rel = _video_field(video)
    if not rel:
        return None
    p = Path(rel)
    return p if p.is_absolute() else Path(session_dir) / p


def _video_readable(session_dir, video) -> bool:
    """这一路是否指向一个**存在、是普通文件、非空且可读**的录像。

    这里只做**廉价**的就绪检查（``is_file`` + 大小 + 能否打开读几字节）：
    "是不是真的能解码成视频 / 分辨率帧数对不对"由后端 ``validate_session`` 负责。
    在 Tk 主线程里用 cv2 打开视频会卡住界面，而且本模块不该背 cv2 的重依赖。
    """
    p = _resolve_video(session_dir, video)
    if p is None:
        return False
    try:
        if not p.is_file() or p.stat().st_size <= 0:
            return False
        with open(p, "rb") as fh:          # 权限 / 被占用等在这里就会暴露
            fh.read(16)
    except OSError:
        return False
    return True


def _pair_readable(session_dir, left_block, right_block) -> bool:
    """一对（left/right）字段是否都指向可读录像。"""
    lv = left_block.get("video") if isinstance(left_block, dict) else None
    rv = right_block.get("video") if isinstance(right_block, dict) else None
    return _video_readable(session_dir, lv) and _video_readable(session_dir, rv)


def _has_complete_segment(session_dir, segments) -> bool:
    """``segments`` 里是否有**一段左右都指向可读录像**的配对原画帧。"""
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        if _pair_readable(session_dir, seg.get("left"), seg.get("right")):
            return True
    return False


def realtime_session_blocker(session_dir) -> str:
    """这段会话能不能跑第④步「跑离线三维」：非空 = 不能（人话原因），空 = 能跑。

    实时双目（``apps/run_realtime_stereo.py``）退出时会把这段实时跑出来的东西
    落成一段**普通会话目录**（``session.json`` + ``derived/traj3d.json`` 等），
    用户因此能在数据管理里看到它、在 3D 查看器里打开它 —— 那正是要的效果。
    「跑离线三维」的入口是 ``run_stereo_video.main``：它**只读主 ``left`` / ``right``
    字段的视频**（见 ``stereo.sessions.validate_session``），先 ``validate_session``
    再看视频。于是：

    * 用户按 ``b`` 录制后，``session.json`` 的主 ``left/right`` 会指向真实的
      **配对原画帧** mp4（``run_realtime_stereo._finalize_raw`` 已确保是关闭、可读
      的文件），这时**必须放行** —— 否则卡 2 就是"带原画也永远到不了后端"。
    * 没按过 ``b`` 的实时会话主字段为空，放行只会让用户白等一次进程启动，
      才收到"缺原始视频"。这种仍在 GUI 里**先拦**，文案说真话。
    * ``segments`` 里有完整一段、但主字段没指过去的会话：后端**不会**去挑
      ``segments``，直接放行等于让后端读空主字段。这种不能静默放行，要给出
      可执行的下一步（见下面那条提示）。

    判据：
    - ``source`` 不是 ``"realtime"``（含缺键 / 读不到 / 非 JSON 对象）→ 放行，
      当普通会话交给后端自己校验（坏目录也是缺文件的，不在这里误判成实时）；
    - ``source == "realtime"`` 且主 ``left/right`` 都指向可读录像 → 放行；
    - 主字段缺失但 ``segments`` 有完整一段 → **不放行**，提示主字段为空、
      后端只读主字段，需要把主字段指向该片段或重录；
    - 其余（没有可用 raw）→ 拦，文案保留"不能重跑"。

    "可读"只做存在/非空/可打开读几字节的廉价检查；解码、分辨率、帧数一致性由
    ``run_stereo_video`` 的 ``validate_session`` 负责，不在这里重复。

    为什么不走 ``stereo.sessions.load_session``：它的 ``Session`` dataclass 没有
    ``source`` 字段，未知键会被静默丢掉 —— 从那里读永远是空串。
    """
    try:
        raw = json.loads((Path(session_dir) / "session.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(raw, dict) or raw.get("source") != "realtime":
        return ""
    # 主字段就是后端真正会读的那两个：它们可用就放行，由 run_stereo_video 正常校验。
    if _pair_readable(session_dir, raw.get("left"), raw.get("right")):
        return ""
    if _has_complete_segment(session_dir, raw.get("segments")):
        # 有原画、但主字段没指向它。后端只认主 left/right，静默放行会读空主字段。
        return ("这是实时采集的会话：segments 里有完整的一段配对原画帧，"
                "但主 left/right 视频字段没有指向它。离线重跑只会读主 left/right "
                "字段（不会自动挑 segments），直接跑会读不到视频。"
                "请在数据管理里把主视频字段指向该片段，或重新按 b 录一段。")
    return ("这是实时采集的会话（没有原始左右录像），不能重跑三维。"
            "要能重跑请在第③步用「开始录制」或按 b 录原始两路。")


# --------------------------------------------------------------------------- #
# 会话选择：三态过滤（匹配 / 不匹配 / 未记录）
# --------------------------------------------------------------------------- #
def scan_sessions(base: Path | tuple[Path, ...] | None = None, *,
                  mode: str | None = None) -> list[dict]:
    """读双目会话的摘要：凡是 ``session.json`` 所在的目录都算一段，**层级不限**。

    实际会遇到的三种摆法：``data/stereo/parallel/<时间戳>``（按装置分区）、
    ``data/stereo/<时间戳>`` / ``data/sessions/<时间戳>``（2026-11-04 分区改造
    之前的扁平布局）、以及用户自己建的 ``data/stereo/实验1/梨子/<时间戳>``。
    最后一种在 2026-11-09 之前是**看不见**的（枚举只认两层），现在统一由
    ``sphere_tracker.discovery.discover_session_dirs`` 递归发现。

    只读 JSON、**不构造 ``Session`` 对象**：几十个会话也能瞬间列完，
    而且不会因为某一份坏文件把整个列表打断。

    ``base`` 不传 = 扫 ``stereo_roots()``，迁移前后都列得全；
    传一个目录/tuple 只扫那些（测试要造临时会话，不能依赖这台机器录过什么）。
    去重按**resolved 路径**（上游 ``candidate_session_dirs`` 已做，同一个物理
    目录只出现一次），**不按目录名** —— ``parallel/<时间戳>`` 与
    ``angled/<同一时间戳>`` 是两段不同的会话，按名字去重会静默丢掉一段。

    ``mode`` 传了就**只留这一种装置的会话**（`None` = 跨装置，工作台用）。
    这里做过滤而不是留给调用方：调用方（会话列表 / 状态卡）各有各的用法，
    过滤规则写两遍必然分叉 —— 2026-11-04 的隔离问题就是这么来的。

    ``mode`` 字段可能是 ``None`` —— 那表示**这份会话没有记录装置模式**。
    老会话都缺这个字段（``record_stereo`` 写入 ``stereo_mode`` 是
    ``a137766`` 才加的），所以**不能默认成 parallel**。

    每行除了原有字段，还带 ``layout``（按目录推断的模式，旧扁平层为 None）
    与 ``legacy``（是否躺在旧扁平层——会话管理器据此提示"可整理到分区"）。
    """
    if base is None:
        dirs = candidate_session_dirs()
    else:
        roots = ((Path(base),) if isinstance(base, (str, Path))
                 else tuple(Path(b) for b in base))
        dirs = candidate_session_dirs(roots)

    rows: list[dict] = []
    # **不按目录名去重**（2026-11-09 删掉原 `seen: set[str]` 那几行）：
    # `candidate_session_dirs` 已经按 resolved 路径跨根去过一次重，这里是冗余；
    # 更关键的是按 `d.name` 去重是**错的** —— 目录名是时间戳，
    # `parallel/20261021-120000` 与 `angled/20261021-120000` 是**两段不同**的
    # 会话，按名字去重会把后一段静默丢掉（审计清单第 4 条）。同一个物理目录
    # 重复出现才该去重，而那件事上游已经做了。
    # 这里**不再自己过滤**"是不是会话"（2026-11-09 删掉原
    # `if not looks_like_session(d): continue`）：`candidate_session_dirs`
    # 现在**保证**返回的都是有 `session.json` 的目录，再写一遍同一个判据
    # 就是 AGENTS.md §3 明令禁止的"调用方各写一遍过滤" —— 那种写法漏一个
    # 就看不见一段会话。要哪档判据就传 `strict=`，判据只在
    # `sphere_tracker/discovery.py` 一处定义。
    for d in dirs:
        row = _row_of(d)
        # 过滤用 `effective_mode`：分区目录里的会话即便没写字段，也知道自己是谁
        # （摆在哪就是哪）。旧扁平层里没字段的会话返回 None，——只在
        # `mode is None`（跨装置）时才留下，这正是"未记录"该有的行为。
        if mode is not None and effective_mode(d) != mode:
            continue
        rows.append(row)
    rows.sort(key=lambda r: r["id"], reverse=True)
    return rows


def _row_of(d: Path) -> dict:
    """一份会话的列表行（解析失败也不抛：坏目录要能被列出来给人处理）。"""
    try:
        raw = json.loads((d / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    left = raw.get("left") if isinstance(raw.get("left"), dict) else {}
    return {
        "path": d,
        "id": d.name,
        "label": str(raw.get("label") or ""),
        "created": str(raw.get("created") or ""),
        "mode": raw.get("stereo_mode"),
        # 会话里帧数叫 frame_count（实测 20261024-173619: 301 帧），不是 frames
        "frames": left.get("frame_count") or "",
        "layout": layout_mode_of(d),
        "legacy": is_legacy_flat(d),
    }
