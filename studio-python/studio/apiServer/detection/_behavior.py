import time
import logging
from collections import deque
from typing import Dict, Any, Optional, List, Tuple, Union

import numpy as np
import cv2

from logger import logger as LOGGER

_DEBUG_BEHAVIOR = LOGGER.isEnabledFor(logging.DEBUG)


def _debug(msg: str):
    if _DEBUG_BEHAVIOR:
        LOGGER.debug(msg)

# COCO-17 关键点索引（与 Ultralytics yolov8/v11-pose 的输出顺序一致，见其 Results 类
# 文档字符串：0 鼻子，5/6 左右肩，11/12 左右髋）。如果换成点数或顺序不同的自训练姿态
# 模型，这几个常量取到的索引会对不上，需要相应调整。
_KP_NOSE = 0
_KP_L_SHOULDER, _KP_R_SHOULDER = 5, 6
_KP_L_HIP, _KP_R_HIP = 11, 12
_KP_CONF_THRESH = 0.5

# FALL 专用的两个后备/辅助判断阈值，不再对外暴露成配置项（见类文档"参数简化说明"）。
# 只保留会以固定组合的方式配合 height_drop_thresh 生效，默认值比原来各自松了一档，
# 跟"整体放宽检测条件"的方向一致。
_FALL_RATIO_THRESH = 1.2          # 原默认 1.3；宽高比 > 该值视为横躺（无可信关键点时用）
_FALL_SPINE_ANGLE_THRESH = 40.0   # 原默认 45；躯干相对竖直方向夹角 >= 该值视为横躺

# SLEEP 专用：躯干相对竖直方向的夹角阈值（同 FALL 的角度判断，但阈值更小更宽松，
# 只需要"整个上半身前倾"就算数，不要求接近水平）。不对外暴露成配置项，跟 head_drop_thresh
# 是"或"的关系，两者覆盖两种不同的伏案姿势（整个上半身前倾 vs 只是低头），保留原默认值。
_SLEEP_SPINE_ANGLE_THRESH = 25.0

# MOTION/SLEEP/FIGHT 计算"活动量"用的滑动时间窗口（秒），不再对外暴露成配置项——
# 这个窗口本质是"看多远的历史来判断有没有在动"，跟检测帧率强相关而不是跟业务场景
# 强相关，用户很难判断该填多少，固定用经验值即可，几乎不需要按场景调整。
_MOTION_WINDOW = 1.0
_SLEEP_WINDOW = 1.0
_FIGHT_WINDOW = 0.5

# FIGHT 专用：运动剧烈度/直线度/框抖动这三个阈值都是"贴近的两人是不是在打斗"这一个
# 判断内部的技术细节，对用户来说很难解释清楚三者的区别、也很难判断该怎么调，因此固定
# 为内部常量，只保留 distance_thresh（多近算贴身）和 duration_thresh（持续多久才算数）
# 这两个直观参数给用户配置。默认值比原来各自松一档，跟"整体放宽检测条件"的方向一致：
_FIGHT_ACTIVITY_THRESH = 0.5       # 原默认 0.6；活动量 >= 该值才算"运动剧烈"
_FIGHT_STRAIGHTNESS_THRESH = 0.65  # 原默认 0.6；直线度 <= 该值才算"来回拉扯"
_FIGHT_SHAPE_JITTER_THRESH = 0.15  # 原默认 0.2；框宽高抖动幅度 >= 该值才算"扭打变形"


def _kp_point(keypoints, idx: int, conf_thresh: float = _KP_CONF_THRESH) -> Optional[Tuple[float, float]]:
    """取第 idx 个关键点坐标；keypoints 为空、点数不够，或置信度低于阈值时返回 None。
    keypoints 形状假定为 (17, 3)：每行 (x, y, conf)。"""
    if keypoints is None or len(keypoints) <= idx:
        return None
    x, y, conf = keypoints[idx][0], keypoints[idx][1], keypoints[idx][2]
    if conf < conf_thresh:
        return None
    return float(x), float(y)


def _kp_midpoint(keypoints, idx_a: int, idx_b: int,
                 conf_thresh: float = _KP_CONF_THRESH) -> Optional[Tuple[float, float]]:
    """两个关键点的中点；只有一侧可信时退化成那一侧（比如身体侧对镜头只露出一边肩/髋），
    两侧都不可信时返回 None。"""
    a = _kp_point(keypoints, idx_a, conf_thresh)
    b = _kp_point(keypoints, idx_b, conf_thresh)
    if a is not None and b is not None:
        return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    return a if a is not None else b


def _hip_center(keypoints, conf_thresh: float = _KP_CONF_THRESH) -> Optional[Tuple[float, float]]:
    return _kp_midpoint(keypoints, _KP_L_HIP, _KP_R_HIP, conf_thresh)


def _shoulder_center(keypoints, conf_thresh: float = _KP_CONF_THRESH) -> Optional[Tuple[float, float]]:
    return _kp_midpoint(keypoints, _KP_L_SHOULDER, _KP_R_SHOULDER, conf_thresh)


def _spine_angle_from_vertical(keypoints, conf_thresh: float = _KP_CONF_THRESH) -> Optional[float]:
    """肩部中点 -> 髋部中点连线相对竖直方向的夹角，单位度：0 = 站直，90 = 完全水平躺下。
    关键点不足/置信度不够时返回 None（调用方应退回框形状的判断）。"""
    shoulder = _shoulder_center(keypoints, conf_thresh)
    hip = _hip_center(keypoints, conf_thresh)
    if shoulder is None or hip is None:
        return None
    dx = hip[0] - shoulder[0]
    dy = hip[1] - shoulder[1]
    if dx == 0 and dy == 0:
        return None
    return float(np.degrees(np.arctan2(abs(dx), abs(dy))))


def _head_drop_ratio(keypoints, conf_thresh: float = _KP_CONF_THRESH) -> Optional[float]:
    """鼻子相对肩部中点的垂直位置，用肩部-髋部距离（躯干长度）归一化：正常抬头时鼻子在
    肩部上方，图像坐标系里 y 更小，该值为负；低头到肩膀水平或更低（伏案睡觉的典型姿态）
    时趋近 0 甚至为正。用来在"上半身基本坐直、只是头/脖子低下去"这种整体躯干倾角
    （_spine_angle_from_vertical）看不出来的姿势下识别伏案睡觉。鼻子/肩部/髋部三个关键点
    有任意一个不可信，或躯干长度为 0（肩、髋重合）时返回 None，调用方应退回躯干倾角/
    框高度的判断。"""
    nose = _kp_point(keypoints, _KP_NOSE, conf_thresh)
    shoulder = _shoulder_center(keypoints, conf_thresh)
    hip = _hip_center(keypoints, conf_thresh)
    if nose is None or shoulder is None or hip is None:
        return None
    torso_len = abs(hip[1] - shoulder[1])
    if torso_len == 0:
        return None
    return (nose[1] - shoulder[1]) / torso_len


class BehaviorAnalyzer:
    """Analyzes object behaviors like staying, leaving, counting, etc.

    == 参数简化说明 ==
    本版本相比早期实现精简了两类对用户不友好的配置项，精简后默认行为整体上比之前更
    容易触发（更"敏感"一点），具体如下：

    1. 原来的 "duration_thresh + state_count" 组合（除 CROSSSTAT 的周期上报语义不同外，
       其余所有行为都是这个组合）精简为只保留 duration_thresh。state_count 原本是
       "状态持续满足 duration_thresh 秒之后，还要再连续 N 帧都判定成功才真正报警"，
       是给帧率不稳定场景准备的二次确认，普通用户很难判断该填多少、也容易被误当成
       "要额外配置的东西"。现在固定为等效 1，即状态一旦持续超过 duration_thresh 秒，
       下一帧立刻报警，不再多等。

    2. 原来的 "recovery_duration_thresh + recovery_state_count"（STAY/LEAVE/AREA/
       MOTION/SLEEP/FACERECOGNITION/FIGHT 用这一对；FALL 是 recovery_grace、CLIMB 是
       leave_grace，同样的模式换了个名字）同理精简为只保留前者：容忍期一过，下一帧
       立刻判定恢复，不再要求额外的连续帧确认。

    3. FALL 原来的 "ratio_thresh + spine_angle_thresh + height_drop_thresh" 三个阈值
       精简为只保留 height_drop_thresh。ratio_thresh（无姿态关键点时的宽高比后备判断）
       和 spine_angle_thresh（有姿态关键点时的躯干角度判断）改成固定的内部常量
       （_FALL_RATIO_THRESH=1.2、_FALL_SPINE_ANGLE_THRESH=40，均比原默认值松一档），
       不再需要用户理解"宽高比"和"躯干角度"这两个跟姿态检测强相关的专业概念，只需要
       调整最直观的"摔倒后人变矮了多少"这一个参数；height_drop_thresh 的默认值也从
       0.6 松到 0.65。SLEEP 的躯干角度判断同理固定为 _SLEEP_SPINE_ANGLE_THRESH=25。

    4. MOTION/SLEEP/FIGHT 用来计算"活动量"的滑动时间窗口 window 统一固定为内部常量
       （_MOTION_WINDOW/_SLEEP_WINDOW=1.0，_FIGHT_WINDOW=0.5）：这个窗口本质是"往回看
       多久的历史轨迹"，跟检测帧率/追踪稳定性强相关，跟具体业务场景关系不大，用户很难
       判断该填多少，固定用经验值即可。

    5. FIGHT 进一步精简：原来的 activity_thresh/straightness_thresh/shape_jitter_thresh
       三个"贴近的两人是不是在打斗"的技术细节阈值，同样固定为内部常量（见 _FIGHT_*，
       默认值均比原来松一档），只保留 distance_thresh（多近算贴身）和 duration_thresh
       （持续多久才算数）这两个用户容易理解的直观参数，配置项从 6 个减到 2 个。

    姿态关键点升级：如果 detection 步骤的 framework 是 yolov11-pose 之类的姿态模型，
    _detect_step 会把每个检测的关键点（COCO-17 格式）挂到 det['keypoints'] 上，一路
    传到这里存进 tracker['keypoints']，同时维护一份用髋部中点代替框中心的位置历史
    tracker['kp_positions']。FALL/CLIMB/FIGHT/MOTION/SLEEP 这五个"看姿态/运动"的行为
    会在关键点可信时优先用它们判断（躯干倾角代替宽高比、髋部中点代替框中心），关键点
    缺失或置信度不够时自动退回原来纯框的判断——参数名和默认阈值语义不变，不需要额外
    配置就能自动享受升级。STAY/LEAVE/AREA/COUNT/CROSSCOUNT 这几个纯粹看"在不在某个
    位置/区域"的行为没有做这个升级：框中心本身已经足够准，姿态关键点带不来实质精度
    提升，强行换反而多一个不必要的失败点。

    Args:
        sub_type: 行为类型 (STAY/LEAVE/COUNT/AREA/FALL/CLIMB/FIGHT/CROSSCOUNT/CROSSSTAT/
                 MOTION/SLEEP/FACERECOGNITION/BASE)
        params: 行为参数字符串，格式为 "key1=value1,key2=value2"
                 LEAVE/STAY: "duration_thresh=60"（STAY 可选配置
                        detectPoints 把判断范围限定在某个区域内，比如门口/柜台区域的
                        徘徊检测——目标离开区域会重置计时，不配置 detectPoints 则是
                        原来的"整个画面里这个目标存在多久"，跟 MOTION/SLEEP/CLIMB
                        的可选区域限定是同一个模式。可选 recovery_duration_thresh，
                        见下方"恢复去抖"说明）
                 COUNT: "total_box_max_count=20,total_box_min_count=1"
                 AREA: "violation_labels="A|B|C",label_mode=blacklist"不配置 violation_labels 则只要检测区域内出现
                        目标就告警；配置后 label_mode=blacklist（默认）是命中列表才告警，label_mode=whitelist
                        则反过来，没命中列表（含没跑 classify/ocr 或没识别出结果）才告警（受 alert_cooldown 限流）；

                 FALL: "height_drop_thresh=0.65,duration_thresh=5,recovery_grace=1.5"
                       （height_drop_thresh 是判定"横躺"的核心可调参数：目标框高度相对
                       最近一次站立高度的下降比例，超过这个比例才算真的倒地而不是蹲下/
                       弯腰；数值越大越容易触发（要求的下降幅度越小），默认 0.65。姿态
                       层面的判断——有可信姿态关键点时看躯干倾角、没有关键点时退回宽高
                       比——固定使用内部默认阈值，不再单独开放配置，height_drop_thresh
                       这一道门槛两条姿态判断路径都必须同时满足。recovery_grace 依赖
                       DeepSort 等具备重识别能力的追踪器在检测框抖动/短暂遮挡后仍保持
                       同一 track_id，才能安全地对"是否已恢复站立"做去抖处理）
                 CLIMB: "rise_thresh=0.35,duration_thresh=5,leave_grace=1.5"
                        （需配置 detectPoints 划定围栏/墙体区域；有可信姿态关键点时用髋部中点的
                        历史轨迹代替框中心计算上升幅度，减少屈膝/伸手抓握等姿态变化导致的框
                        抖动干扰；leave_grace 依赖 DeepSort 等具备重识别能力的追踪器在短暂遮挡
                        后仍保持同一 track_id，才能安全地做去抖处理）
                 FIGHT: "distance_thresh=1.0,duration_thresh=2"
                        （只保留两个直观参数：distance_thresh 是两人贴近到多近（以框高度
                        为单位）才进入候选判断，duration_thresh 是"在打"的状态要持续多久
                        才真正告警。背后用来判断"贴近的两人是不是真的在打斗"的三个技术
                        细节阈值——运动剧烈度 activity_thresh、运动直线度 straightness_thresh、
                        框宽高抖动 shape_jitter_thresh，以及计算这些指标用的滑动时间窗口
                        window——都已固定为内部常量（见 _FIGHT_* 常量），不再对外暴露：这几个
                        参数描述的是"贴身缠斗 vs 擦肩而过"这种姿态/运动模式的量化细节，跟
                        distance_thresh/duration_thresh 这种"多近、多久"比起来太底层，用户
                        很难判断该怎么调，固定成一组经验值即可。
                        有可信姿态关键点时用髋部中点距离代替框中心距离判断贴身程度，用髋部
                        中点轨迹代替框中心轨迹计算活动量/straightness，减少贴身缠斗、伸手推拉
                        时框形变导致的误差。需要 DeepSort 等能在多人靠近/交叉时保持稳定 track_id
                        的追踪器，否则无法正确关联"是谁在跟谁保持高速贴近"，容易受质心追踪的
                        ID 跳变/串号影响而误判）
                 CROSSCOUNT: "margin=5,reverse=0,cc_alarm=1,cc_reset=1,cc_up_max=20,cc_down_max=20"
                        （人流量实时超限报警，只做告警、不做周期统计——周期统计是独立的
                        CROSSSTAT sub_type，两者可以配置同一条 detectPoints 计数线，各自是
                        独立的 BehaviorAnalyzer 实例，互不影响，需要哪个就单独配哪个。
                        需要在 detectPoints 里配置一个至少含 2 个点的区域，取前两个点作为
                        计数线的两端点。cc_alarm=1 开启 0 不开启（默认 1），产出
                        type=CROSSCOUNT_ALARM（通知时按 alert 处理）：顺行（对应 cc_up_max）
                        或逆行（对应 cc_down_max）任一方向的累计穿越数达到各自阈值（默认都是
                        20，>= 即报警）就立即报警。cc_reset=1（默认）代表报警后重置该方向的
                        累计数，重新从 0 开始累计到下次报警；cc_reset=0 则累计数只增不减，
                        后续报警靠 alert_cooldown 限流，不会每次穿越都重复报警。
                        margin 是穿线判定的死区宽度（像素），用来过滤目标贴着线附近抖动造成
                        的反复触发；reverse=1 可以整体反转 in/out（进而顺行/逆行）的方向定义。
                        要求同一个人穿线前后 track_id 不能变——质心追踪一旦在穿线瞬间发生
                        ID 跳变/串号就会直接导致重复计数或漏计数，因此强烈建议配合 DeepSort
                        使用，而不是像 FALL/CLIMB 那样"没有也能用，只是不够稳"）
                 CROSSSTAT: "duration_thresh=180,margin=5,reverse=0"
                        （人流量周期统计上报，只做统计、不做告警判断——是从 CROSSCOUNT 拆出来
                        的纯统计部分，产出 type=CROSSSTAT（通知时按 info 处理，交给下游做统计
                        分析而不是触发告警流程）。这里的 duration_thresh 是"多久上报一次"的
                        统计周期，跟其余行为里"持续满足条件多久才报警"含义不同，不做精简。
                        需要在 detectPoints 里配置一个至少含 2 个点的区域，取前两个点作为
                        计数线的两端点。目标轨迹每穿越一次这条线就累计
                        count_in / count_out，按 duration_thresh 秒为一个周期，攒够一个周期后
                        把这段时间里的 count_in / count_out 一次性上报，然后清零、开始下一个
                        周期（哪怕这个周期一次穿越都没有，也会上报 0/0，代表"统计完毕"，不受
                        alert_cooldown 限流，因为本身已经是按周期上报了）。margin/reverse
                        含义同 CROSSCOUNT。同样要求同一个人穿线前后 track_id 不能变，强烈
                        建议配合 DeepSort 使用）
                 MOTION: "move_thresh=0.15,duration_thresh=5"（判断目标是否
                        长时间静止不动——常用于遗留物品、设备停机、人员长时间无动作等场景。
                        move_thresh 是活动量阈值（近期路径长度 / 目标框高度 / 秒），低于此值视为
                        静止；有可信姿态关键点时活动量按髋部中点轨迹计算，比框中心更抗噪（挥手
                        等肢体动作不会让框中心跟着晃，减少误判为"在动"）；计算活动量的滑动时间
                        窗口固定为 _MOTION_WINDOW（1 秒），不再对外暴露——这个窗口跟检测帧率
                        强相关而不是跟业务场景强相关，用户很难判断该填多少。可选配置 detectPoints
                        把判断范围限定在某个区域内，
                        不配置则整个画面都判断，目标移动/离开区域后 alert_sent 会重置，允许下次
                        静止重新告警。和 FALL/CLIMB 一样，"静止"判定依赖同一个 track_id 在整个
                        静止过程中保持稳定，质心追踪一旦发生 ID 跳变，静止计时会被错误重置或
                        错误延续）
                 SLEEP: "height_drop_thresh=0.8,head_drop_thresh=-0.15,
                        move_thresh=0.2,duration_thresh=120"（检测睡岗（计算活动量的滑动
                        时间窗口固定为 _SLEEP_WINDOW，不再对外暴露，理由同 MOTION）：
                        结合姿态下降判定和 MOTION 的静止判定（复用 _estimate_motion，同样在有
                        关键点时更抗噪），两者同时满足才算"疑似睡岗"。姿态下降判定分两路，
                        满足其一即可：① head_drop_thresh——有可信的鼻子/肩部/髋部关键点时，
                        看鼻子相对肩部的垂直位置（用躯干长度归一化，见 _head_drop_ratio），
                        专门捕捉"上半身基本坐直、只是头/脖子低下去趴桌子上"这种最典型的伏案
                        睡觉姿势；② 躯干（肩部中点->髋部中点）相对竖直方向的夹角（固定内部
                        阈值，比 FALL 更小更宽松，不要求完全横躺），捕捉"整个上半身都前倾/
                        侧倒"这类头部关键点判断不到或不适用的姿势；鼻子/肩部/髋部关键点均
                        不可信时，②退回用 height_drop_thresh 的框高度下降判断。duration_thresh
                        默认给得比 FALL/MOTION 更长（2 分钟），因为短暂低头/静止很常见，需要
                        更长时间确认才能降低误报。建议配合 detectPoints 圈出具体的岗位/工位
                        区域，不配置则整个画面都判断。目标恢复正常姿态或离开区域后 alert_sent
                        重置，允许下次睡岗重新告警。判定窗口比 FALL/CLIMB 更长，对 track_id
                        稳定性的要求也更高——质心追踪在这么长的时间跨度里更容易发生 ID
                        丢失/漂移/串号，跳变会让睡岗计时被错误重置或错误延续，建议配合
                        DeepSort 使用）
                 FACERECOGNITION: "match_thresh=0.45,blacklist=张三|李四"（人脸识别/门禁留痕：
                        detection 步骤必须配置 framework=insightface，会给每个检测框带一个
                        ArcFace 特征向量（det['embedding']），这里直接拿这个向量去跟 Go 服务端
                        维护的人脸库（单一全局名单，见 _face_gallery.py）做余弦相似度比对。
                        默认行为（不配置 blacklist）：任何检测到的人脸都告警，受 alert_cooldown
                        限流，命中人脸库就在 data.name 写真实姓名 + data.similarity 相似度，
                        没命中（不在库里，或者相似度没到 match_thresh，或者压根没配人脸库）
                        就写 data.name="未知"，不带 similarity 字段。配置 blacklist（"|" 分隔
                        的姓名列表）则收紧成"只报特定关注对象"：只有命中人脸库且姓名在这个
                        名单里才告警，"未知"和名单外的人一律不告警。同一个 track_id 一旦
                        某一帧命中过人脸库，就记住这个姓名（tracker['confirmed_name']）：
                        后续帧哪怕因为角度/光线导致相似度算出来没到 match_thresh、匹配
                        失败，只要还是同一个 track_id，就继续用这个记住的姓名，不会退回
                        "未知"——避免明明是同一个人，只因为某一帧没识别上就在真实姓名和
                        未知之间来回闪烁。只有这个 track 彻底离开（脱离画面，或离开下面
                        的可选区域）才会清空记住的姓名。可选配置 detectPoints
                        把识别范围限定在某个区域内（比如只在门禁通道识别），不配置则整个
                        画面都识别。如果 insightface 用的模型包（比如 buffalo_l）自带性别/
                        年龄子模型，告警的 data 里还会带上 gender（male/female）和 age，纯粹
                        顺带上报，不影响比对/告警逻辑本身；模型包没有这个子模型时这两个
                        字段不会出现）
                 BASE: "ratio_thresh=0.4,duration_thresh=5,baseline_alpha=0.05"
                        （检测摄像头画面是否被遮挡，比如镜头被布/纸挡住、被喷漆/贴纸糊住。
                        不依赖任何目标检测，直接分析原始画面本身——algorithms 的 steps 里
                        可以只配一个 subType=BASE 的 behavior 步骤，不需要 detection/
                        classify/feature。用 Laplacian 方差衡量画面清晰度/细节量，跟这个
                        摄像头自己的基线（滑动平均，只在未遮挡时更新）比较，而不是用固定
                        绝对阈值——因为不同摄像头/场景正常状态下的细节水平差异很大。
                        ratio_thresh 是当前方差低于基线的比例（默认低于 40% 视为疑似遮挡），
                        duration_thresh 是疑似遮挡状态需要持续多久才真正告警，避免手在
                        镜头前一晃而过这种瞬时遮挡被误判；baseline_alpha 是基线的更新速率，
                        让基线能跟着光照缓慢变化（白天到夜晚）自然调整）
                 所有支持 duration_thresh 的行为都可选配置 recovery_duration_thresh（FALL/
                 CLIMB 分别叫 recovery_grace/leave_grace）：告警条件消失后，需要持续满足这
                 么久（秒）才真正判定"已恢复"、发出 level=0 通知——避免目标在临界状态附近
                 抖动导致告警/恢复来回跳。默认 0，即条件一消失就立刻恢复，跟精简前的默认
                 行为一致。
                 也兼容旧的字典格式
        canvas_size: 画布尺寸 [ref_w, ref_h]，即 detectPoints 坐标所在的参考空间
        detect_regions: 多边形检测区域列表，每个元素为 [[x,y], ...] 坐标列表
        frame_size: 帧尺寸
        alert_cooldown: 告警冷却时间，单位为秒
    """

    def __init__(self, sub_type: str, params: Union[str, Dict[str, Any]],
                 canvas_size: Optional[List] = None,
                 detect_regions: Optional[List] = None,
                 frame_size: Tuple[int, int] = (640, 480),
                 alert_cooldown: int = 30,
                 insightface_weight: Optional[str] = None):
        self.sub_type = sub_type.upper()
        self.params = self._parse_params(params)
        self.canvas_size = canvas_size
        self.detect_regions = detect_regions or []
        self.frame_size = frame_size
        self.alert_cooldown = alert_cooldown
        self.trackers = {}
        self.region_polygons = self._build_region_polygons()
        self.cross_line = self._build_cross_line()

        # cross_line 没配出来，CROSSCOUNT/CROSSSTAT 就永远拿不到 side、永远不会计数——
        # 排查"一直是 0"最先要看的就是这条，不打印的话现象跟"配了线但没人穿过"完全
        # 分不清，只能去翻 detectPoints/canvas_size 猜
        if self.sub_type in ('CROSSCOUNT', 'CROSSSTAT') and self.cross_line is None:
            print(f"[WARN] {self.sub_type}: cross_line 未配置成功（canvas_size={self.canvas_size!r}, "
                  f"detect_regions={self.detect_regions!r}），需要在 detectPoints 里配置一个"
                  f"至少含 2 个点的区域，取前两个点作为计数线端点——本实例将永远不会计数")

        if self.sub_type == 'FACERECOGNITION':
            # 人脸库后台刷新线程是进程级单例（start_gallery_refresh 内部保证重复调用
            # 安全），在这里启动而不是等第一次 _analyze_facerecognition 调用，让人脸库
            # 尽早开始加载，不用等到画面里出现第一张脸才开始拉取/计算。
            # insightface_weight 是同一个算法 detection 步骤（framework=insightface）
            # 已经上传好的模型目录——两边用的是同一套 buffalo_l 权重，直接复用这个路径
            # 而不是让 face_gallery 自己走 insightface 默认缓存目录联网下载
            from ._face_gallery import start_gallery_refresh
            start_gallery_refresh(model_root=insightface_weight)

    @staticmethod
    def _parse_params(params: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Parse params from string or dict format.

        String format: "key1=value1,key2=value2"
        Dict format: {"key1": value1, "key2": value2} (backward compatible)
        """
        if isinstance(params, dict):
            return params
        if isinstance(params, str) and params.strip():
            parsed = {}
            for pair in params.split(','):
                pair = pair.strip()
                if '=' in pair:
                    key, value = pair.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    try:
                        if '.' in value:
                            parsed[key] = float(value)
                        else:
                            parsed[key] = int(value)
                    except ValueError:
                        parsed[key] = value
            return parsed
        return {}

    def _build_region_polygons(self) -> List[np.ndarray]:
        """Build scaled polygon arrays from canvas_size + detect_regions."""
        if not self.canvas_size or not self.detect_regions:
            return []
        if len(self.canvas_size) != 2:
            print(f"[WARN] canvas_size must be [w, h], got {self.canvas_size!r} — skipping regions")
            return []
        ref_w, ref_h = self.canvas_size
        w, h = self.frame_size
        polygons = []
        for region_pts in self.detect_regions:
            pts = [[int(p[0] / ref_w * w), int(p[1] / ref_h * h)] for p in region_pts]
            polygons.append(np.array(pts, dtype=np.int32))
        return polygons

    def _build_cross_line(self) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """CROSSCOUNT 用的计数线：取 detect_regions 第一个区域的前两个点，按 canvas_size
        缩放到帧坐标系。复用 detectPoints 字段而不是新增配置项——多于两个点时其余点被忽略。"""
        if not self.canvas_size or not self.detect_regions:
            return None
        if len(self.canvas_size) != 2:
            return None
        pts = self.detect_regions[0]
        if len(pts) < 2:
            return None
        ref_w, ref_h = self.canvas_size
        w, h = self.frame_size
        p1 = (pts[0][0] / ref_w * w, pts[0][1] / ref_h * h)
        p2 = (pts[1][0] / ref_w * w, pts[1][1] / ref_h * h)
        return p1, p2

    def _is_point_in_region(self, point: Tuple[float, float]) -> bool:
        """Return True if point falls inside any of the defined regions (or if none defined)."""
        if not self.region_polygons:
            return True
        return any(
            cv2.pointPolygonTest(poly, point, False) >= 0
            for poly in self.region_polygons
        )

    def update(self, track_id: int, box: np.ndarray,
               all_track_boxes: Optional[Dict[int, np.ndarray]] = None,
               class_name: Optional[str] = None,
               keypoints: Optional[np.ndarray] = None,
               embedding: Optional[np.ndarray] = None,
               face_attrs: Optional[Dict[str, Any]] = None,
               plate_color: Optional[str] = None) -> Optional[Dict[str, Any]]:
        current_time = time.time()
        center = self._get_box_center(box)

        if track_id not in self.trackers:
            self.trackers[track_id] = {
                'positions': deque(maxlen=30),
                'kp_positions': deque(maxlen=30),
                'box_dims': deque(maxlen=30),
                'keypoints': None,
                'start_time': current_time,
                'alert_sent': False,
                'in_region': False,
                'leave_start_time': None,
                'last_seen': current_time
            }

        tracker = self.trackers[track_id]
        tracker['positions'].append((current_time, center))
        tracker['keypoints'] = keypoints
        # kp_positions：用髋部关键点中点代替框中心的位置历史，供 FIGHT/CLIMB/MOTION/SLEEP
        # 在有可信关键点时使用（比框中心更抗噪、更贴近身体真实位置，比如弯腰/伸手时框会
        # 变形、框中心随之偏移，但髋部中点基本不受影响）。没有可信关键点时这个 deque 就
        # 一直是空的，各处逻辑会自动退回用 positions（框中心）。
        kp_center = _hip_center(keypoints)
        if kp_center is not None:
            tracker['kp_positions'].append((current_time, kp_center))
        # box_dims：框的宽高历史，专门给 FIGHT 的"扭打"判断用——跟 kp_positions 反过来，
        # 这里要的恰恰是 activity/straightness 特意排除掉的"框因为肢体动作剧烈变形"这个
        # 噪声本身：近身缠斗时两人贴在一起、脚下几乎不挪动（髋部位移小，activity 天然
        # 测不出剧烈运动），但拉扯/推搡会让框的宽高剧烈跳动，这是 hip-based 指标看不到
        # 但确实能反映"在打"的独立信号，见 _estimate_shape_jitter/_find_fighting_pairs。
        tracker['box_dims'].append((current_time, float(box[2] - box[0]), float(box[3] - box[1])))
        tracker['last_seen'] = current_time

        if self.sub_type == 'STAY':
            return self._analyze_stay(track_id, tracker, current_time, center)

        elif self.sub_type == 'LEAVE':
            return self._analyze_leave(track_id, tracker, current_time, center)

        elif self.sub_type == 'COUNT':
            return self._analyze_count(all_track_boxes, current_time)

        elif self.sub_type == 'AREA':
            return self._analyze_area(track_id, tracker, current_time, center, class_name, plate_color)

        elif self.sub_type == 'FALL':
            return self._analyze_fall(track_id, tracker, current_time, box)

        elif self.sub_type == 'CLIMB':
            return self._analyze_climb(track_id, tracker, current_time, center, box)

        elif self.sub_type == 'FIGHT':
            # FIGHT 是全局行为，需要比较多个目标间的相对距离和运动速度，无法在单个目标
            # 的每帧回调里独立判断。这里只负责累积位置历史（已在上面完成），真正的判断
            # 由 _advanced.py 在每帧所有目标都调用过 update() 之后，统一调用 check_fight()。
            return None

        elif self.sub_type == 'CROSSCOUNT':
            return self._analyze_crosscount(track_id, tracker, current_time, center)

        elif self.sub_type == 'CROSSSTAT':
            return self._analyze_crossstat(track_id, tracker, current_time, center)

        elif self.sub_type == 'MOTION':
            return self._analyze_motion(track_id, tracker, current_time, center, box)

        elif self.sub_type == 'SLEEP':
            return self._analyze_sleep(track_id, tracker, current_time, center, box)

        elif self.sub_type == 'FACERECOGNITION':
            return self._analyze_facerecognition(track_id, tracker, current_time, center, embedding, face_attrs)

        return None

    def update_missing(self, track_id: int) -> Optional[Dict[str, Any]]:
        """Called for a previously tracked target that produced no detection at all this
        frame (e.g. it left the camera's field of view entirely). Only meaningful for
        LEAVE — treated the same as the target being outside every detect region."""
        tracker = self.trackers.get(track_id)
        if tracker is None or self.sub_type != 'LEAVE':
            return None

        current_time = time.time()
        tracker['last_seen'] = current_time
        return self._analyze_leave(track_id, tracker, current_time, center=None, missing=True)

    def _get_box_center(self, box: np.ndarray) -> Tuple[float, float]:
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def _analyze_stay(self, track_id: int, tracker: Dict, current_time: float,
                      center: Tuple[float, float]) -> Optional[Dict]:
        # duration_thresh: 事件持续时长（秒）
        #
        # 可选配置 detectPoints 把判断范围限定在某个区域内（比如只在门口/柜台区域判断
        # 徘徊），不配置则整个画面都判断——跟 MOTION/SLEEP/CLIMB 是同一个模式。用的是
        # "进入区域后持续停留 duration_thresh 秒"，不是"这个目标从被检测到起总共存在
        # 了多久"：目标离开区域会重置计时，重新进入区域要重新计时，不会累加之前在
        # 区域外的时长，也不会因为一直被追踪着（哪怕早就走出了区域）而持续误报。
        duration_thresh = self.params.get('duration_thresh',
                           self.params.get('duration', 5))
        # recovery_duration_thresh：跟 duration_thresh 是同一套机制，只是反过来用在
        # "已经告警了，什么时候才算真正恢复正常"这个方向上——离开区域需要持续满足
        # recovery_duration_thresh 秒才会真正发出 level=0 的恢复通知，而不是一离开
        # 区域（哪怕只是检测抖动/短暂被遮挡走出区域边缘又立刻回来）就立刻恢复，导致
        # 告警/恢复来回跳。默认 0，即保持"立刻恢复"行为，不配置不受影响。
        recovery_duration_thresh = self.params.get('recovery_duration_thresh', 0)

        if len(tracker['positions']) < 2:
            return None

        tracker.setdefault('stay_start_time', None)
        tracker.setdefault('recovery_start_time', None)

        # 未配置 detectPoints 时 _is_point_in_region 恒为 True，等于整个画面都判断
        if not self._is_point_in_region(center):
            tracker['stay_start_time'] = None

            if not tracker['alert_sent']:
                tracker['recovery_start_time'] = None
                return None

            if tracker['recovery_start_time'] is None:
                tracker['recovery_start_time'] = current_time

            recovery_elapsed = current_time - tracker['recovery_start_time']
            if recovery_elapsed > recovery_duration_thresh:
                tracker['alert_sent'] = False
                tracker['recovery_start_time'] = None
                return {'type': 'STAY', 'track_id': track_id, 'level': 0}
            return None

        # 重新回到区域内，说明刚才的"离开"只是短暂波动，不是真的恢复，重置恢复计时
        tracker['recovery_start_time'] = None

        if tracker['stay_start_time'] is None:
            tracker['stay_start_time'] = current_time

        elapsed = current_time - tracker['stay_start_time']

        if elapsed > duration_thresh and not tracker['alert_sent']:
            tracker['alert_sent'] = True
            return {
                'type': 'STAY',
                'track_id': track_id,
                'duration': f"{elapsed:.2f}s",
                'duration_thresh': duration_thresh
            }

        return None

    def _analyze_leave(self, track_id: int, tracker: Dict, current_time: float,
                       center: Optional[Tuple[float, float]], missing: bool = False) -> Optional[Dict]:
        # duration_thresh: 事件持续时长（秒）
        # recovery_duration_thresh: 目标回到区域内后，需要持续满足这么久才真正判定
        # "已恢复"、发出 level=0 通知并允许下次离岗重新告警——避免刚回来一晃又走的
        # 抖动被误判成真的回来了。默认 0，即保持原有的"一回到区域内就立刻恢复"行为。
        duration_thresh = self.params.get('duration_thresh',
                           self.params.get('duration', 5))
        recovery_duration_thresh = self.params.get('recovery_duration_thresh', 0)

        # missing=True: 本帧完全没有检测到该目标（已脱离摄像头视野），等同于不在任何区域内
        in_region = False if missing else self._is_point_in_region(center)

        tracker.setdefault('recovery_start_time', None)

        was_in_region = tracker['in_region']
        tracker['in_region'] = in_region

        if not in_region and was_in_region:
            tracker['leave_start_time'] = current_time

        if in_region:
            if not tracker['alert_sent']:
                # 还没告警过，短暂离开又回来不需要经过恢复去抖，直接清空离岗计时
                tracker['leave_start_time'] = None
                tracker['recovery_start_time'] = None
                return None

            if tracker['recovery_start_time'] is None:
                tracker['recovery_start_time'] = current_time

            recovery_elapsed = current_time - tracker['recovery_start_time']
            if recovery_elapsed > recovery_duration_thresh:
                tracker['alert_sent'] = False
                tracker['leave_start_time'] = None
                tracker['recovery_start_time'] = None
                return {'type': 'LEAVE', 'track_id': track_id, 'level': 0}
            return None

        # 不在区域内：取消掉任何正在进行的恢复计时（还没真的恢复又走了，不能算数）
        tracker['recovery_start_time'] = None

        if tracker['leave_start_time']:
            elapsed = current_time - tracker['leave_start_time']
            if elapsed > duration_thresh and not tracker['alert_sent']:
                tracker['alert_sent'] = True
                return {
                    'type': 'LEAVE',
                    'track_id': track_id,
                    'duration': f"{elapsed:.2f}s",
                    'duration_thresh': duration_thresh
                }

        return None

    def _analyze_area(self, track_id: int, tracker: Dict, current_time: float,
                      center: Tuple[float, float], class_name: Optional[str] = None,
                      plate_color: Optional[str] = None) -> Optional[Dict]:
        # violation_labels: 分类违规类别列表，用 "|" 分隔（如 "no_helmet|no_vest"）。配置后，
        # AREA 不再只看目标是否进入检测区域，还要求该目标的分类结果命中此列表才触发告警——
        # 用于安全帽/反光衣等 PPE 未佩戴检测，逻辑仍是"进区域 + 命中条件就直接告警"，
        # 不做任何时长判断，只按 alert_cooldown 限流。不配置该参数则保持原有的纯区域判断。
        # 需要在这个 behavior 步骤之前先跑一个 classify 步骤，产出的分类结果通过 class_name 传入。
        #
        # plate_color（green/blue/yellow）是 _ocr_step 专用的车牌颜色识别结果，跟 class_name
        # 走同一个 violation_labels 列表——这样可以直接配置 "green" 来命中新能源车、或者
        # "green|沪A12345" 同时命中"任意绿牌"和"某个具体黑名单车牌号"，不需要为颜色单独加
        # 一套配置项。命中方式是"其一即可"（或关系），跟 class_name 完全对等。
        #
        # label_mode: blacklist（默认）/ whitelist，只在配置了 violation_labels 时才有意义。
        # blacklist 是原有行为——命中列表才算违规（如 no_helmet|no_vest：检测到未戴安全帽/
        # 未穿反光衣就告警）。whitelist 反过来——命中列表视为合规，没命中（含 class_name/
        # plate_color 为 None，即没跑 classify/ocr 步骤或没识别出结果）才算违规，用于"必须
        # 是某几类之一，否则告警"的场景（如只允许 green|blue 车牌通行，其余颜色一律告警）。
        violation_labels = self.params.get('violation_labels')
        label_mode = str(self.params.get('label_mode', 'blacklist')).lower()
        # recovery_duration_thresh：命中条件消失后需要持续满足这么久才真正判定恢复——
        # 避免目标在区域边缘/命中条件附近抖动导致恢复通知和告警来回跳。默认 0，即保持
        # 原有的"条件一消失就立刻恢复"行为。
        recovery_duration_thresh = self.params.get('recovery_duration_thresh', 0)

        in_region = self._is_point_in_region(center)
        tracker['in_region'] = in_region

        if violation_labels:
            labels = set(str(violation_labels).split('|'))
            label_hit = class_name in labels or plate_color in labels
            is_triggered = in_region and (not label_hit if label_mode == 'whitelist' else label_hit)
        else:
            is_triggered = in_region

        tracker.setdefault('recovery_start_time', None)

        if not is_triggered:
            if not tracker['alert_sent']:
                tracker['recovery_start_time'] = None
                return None

            if tracker['recovery_start_time'] is None:
                tracker['recovery_start_time'] = current_time

            recovery_elapsed = current_time - tracker['recovery_start_time']
            if recovery_elapsed > recovery_duration_thresh:
                tracker['alert_sent'] = False
                tracker['recovery_start_time'] = None
                return {
                    'type': 'AREA',
                    'track_id': track_id,
                    'level': 0
                }
            return None

        # 条件重新命中，说明刚才的"未命中"只是短暂波动，重置恢复计时
        tracker['recovery_start_time'] = None

        if not tracker['alert_sent'] or current_time - tracker.get('last_alert_time', 0) > self.alert_cooldown:
            tracker['alert_sent'] = True
            tracker['last_alert_time'] = current_time
            alert = {
                'type': 'AREA',
                'track_id': track_id
            }
            if class_name is not None:
                alert['class_name'] = class_name
            if plate_color is not None:
                alert['plate_color'] = plate_color
            return alert

        return None

    def _analyze_facerecognition(self, track_id: int, tracker: Dict, current_time: float,
                                 center: Tuple[float, float],
                                 embedding: Optional[np.ndarray],
                                 face_attrs: Optional[Dict[str, Any]] = None) -> Optional[Dict]:
        # match_thresh: 人脸库比对相似度阈值（余弦相似度，0~1），默认 0.45。这个 sub_type
        # 只在整个 detection 步骤用 framework=insightface（会给每个检测框带一个 'embedding'
        # 特征向量，见 _advanced.py 的 _face_detect_step）时才有意义——没有 embedding
        # 就直接跳过，不会崩，只是永远不会触发。
        #
        # blacklist: 姓名黑名单，用 "|" 分隔（如 "张三|李四"）。配置后，只有命中人脸库
        # 且姓名在这个名单里才告警——恢复成"只报特定关注对象"的老行为，"未知"/库里
        # 其他不在名单上的人一律不告警。不配置该参数则是默认行为：任何检测到的人脸
        # 都告警（门禁/出入口留痕场景：进来就要记一笔，而不是只记特定人）。
        #
        # 命中人脸库（Go 服务端维护的全局名单，见 _face_gallery.py）就在告警里写真实
        # 姓名 + similarity 相似度；人脸库里没有这个人（或者相似度没到 match_thresh、
        # 或者压根没配人脸库）就写 name="未知"，不带 similarity 字段——没有真实匹配
        # 对象，相似度数字没有意义，带一个"跟谁都不像"的数字出去反而容易让人误以为
        # 是跟某个具体身份的比对分数。
        #
        # face_attrs（性别/年龄）是 insightface 的模型包自带性别/年龄子模型时才有的
        # 附加信息（见 _face_detect_step），没有就是 None，告警里不会出现 gender/age
        # 字段，不影响是否触发告警——这两个字段纯粹是"顺带上报"，不参与比对判断。
        #
        # 可选配置 detectPoints 把识别范围限定在某个区域内（比如只在门禁通道识别），
        # 不配置则整个画面都识别，跟 MOTION/SLEEP 的可选区域限定是同一个模式。
        # recovery_duration_thresh：不再命中告警条件（脱离画面/离开区域/不在黑名单）
        # 之后，需要持续满足这么久才真正判定恢复——避免识别抖动（比如角度/光线导致
        # 某一帧突然识别失败）导致告警/恢复来回跳。默认 0，即保持原有的"条件一消失就
        # 立刻恢复"行为。这个去抖只影响告警的恢复通知，不影响下面 face_display_name/
        # confirmed_name 这两个供画面实时显示姓名用的字段——人确实不在了画面上就该
        # 立刻不显示名字，不需要跟着告警恢复一起去抖。
        recovery_duration_thresh = self.params.get('recovery_duration_thresh', 0)

        tracker.setdefault('recovery_start_time', None)

        in_region = False if embedding is None else self._is_point_in_region(center)

        if embedding is None or not in_region:
            tracker['face_display_name'] = None
            tracker['confirmed_name'] = None
            is_triggered = False
        else:
            match_thresh = self.params.get('match_thresh', 0.45)
            from ._face_gallery import match_face
            match = match_face(embedding, match_thresh)

            # 同一个 track_id 一旦命中过人脸库，就把姓名记在 confirmed_name 上：后续帧
            # 哪怕这一帧因为角度/光线相似度没到 match_thresh、match_face 返回 None，只要
            # 追踪器认为还是同一个人，就继续用这个记住的姓名而不是退回"未知"，避免真实
            # 姓名和"未知"来回闪烁。track 彻底离开时（上面的分支）才清空。
            if match is not None:
                name, score = match
                tracker['confirmed_name'] = name
            else:
                score = None
                name = tracker.get('confirmed_name') or "未知"

            # 供 _advanced.py 在画面上把识别出的姓名画在检测框上方用——跟下面的告警不是
            # 一回事：告警受 alert_cooldown 限流，冷却期内这里会直接 return None，但画面
            # 上应该一直显示"当前追踪到的是谁"，不能因为跳过了告警就跟着消失。"未知"
            # （包括还没 confirmed_name 的情况）不显示在框上，跟告警 data 里"未知不带
            # gender/age"是同一个"没识别出人就别附加信息"的原则。
            tracker['face_display_name'] = name if name != "未知" else None

            blacklist = self.params.get('blacklist')
            is_triggered = name in set(str(blacklist).split('|')) if blacklist else True

        if not is_triggered:
            if not tracker['alert_sent']:
                tracker['recovery_start_time'] = None
                return None

            if tracker['recovery_start_time'] is None:
                tracker['recovery_start_time'] = current_time

            recovery_elapsed = current_time - tracker['recovery_start_time']
            if recovery_elapsed > recovery_duration_thresh:
                tracker['alert_sent'] = False
                tracker['recovery_start_time'] = None
                return {'type': 'FACERECOGNITION', 'track_id': track_id, 'level': 0}
            return None

        # 条件重新命中，重置恢复计时
        tracker['recovery_start_time'] = None

        if not tracker['alert_sent'] or current_time - tracker.get('last_alert_time', 0) > self.alert_cooldown:
            tracker['alert_sent'] = True
            tracker['last_alert_time'] = current_time
            alert = {
                'type': 'FACERECOGNITION',
                'track_id': track_id,
                'name': name,
            }
            # gender/age 只在真正命中人脸库时才带上——"未知"（没识别出具体是谁）
            # 附加性别/年龄没有意义，反而容易让人误以为这两个字段对应某个真实身份
            if match is not None:
                if score is not None:
                    alert['similarity'] = round(score, 4)
                if face_attrs:
                    if 'gender' in face_attrs:
                        alert['gender'] = face_attrs['gender']
                    if 'age' in face_attrs:
                        alert['age'] = face_attrs['age']
            return alert

        return None

    def _analyze_fall(self, track_id: int, tracker: Dict, current_time: float,
                      box: np.ndarray) -> Optional[Dict]:
        # height_drop_thresh: 相对最近站立高度的下降比例阈值——判定"横躺"的核心可调
        # 参数，数值越大越容易触发（要求的下降幅度越小）。默认 0.65（原 0.6，放宽一档）。
        # 姿态层面的判断固定使用内部常量：有可信姿态关键点时看躯干（肩部中点->髋部
        # 中点）相对竖直方向的夹角是否 >= _FALL_SPINE_ANGLE_THRESH（默认 40 度，原 45），
        # 没有可信关键点时退回宽高比是否 > _FALL_RATIO_THRESH（默认 1.2，原 1.3）；这两个
        # 阈值不再对外暴露成配置项——姿态层面的判断标准在绝大多数场景下不需要用户
        # 再单独调，height_drop_thresh 这一道门槛两条路径都必须同时满足。
        # duration_thresh: 摔倒姿态需要持续的时长（秒）
        # recovery_grace: 判定为"已恢复站立"前的容忍时长（秒）。倒地现场经常有遮挡（家具、
        # 施救者靠近、姿态变化导致检测框抖动），如果任意一帧不符合"横躺"特征就立刻重置
        # 摔倒计时，容易在噪声下始终攒不够 duration_thresh 而漏报。这个去抖同样依赖追踪器
        # 在框形状抖动/短暂遮挡时仍能保持同一个 track_id（如 DeepSort 的外观重识别）——
        # 否则没有把握说"几帧后看起来站起来的还是同一个人"，去抖反而会掩盖真实的恢复站立。
        height_drop_thresh = self.params.get('height_drop_thresh', 0.65)
        duration_thresh = self.params.get('duration_thresh',
                           self.params.get('duration', 1))
        recovery_grace = self.params.get('recovery_grace', 1.5)

        x1, y1, x2, y2 = box
        width, height = float(x2 - x1), float(y2 - y1)
        if height <= 0:
            return None
        aspect_ratio = width / height

        # 排查"一直不告警"用：stand_height 只在这个 track_id 第一次出现时按当前帧高度
        # 初始化一次——如果这个目标第一次被检测/追踪到的时候就已经是倒地姿态（比如
        # 视频本身就是从倒地那一刻开始、或者站立阶段没能稳定追踪上），基线会被錯误地
        # 定得很低，后面 height_drop_thresh 的"相对下降"永远也满足不了，FALL 就会
        # 一直是 0 behaviors。这条日志只在初始化那一帧打一次，不会刷屏。
        is_new_track = 'stand_height' not in tracker
        tracker.setdefault('stand_height', height)
        tracker.setdefault('fall_start_time', None)
        tracker.setdefault('fallen', False)
        tracker.setdefault('stand_since_time', None)

        if is_new_track:
            _debug(f"FALL track_id={track_id}: 初始化 stand_height={height:.1f}px"
                   f"（第一次看到该目标时的框高度，作为后续判断'高度是否下降'的站立基线；"
                   f"如果这一帧其实已经是倒地/蹲下姿态，这个基线会不准）")

        spine_angle = _spine_angle_from_vertical(tracker.get('keypoints'))
        posture_lying = spine_angle >= _FALL_SPINE_ANGLE_THRESH if spine_angle is not None \
            else aspect_ratio > _FALL_RATIO_THRESH

        is_lying = posture_lying and height < tracker['stand_height'] * height_drop_thresh

        if posture_lying:
            # 排查用：只在"姿态看起来像横躺"这个相对少见的时刻打印，避免每帧都刷屏。
            # 用来区分到底是姿态判断没过（posture_lying 从来没为 True，不会走到这里）
            # 还是姿态判断过了但 height_drop_thresh 这道相对高度下降的门槛没过。
            _debug(f"FALL track_id={track_id}: posture_lying=True "
                   f"(spine_angle={spine_angle}, spine_angle_thresh={_FALL_SPINE_ANGLE_THRESH}, "
                   f"aspect_ratio={aspect_ratio:.2f}, ratio_thresh={_FALL_RATIO_THRESH}), "
                   f"height={height:.1f}px, stand_height={tracker['stand_height']:.1f}px, "
                   f"需要 height < {tracker['stand_height'] * height_drop_thresh:.1f}px "
                   f"(height_drop_thresh={height_drop_thresh}) -> is_lying={is_lying}")

        if not is_lying:
            # 未处于摔倒姿态：缓慢跟踪站立参考高度
            tracker['stand_height'] = max(height, tracker['stand_height'] * 0.98)

            if tracker['stand_since_time'] is None:
                tracker['stand_since_time'] = current_time
            elif current_time - tracker['stand_since_time'] > recovery_grace:
                # 容忍期已过，判定已恢复站立：重置摔倒计时；若此前已摔倒，同时重置
                # alert_sent 以便下一次摔倒可以重新触发告警，并上报一次 level=0 的
                # 恢复事件，让 goserver 端把这条告警标记为已恢复
                tracker['fall_start_time'] = None
                if tracker['fallen']:
                    tracker['fallen'] = False
                    tracker['alert_sent'] = False
                    return {
                        'type': 'FALL',
                        'track_id': track_id,
                        'level': 0
                    }
            return None

        tracker['stand_since_time'] = None

        if tracker['fall_start_time'] is None:
            tracker['fall_start_time'] = current_time

        elapsed = current_time - tracker['fall_start_time']

        # 排查用：is_lying 已经是 True（姿态+高度下降都判定为倒地），只是还没攒够
        # duration_thresh，跟"posture_lying=True 但 height_drop_thresh 没过"是两个
        # 完全不同的阶段，分开打印方便定位到底卡在哪一步
        _debug(f"FALL track_id={track_id}: is_lying=True, "
               f"elapsed={elapsed:.2f}s, duration_thresh={duration_thresh}s")

        if elapsed > duration_thresh and not tracker['alert_sent']:
            tracker['alert_sent'] = True
            tracker['fallen'] = True
            return {
                'type': 'FALL',
                'track_id': track_id,
                'duration': f"{elapsed:.2f}s",
                'duration_thresh': duration_thresh
            }

        return None

    def _analyze_climb(self, track_id: int, tracker: Dict, current_time: float,
                       center: Tuple[float, float], box: np.ndarray) -> Optional[Dict]:
        # rise_thresh: 判定为攀爬所需的上升幅度，以目标框高度的倍数表示
        # duration_thresh: 用于回溯上升幅度的时间窗口（秒）
        # leave_grace: 短暂离开检测区域（检测框抖动、被围栏/墙体短暂遮挡等）的容忍时长（秒），
        # 超过该时长才真正判定为离开、重置攀爬状态。这个去抖依赖追踪器在短暂遮挡后仍能把
        # 目标识别为同一个 track_id（例如 DeepSort 的外观重识别）——如果用的是纯质心追踪，
        # 遮挡重新出现时很可能已经换了一个新 track_id/甚至是另一个人，此时再去做去抖反而
        # 会把"新目标"误判成"原目标还在攀爬"，所以只在有 DeepSort 之类的追踪器时才安全。
        # 攀爬指目标在围栏/墙体等检测区域内持续向上移动，因此必须配置 detectPoints 划定该区域
        rise_thresh = self.params.get('rise_thresh', 0.35)
        duration_thresh = self.params.get('duration_thresh',
                           self.params.get('duration', 2))
        leave_grace = self.params.get('leave_grace', 1.5)

        x1, y1, x2, y2 = box
        height = float(y2 - y1)
        if height <= 0:
            return None

        in_region = self._is_point_in_region(center)
        tracker.setdefault('climb_leave_time', None)

        if not in_region:
            if tracker['climb_leave_time'] is None:
                tracker['climb_leave_time'] = current_time
            elif current_time - tracker['climb_leave_time'] > leave_grace:
                # 容忍期已过，判定为离开：重置攀爬状态，允许下次进入区域后重新检测和
                # 告警；若此前已告警，上报一次 level=0 的恢复事件
                if tracker['alert_sent']:
                    tracker['alert_sent'] = False
                    return {
                        'type': 'CLIMB',
                        'track_id': track_id,
                        'level': 0
                    }
            return None

        tracker['climb_leave_time'] = None

        # 有可信关键点时用髋部中点的历史轨迹代替框中心：攀爬时人体经常屈膝/伸手抓握，
        # 框的高度和中心会跟着姿态变化抖动，髋部中点更能反映身体真实的垂直位移
        kp_positions = tracker.get('kp_positions')
        use_kp = kp_positions is not None and len(kp_positions) >= 2
        positions_to_search = kp_positions if use_kp else tracker['positions']
        current_point = kp_positions[-1][1] if use_kp else center

        # 在位置历史中找到 duration_thresh 秒之前（或最早可用）的位置作为攀爬起点参考
        ref_point = None
        for ts, pos in positions_to_search:
            if current_time - ts <= duration_thresh:
                ref_point = pos
                break
        if ref_point is None:
            return None

        # 图像坐标系 y 值减小代表目标向上移动
        rise = ref_point[1] - current_point[1]
        is_climbing = rise > height * rise_thresh

        if is_climbing and not tracker['alert_sent']:
            tracker['alert_sent'] = True
            return {
                'type': 'CLIMB',
                'track_id': track_id,
                'rise': f"{rise:.1f}px",
                'rise_thresh': rise_thresh
            }

        return None

    def _cross_line_side(self, center: Tuple[float, float]) -> Optional[int]:
        """给定一个点，返回它在 self.cross_line 的哪一侧（+1/-1），落在死区
        （margin）内或者没配 cross_line 时返回 None。CROSSCOUNT 和 CROSSSTAT
        都是"判断目标有没有穿过同一条线"这同一个几何计算，抽出来共用，避免
        两份独立实现各写一遍、后续改死区/穿线判定逻辑还要改两处。"""
        if self.cross_line is None:
            return None

        (x1, y1), (x2, y2) = self.cross_line
        line_len = float(np.hypot(x2 - x1, y2 - y1))
        if line_len <= 0:
            return None

        margin = self.params.get('margin', 5)
        # 点到有向线段 (x1,y1)->(x2,y2) 的带符号距离；符号代表在线的哪一侧
        cross = (x2 - x1) * (center[1] - y1) - (y2 - y1) * (center[0] - x1)
        distance = cross / line_len

        if abs(distance) <= margin:
            # 落在死区内，忽略，防止贴线抖动触发误判
            return None
        return 1 if distance > 0 else -1

    def _analyze_crosscount(self, track_id: int, tracker: Dict, current_time: float,
                            center: Tuple[float, float]) -> Optional[Dict]:
        """CROSSCOUNT：只做"顺行/逆行累计数超限就实时报警"，不做周期统计上报——
        周期统计已经拆分到 CROSSSTAT 这个独立的 sub_type 里（两者可以配置同一条
        detectPoints 计数线，各自独立部署、互不影响）。

        margin/reverse 见 _cross_line_side；cc_alarm/cc_reset/cc_up_max/cc_down_max
        见 _check_crosscount_alarm。
        """
        side = self._cross_line_side(center)
        if side is None:
            return None

        crosscount_state = self._get_crosscount_alarm_state()
        prev_side = tracker.get('cross_side')
        tracker['cross_side'] = side

        if prev_side is None or prev_side == side:
            return None

        reverse = bool(self.params.get('reverse', 0))
        crossed_to_positive = prev_side < 0 and side > 0
        direction = ('out' if crossed_to_positive else 'in') if reverse else \
                    ('in' if crossed_to_positive else 'out')

        crosscount_state['alarm_count_in' if direction == 'in' else 'alarm_count_out'] += 1

        return self._check_crosscount_alarm(crosscount_state, current_time)

    def _get_crosscount_alarm_state(self) -> Dict:
        return self.trackers.setdefault('crosscount_alarm', {
            'alarm_count_in': 0, 'alarm_count_out': 0,
            'up_alert_sent': False, 'down_alert_sent': False,
            'up_last_alert_time': 0.0, 'down_last_alert_time': 0.0,
        })

    def _check_crosscount_alarm(self, crosscount_state: Dict, current_time: float) -> Optional[Dict]:
        """cc_alarm: 是否开启实时超限报警（1 开启 0 不开启，默认 1）。开启后，顺行
        （对应 cc_up_max）或逆行（对应 cc_down_max）任一方向的累计穿越数达到各自
        阈值就立即报警。

        cc_up_max / cc_down_max: 顺行/逆行累计数报警阈值，默认 20，达到即报警（>=）。
        cc_reset: 报警后是否重置累计数（1 开启 0 不开启，默认 1）。开启则报警后该方向
        的 alarm_count 清零，重新从 0 累计到下次报警；不开启则 alarm_count 保持只增不减，
        后续每次穿越都还会满足阈值条件，这时靠 alert_cooldown 限流重复报警，而不是每次
        穿越都发一条一样的报警。
        """
        cc_alarm = bool(self.params.get('cc_alarm', 1))
        if not cc_alarm:
            return None

        cc_up_max = self.params.get('cc_up_max', 20)
        cc_down_max = self.params.get('cc_down_max', 20)
        cc_reset = bool(self.params.get('cc_reset', 1))

        if crosscount_state['alarm_count_in'] >= cc_up_max:
            direction, count = 'up', crosscount_state['alarm_count_in']
        elif crosscount_state['alarm_count_out'] >= cc_down_max:
            direction, count = 'down', crosscount_state['alarm_count_out']
        else:
            return None

        sent_key = 'up_alert_sent' if direction == 'up' else 'down_alert_sent'
        last_time_key = 'up_last_alert_time' if direction == 'up' else 'down_last_alert_time'

        if (crosscount_state.get(sent_key) and
                current_time - crosscount_state.get(last_time_key, 0) <= self.alert_cooldown):
            return None

        crosscount_state[sent_key] = True
        crosscount_state[last_time_key] = current_time

        alert = {
            'type': 'CROSSCOUNT_ALARM',
            'direction': direction,
            'count': count,
            'cc_up_max': cc_up_max,
            'cc_down_max': cc_down_max,
        }

        if cc_reset:
            crosscount_state['alarm_count_in'] = 0
            crosscount_state['alarm_count_out'] = 0
            crosscount_state['up_alert_sent'] = False
            crosscount_state['down_alert_sent'] = False

        return alert

    def _analyze_crossstat(self, track_id: int, tracker: Dict, current_time: float,
                           center: Tuple[float, float]) -> Optional[Dict]:
        """CROSSSTAT：只负责累计 count_in/count_out，不做任何告警判断——按
        duration_thresh 秒为周期的统计上报见 check_crossstat_report()。是从
        CROSSCOUNT 拆出来的纯统计部分，跟 CROSSCOUNT 的告警逻辑完全独立
        （即使同一条 detectPoints 线上两个 sub_type 都配了，也是各自独立的
        BehaviorAnalyzer 实例，互不影响）。

        margin/reverse 见 _cross_line_side。
        """
        side = self._cross_line_side(center)
        if side is None:
            return None

        crossstat_state = self._get_crossstat_state(current_time)
        prev_side = tracker.get('cross_side')
        tracker['cross_side'] = side

        if prev_side is None:
            # 排查用：这个 track_id 第一次算出 side，只是"记录初始位置"，不算穿线。
            # 如果一直看不到下面"穿线"的打印，先确认这里打出来的 side 有没有随着
            # 目标真实移动而变化——如果 side 一直不变，通常是线的方向/margin 配置
            # 跟画面实际不匹配，或者目标压根没有真的跨过这条线的两侧。
            _debug(f"CROSSSTAT track_id={track_id}: 首次记录 side={side}, "
                 f"center={center}, cross_line={self.cross_line}, margin={self.params.get('margin', 5)}")
            return None
        if prev_side == side:
            return None

        reverse = bool(self.params.get('reverse', 0))
        crossed_to_positive = prev_side < 0 and side > 0
        direction = ('out' if crossed_to_positive else 'in') if reverse else \
                    ('in' if crossed_to_positive else 'out')

        crossstat_state['count_in' if direction == 'in' else 'count_out'] += 1
        _debug(f"CROSSSTAT track_id={track_id}: 穿线 {prev_side}->{side}, "
               f"direction={direction}, count_in={crossstat_state['count_in']}, "
               f"count_out={crossstat_state['count_out']}")
        return None

    def _get_crossstat_state(self, current_time: float) -> Dict:
        return self.trackers.setdefault('crossstat', {
            'count_in': 0, 'count_out': 0, 'window_start_time': current_time
        })

    def check_crossstat_report(self, current_time: float) -> Optional[Dict]:
        """CROSSSTAT 按 duration_thresh 秒为一个周期汇总上报，而不是每次穿越都单独
        上报：攒够一个周期后，把这个周期里的 count_in/count_out 一次性上报，然后清零、
        开始下一个周期（哪怕这个周期一次穿越都没有，也会上报 0/0，代表"统计完毕"）。

        需要在每帧都调用，不管这帧有没有检测到目标——否则周期结束的那一刻画面里刚好
        没有人，这个周期就永远报不出去，只能等下一个人出现才会被发现"已经超时"。
        """
        duration_thresh = self.params.get('duration_thresh', self.params.get('duration', 180))
        crossstat_state = self._get_crossstat_state(current_time)

        elapsed = current_time - crossstat_state['window_start_time']
        if elapsed < duration_thresh:
            return None

        count_in = crossstat_state['count_in']
        count_out = crossstat_state['count_out']

        report = {
            'type': 'CROSSSTAT',
            # 周期上报本身不是"检测到异常"，显式给 0（而不是 build_alert 默认的 1=
            # 故障）—— _handle_alerts 靠这个字段把它分进 recovered_items，走
            # send("alert", recovered_items, level=0)：落 alert_log 供历史页查看，
            # 但不会触发邮件/钉钉/企微那套故障通知
            'level': 0,
            'count_in': count_in,
            'count_out': count_out,
            'duration': f"{elapsed:.1f}s",
            # 给人看的一句话摘要，直接拼进通知文案（邮件/钉钉/企微）里用，不用下游
            # 再拿 duration/count_in/count_out 自己拼句子
            'description': f"{elapsed:.0f}秒内检测到进{count_in}人、出{count_out}人",
            # 本地人流量统计落库（见 _traffic_store.py）要精确的窗口起止时间，
            # 而不是上面这个只给人看的 "180.0s" 字符串
            'window_start': crossstat_state['window_start_time'],
            'window_end': current_time,
        }
        crossstat_state['count_in'] = 0
        crossstat_state['count_out'] = 0
        crossstat_state['window_start_time'] = current_time
        return report

    def check_occlusion(self, frame: np.ndarray, current_time: float) -> Optional[Dict]:
        """BASE：检测摄像头画面是否被遮挡（镜头被布/纸挡住、被喷漆/贴纸糊住等），
        不依赖任何目标检测——直接分析原始画面本身，是否配置 detection 步骤都能用
        （典型用法就是 steps 里只有一个 subType=BASE 的 behavior 步骤，没有 detection）。

        用 Laplacian 方差衡量画面"细节/清晰度"：镜头被完全遮挡时，画面会变得接近
        一片纯色，Laplacian 方差会骤降。用相对阈值（跟这个摄像头自己平时的基线比，
        而不是一个固定绝对值）而不是绝对阈值，是因为不同摄像头/场景本身的正常细节
        水平差异很大（对着一堵白墙 vs 对着热闹的街道，方差天差地别），固定绝对阈值
        没法同时适配。基线用滑动平均慢慢更新，且只在"当前没被判定为遮挡"时才更新，
        避免遮挡发生时基线被一起拖低，导致遮挡持续存在也测不出来。

        ratio_thresh: 当前方差低于基线的这个比例就视为疑似遮挡，默认 0.4
        duration_thresh: 疑似遮挡状态需要持续多久才真正告警（秒），默认 5，
                        避免手从镜头前一晃而过这种瞬时遮挡被误判
        baseline_alpha: 基线滑动平均的更新速率，默认 0.05（较慢），让基线能跟着
                        光照的缓慢变化（比如白天到夜晚）自然调整，又不会被短期
                        波动带偏
        recovery_duration_thresh: 遮挡消失后需要持续满足这么久才真正判定恢复，
                        默认 0（条件一消失就立刻恢复），避免遮挡物短暂晃动导致
                        告警/恢复来回跳
        """
        ratio_thresh = self.params.get('ratio_thresh', 0.4)
        duration_thresh = self.params.get('duration_thresh', self.params.get('duration', 5))
        baseline_alpha = self.params.get('baseline_alpha', 0.05)
        recovery_duration_thresh = self.params.get('recovery_duration_thresh', 0)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        state = self.trackers.setdefault('occlusion', {
            'baseline': None,
            'occlusion_start_time': None,
            'alert_sent': False,
            'last_alert_time': 0.0,
            'recovery_start_time': None,
        })

        if state['baseline'] is None:
            state['baseline'] = max(variance, 1e-3)

        is_occluded_now = variance < state['baseline'] * ratio_thresh

        if not is_occluded_now:
            state['baseline'] = (1 - baseline_alpha) * state['baseline'] + baseline_alpha * max(variance, 1e-3)
            state['occlusion_start_time'] = None

            if not state['alert_sent']:
                state['recovery_start_time'] = None
                return None

            if state['recovery_start_time'] is None:
                state['recovery_start_time'] = current_time

            recovery_elapsed = current_time - state['recovery_start_time']
            if recovery_elapsed > recovery_duration_thresh:
                state['alert_sent'] = False
                state['recovery_start_time'] = None
                return {'type': 'BASE', 'level': 0}
            return None

        # 条件重新命中（仍处于遮挡状态），重置恢复计时
        state['recovery_start_time'] = None

        if state['occlusion_start_time'] is None:
            state['occlusion_start_time'] = current_time

        elapsed = current_time - state['occlusion_start_time']
        if elapsed > duration_thresh and (
            not state['alert_sent'] or current_time - state['last_alert_time'] > self.alert_cooldown
        ):
            state['alert_sent'] = True
            state['last_alert_time'] = current_time
            return {
                'type': 'BASE',
                'duration': f"{elapsed:.1f}s",
                'duration_thresh': duration_thresh,
                'variance': round(variance, 2),
                'baseline': round(state['baseline'], 2)
            }

        return None

    def _analyze_motion(self, track_id: int, tracker: Dict, current_time: float,
                        center: Tuple[float, float], box: np.ndarray) -> Optional[Dict]:
        # move_thresh: 判定为"静止"所需的最大活动量（活动量 = 近期路径长度/目标框高度/秒，
        # 复用 FIGHT 里的 _estimate_motion，越接近 0 说明基本没有移动；计算窗口固定为
        # _MOTION_WINDOW，不再对外暴露）
        # duration_thresh: 静止状态需要持续的时长（秒）
        move_thresh = self.params.get('move_thresh', 0.15)
        duration_thresh = self.params.get('duration_thresh',
                           self.params.get('duration', 5))
        # recovery_duration_thresh：离开区域或者重新开始移动后，需要持续满足这么久
        # 才真正判定恢复——避免刚好在静止边界附近来回抖动（活动量在 move_thresh 上下
        # 浮动）导致告警/恢复来回跳。默认 0，即保持原有的"条件一消失就立刻恢复"行为。
        recovery_duration_thresh = self.params.get('recovery_duration_thresh', 0)

        tracker.setdefault('motion_start_time', None)
        tracker.setdefault('recovery_start_time', None)

        # 未配置 detectPoints 时 _is_point_in_region 恒为 True，等于整个画面都判断
        in_region = self._is_point_in_region(center)
        is_static = None
        if in_region:
            activity, _ = self._estimate_motion(track_id, box, current_time, _MOTION_WINDOW)
            is_static = activity <= move_thresh

        if not in_region or not is_static:
            # 离开区域，或者已经重新开始移动：两种情况都算"静止条件不再满足"，
            # 统一走恢复去抖逻辑
            tracker['motion_start_time'] = None

            if not tracker['alert_sent']:
                tracker['recovery_start_time'] = None
                return None

            if tracker['recovery_start_time'] is None:
                tracker['recovery_start_time'] = current_time

            recovery_elapsed = current_time - tracker['recovery_start_time']
            if recovery_elapsed > recovery_duration_thresh:
                tracker['alert_sent'] = False
                tracker['recovery_start_time'] = None
                return {'type': 'MOTION', 'track_id': track_id, 'level': 0}
            return None

        # 条件重新满足（还在区域内且静止），重置恢复计时
        tracker['recovery_start_time'] = None

        if tracker['motion_start_time'] is None:
            tracker['motion_start_time'] = current_time

        elapsed = current_time - tracker['motion_start_time']

        if elapsed > duration_thresh and not tracker['alert_sent']:
            tracker['alert_sent'] = True
            return {
                'type': 'MOTION',
                'track_id': track_id,
                'duration': f"{elapsed:.2f}s",
                'duration_thresh': duration_thresh
            }

        return None

    def _analyze_sleep(self, track_id: int, tracker: Dict, current_time: float,
                       center: Tuple[float, float], box: np.ndarray) -> Optional[Dict]:
        # height_drop_thresh: 相对最近"清醒"参考高度的下降比例阈值，用于识别伏案/低头等
        # 睡岗常见姿态——头部关键点不可信时的最后一道后备判断依据
        # head_drop_thresh: 鼻子相对肩部的垂直位置（用肩部-髋部距离归一化），有可信的鼻子/
        # 肩部/髋部关键点时优先用这个判断"头部伏在桌面上"——正常抬头时鼻子在肩部上方，
        # 该值为负；低头到肩膀水平或更低时趋近 0，见 _head_drop_ratio。这个信号跟内部固定的
        # 躯干角度阈值（_SLEEP_SPINE_ANGLE_THRESH）是"或"的关系：只要其一命中就算 is_slumped，
        # 因为两者覆盖的是两种不同的伏案姿势（整个上半身前倾 vs 只是低头）
        # move_thresh: 判定为"基本不动"的活动量阈值，复用 MOTION 的逻辑（计算窗口固定为
        # _SLEEP_WINDOW，不再对外暴露）
        # duration_thresh: 姿态下降 + 基本不动 需要同时持续的时长（秒）。睡岗比摔倒/单纯静止
        # 需要更长的确认时间才能降低误报（短暂低头刷手机不算），默认给了比 FALL/MOTION 更
        # 保守的值。
        height_drop_thresh = self.params.get('height_drop_thresh', 0.8)
        head_drop_thresh = self.params.get('head_drop_thresh', -0.15)
        move_thresh = self.params.get('move_thresh', 0.2)
        duration_thresh = self.params.get('duration_thresh',
                           self.params.get('duration', 120))
        # recovery_duration_thresh：离开岗位区域或者恢复正常姿态后，需要持续满足这么久
        # 才真正判定恢复——避免姿态在临界角度附近抖动导致告警/恢复来回跳。默认 0，即
        # 保持原有的"条件一消失就立刻恢复"行为。
        recovery_duration_thresh = self.params.get('recovery_duration_thresh', 0)

        x1, y1, x2, y2 = box
        height = float(y2 - y1)
        if height <= 0:
            return None

        tracker.setdefault('normal_height', height)
        tracker.setdefault('sleep_start_time', None)
        tracker.setdefault('sleeping', False)
        tracker.setdefault('recovery_start_time', None)

        # 未配置 detectPoints 时 _is_point_in_region 恒为 True，等于整个画面都判断
        in_region = self._is_point_in_region(center)
        is_sleeping_posture = None
        if in_region:
            activity, _ = self._estimate_motion(track_id, box, current_time, _SLEEP_WINDOW)
            is_still = activity <= move_thresh

            head_drop_ratio = _head_drop_ratio(tracker.get('keypoints'))
            is_head_down = head_drop_ratio is not None and head_drop_ratio >= head_drop_thresh

            spine_angle = _spine_angle_from_vertical(tracker.get('keypoints'))
            is_torso_slumped = spine_angle >= _SLEEP_SPINE_ANGLE_THRESH if spine_angle is not None \
                else height < tracker['normal_height'] * height_drop_thresh

            is_slumped = is_head_down or is_torso_slumped

            is_sleeping_posture = is_still and is_slumped

            if not is_sleeping_posture:
                # 未处于疑似睡岗姿态：缓慢跟踪"清醒"参考高度（同 FALL 的 stand_height 逻辑）
                tracker['normal_height'] = max(height, tracker['normal_height'] * 0.98)
        else:
            # 离开岗位区域：重置清醒参考高度，回来时重新从当前高度开始跟踪基线
            tracker['normal_height'] = height

        if not in_region or not is_sleeping_posture:
            tracker['sleep_start_time'] = None

            if not tracker['sleeping']:
                tracker['recovery_start_time'] = None
                return None

            if tracker['recovery_start_time'] is None:
                tracker['recovery_start_time'] = current_time

            recovery_elapsed = current_time - tracker['recovery_start_time']
            if recovery_elapsed > recovery_duration_thresh:
                tracker['sleeping'] = False
                tracker['alert_sent'] = False
                tracker['recovery_start_time'] = None
                return {'type': 'SLEEP', 'track_id': track_id, 'level': 0}
            return None

        # 条件重新满足（还在区域内且处于睡岗姿态），重置恢复计时
        tracker['recovery_start_time'] = None

        if tracker['sleep_start_time'] is None:
            tracker['sleep_start_time'] = current_time

        elapsed = current_time - tracker['sleep_start_time']

        if elapsed > duration_thresh and not tracker['alert_sent']:
            tracker['alert_sent'] = True
            tracker['sleeping'] = True
            return {
                'type': 'SLEEP',
                'track_id': track_id,
                'duration': f"{elapsed:.2f}s",
                'duration_thresh': duration_thresh
            }

        return None

    def check_fight(self, all_track_boxes: Optional[Dict[int, np.ndarray]],
                    current_time: float) -> Optional[Dict]:
        """Global打架检测：需在本帧所有目标都已调用过 update()（即位置历史已更新）之后调用。

        判定逻辑：任意两个目标中心距离足够近（贴身/交叉），且满足下面两条中的任意一条
        就算"在打"：
        1) 两者近期的运动都足够剧烈（路径总长度大）同时又足够"来回拉扯"（净位移远小于
           路径总长度，即 straightness 低）——覆盖追逐、大幅度扭打这类核心身体也在大范围
           移动的场景。用 straightness 而不是单纯的移动速度，是为了排除"两人并肩快走/
           同向同行"这种贴得近、动得快、但方向稳定（straightness 接近 1）的正常场景。
        2) 至少一方的检测框宽/高在短时间内剧烈跳动（shape_jitter 高）——覆盖近身扭打/
           缠斗这类脚下几乎不挪动（第 1 条的 activity 天然测不出剧烈运动）、但拉扯推搡
           会让框剧烈变形的场景，见 _estimate_shape_jitter。
        这个"贴近的到底是谁"强依赖 track_id 的稳定性——质心追踪在人群密集、互相靠近时
        极易发生 ID 跳变/串号，会把正常路人误配对成"贴近的两人"，因此该行为只有在接入
        DeepSort 这类具备外观重识别能力的追踪器后才具备可用的准确度。
        """
        # distance_thresh: 两人贴近到多近才进入候选判断（以框高度为单位），是用户唯一
        # 需要理解的"物理距离"参数。activity/straightness/shape_jitter/window 这几个
        # 技术细节阈值固定为内部常量（见文件顶部 _FIGHT_* 常量），不再对外暴露。
        distance_thresh = self.params.get('distance_thresh', 1.0)
        activity_thresh = _FIGHT_ACTIVITY_THRESH
        straightness_thresh = _FIGHT_STRAIGHTNESS_THRESH
        shape_jitter_thresh = _FIGHT_SHAPE_JITTER_THRESH
        window = _FIGHT_WINDOW
        duration_thresh = self.params.get('duration_thresh',
                           self.params.get('duration', 2))
        # recovery_duration_thresh：involved 变空之后需要持续满足这么久才真正判定
        # "打架已停止"——避免两人短暂拉开距离/瞬间停顿又立刻继续扭打，被误判成已经
        # 结束导致恢复通知和告警来回跳。默认 0，即保持原有的"条件一消失就立刻恢复"行为。
        recovery_duration_thresh = self.params.get('recovery_duration_thresh', 0)

        fight_tracker = self.trackers.setdefault('fight', {
            'fight_start_time': None,
            'alert_sent': False,
            'last_alert_time': 0,
            'recovery_start_time': None,
        })

        track_count = len(all_track_boxes) if all_track_boxes else 0
        # 排查用：FIGHT 是全局行为，每帧都会被调用，先打印本帧参与判断的目标数——
        # 如果这里长期 < 2，说明 detection/feature(tracking) 步骤没能同时稳定跟踪到
        # 至少两个目标，check_fight 会直接短路返回 None，后面的所有判断都不会执行
        _debug(f"check_fight: subType=FIGHT, track_count={track_count}, "
               f"distance_thresh={distance_thresh}, activity_thresh={activity_thresh}, "
               f"straightness_thresh={straightness_thresh}, shape_jitter_thresh={shape_jitter_thresh}, "
               f"duration_thresh={duration_thresh}")

        involved = set()
        if all_track_boxes and len(all_track_boxes) >= 2:
            involved = self._find_fighting_pairs(
                all_track_boxes, current_time, distance_thresh,
                activity_thresh, straightness_thresh, shape_jitter_thresh, window)

        # 排查用：involved 为空代表"没有任何一对目标同时满足距离够近 + (剧烈运动+低
        # 直线度 或者 框剧烈抖动)"，是 FIGHT 最常见的卡点——具体是哪个条件没过，看
        # _find_fighting_pairs 里逐对打印的明细
        _debug(f"check_fight: involved={sorted(involved) if involved else '[]'} "
               f"(空集合 = 本帧没有任何一对目标同时满足贴近 + 剧烈运动低直线度/框剧烈抖动)")

        if not involved:
            fight_tracker['fight_start_time'] = None

            if not fight_tracker['alert_sent']:
                fight_tracker['recovery_start_time'] = None
                return None

            if fight_tracker['recovery_start_time'] is None:
                fight_tracker['recovery_start_time'] = current_time

            recovery_elapsed = current_time - fight_tracker['recovery_start_time']
            if recovery_elapsed <= recovery_duration_thresh:
                _debug(f"check_fight: 条件不再满足，等待恢复去抖 "
                     f"recovery_elapsed={recovery_elapsed:.2f}s, "
                     f"recovery_duration_thresh={recovery_duration_thresh}s")
                return None

            fight_tracker['alert_sent'] = False
            fight_tracker['recovery_start_time'] = None
            _debug("check_fight: 条件持续不满足已达到恢复阈值，恢复上报 level=0")
            return {'type': 'FIGHT', 'level': 0}

        # 条件重新满足（involved 非空），说明刚才可能只是短暂拉开距离，不是真的
        # 结束，重置恢复计时
        fight_tracker['recovery_start_time'] = None

        if fight_tracker['fight_start_time'] is None:
            fight_tracker['fight_start_time'] = current_time

        elapsed = current_time - fight_tracker['fight_start_time']
        if elapsed <= duration_thresh:
            # 排查用：条件已经满足（involved 非空），但还没攒够 duration_thresh 秒——
            # 跟 involved 一直为空是两个完全不同的卡点
            _debug(f"check_fight: 条件满足但未达到 duration_thresh, "
                 f"elapsed={elapsed:.2f}s, duration_thresh={duration_thresh}s")
            return None

        cooldown_remaining = self.alert_cooldown - (current_time - fight_tracker['last_alert_time'])
        cooldown_blocked = (fight_tracker['alert_sent'] and
                             current_time - fight_tracker['last_alert_time'] <= self.alert_cooldown)
        # 排查用：duration 已满足，唯一还能拦住告警的就是 alert_cooldown——如果这里
        # 一直显示 blocked，说明之前已经报过一次警，还在冷却期内
        _debug(f"check_fight: cooldown check, alert_sent={fight_tracker['alert_sent']}, "
               f"blocked={cooldown_blocked}, "
               f"remaining={max(cooldown_remaining, 0):.1f}s (alert_cooldown={self.alert_cooldown}s)")

        if not fight_tracker['alert_sent'] or current_time - fight_tracker['last_alert_time'] > self.alert_cooldown:
            fight_tracker['alert_sent'] = True
            fight_tracker['last_alert_time'] = current_time
            _debug(f"check_fight: FIGHT 告警条件全部满足，track_ids={sorted(involved)}, "
                 f"duration={elapsed:.2f}s -> 触发告警")
            return {
                'type': 'FIGHT',
                'track_ids': sorted(involved),
                'duration': f"{elapsed:.2f}s",
                'duration_thresh': duration_thresh
            }

        return None

    def _find_fighting_pairs(self, all_track_boxes: Dict[int, np.ndarray], current_time: float,
                             distance_thresh: float, activity_thresh: float,
                             straightness_thresh: float, shape_jitter_thresh: float,
                             window: float) -> set:
        track_ids = list(all_track_boxes.keys())
        motions = {tid: self._estimate_motion(tid, all_track_boxes[tid], current_time, window)
                   for tid in track_ids}
        jitters = {tid: self._estimate_shape_jitter(tid, current_time, window)
                   for tid in track_ids}

        involved = set()
        for i in range(len(track_ids)):
            for j in range(i + 1, len(track_ids)):
                ti, tj = track_ids[i], track_ids[j]
                box_i, box_j = all_track_boxes[ti], all_track_boxes[tj]
                avg_height = ((box_i[3] - box_i[1]) + (box_j[3] - box_j[1])) / 2.0
                if avg_height <= 0:
                    continue

                # 有可信关键点时用髋部中点距离代替框中心距离：两人靠近/贴身时框经常会
                # 因为姿态（弯腰、伸手推拉）而变形，框中心并不代表身体真实位置，髋部中点
                # 更能反映两人实际的身体距离
                kp_i = _hip_center(self.trackers.get(ti, {}).get('keypoints'))
                kp_j = _hip_center(self.trackers.get(tj, {}).get('keypoints'))
                if kp_i is not None and kp_j is not None:
                    ci, cj = kp_i, kp_j
                else:
                    ci, cj = self._get_box_center(box_i), self._get_box_center(box_j)
                distance = np.hypot(ci[0] - cj[0], ci[1] - cj[1]) / avg_height
                if distance > distance_thresh:
                    continue

                activity_i, straightness_i = motions[ti]
                activity_j, straightness_j = motions[tj]
                is_erratic_i = activity_i >= activity_thresh and straightness_i <= straightness_thresh
                is_erratic_j = activity_j >= activity_thresh and straightness_j <= straightness_thresh
                erratic_motion = is_erratic_i and is_erratic_j

                # 近身扭打补充判断：贴近的前提下，只要有一方的框在剧烈抖动（拉扯/推搡
                # 导致框宽高反复跳变），哪怕两人脚下几乎不挪动、activity 测不出剧烈
                # 运动，也算在打——不要求双方都抖动，因为被动挨打/被架住的一方框可能
                # 反而比较稳定，只有主动挣扎/出手的一方框会明显变形
                jitter_i, jitter_j = jitters[ti], jitters[tj]
                is_grappling = jitter_i >= shape_jitter_thresh or jitter_j >= shape_jitter_thresh

                fighting = erratic_motion or is_grappling
                # 排查用：只在两个目标已经贴近（distance <= distance_thresh，相对少见）时才
                # 打印这一对的运动量明细，避免每帧对所有目标两两组合都刷屏。distance 这道
                # 门槛通过之后，activity/straightness/shape_jitter 是否达标就是判断"贴近的
                # 两人是不是在打斗还是只是擦肩而过/静止站着"的关键，也是最容易配错阈值的地方
                _debug(f"_find_fighting_pairs: pair=({ti},{tj}), distance={distance:.2f}"
                      f"(<= {distance_thresh}), activity_i={activity_i:.2f}, "
                      f"straightness_i={straightness_i:.2f}, is_erratic_i={is_erratic_i}, "
                      f"activity_j={activity_j:.2f}, straightness_j={straightness_j:.2f}, "
                      f"is_erratic_j={is_erratic_j}, jitter_i={jitter_i:.2f}, jitter_j={jitter_j:.2f}"
                      f"(>= {shape_jitter_thresh} => grappling={is_grappling}) -> fighting={fighting}")
                if fighting:
                    involved.update([ti, tj])

        return involved

    def _estimate_motion(self, track_id: int, box: np.ndarray,
                         current_time: float, window: float) -> Tuple[float, float]:
        """返回 (activity, straightness)：
        activity: 近期路径总长度 / 目标框高度 / 时长，衡量运动剧烈程度（不管方向），
                  单位近似为"框高度/秒"。
        straightness: 净位移 / 路径总长度，取值 [0, 1]。接近 1 说明沿稳定方向移动
                      （如正常行走/跑步）；接近 0 说明原地来回拉扯/挣扎（如打斗）。

        有可信关键点时用髋部中点的历史轨迹代替框中心：打斗/挣扎、伸手等动作会让框本身
        剧烈变形（哪怕身体核心没怎么移动），框中心的"路径长度"会被这种形变污染，髋部
        中点不受手臂/姿态变化影响，能更干净地反映身体实际移动了多少。
        """
        tracker = self.trackers.get(track_id)
        if tracker is None:
            return 0.0, 1.0

        kp_positions = tracker.get('kp_positions')
        use_kp = kp_positions is not None and len(kp_positions) >= 3
        positions = list(kp_positions) if use_kp else list(tracker['positions'])
        if len(positions) < 3:
            return 0.0, 1.0

        height = max(float(box[3] - box[1]), 1.0)
        recent = [p for p in positions if current_time - p[0] <= window]
        if len(recent) < 3:
            recent = positions[-3:]

        path_length = 0.0
        for k in range(1, len(recent)):
            p0, p1 = recent[k - 1][1], recent[k][1]
            path_length += np.hypot(p1[0] - p0[0], p1[1] - p0[1])

        dt = recent[-1][0] - recent[0][0]
        if dt <= 0 or path_length <= 0:
            return 0.0, 1.0

        start, end = recent[0][1], recent[-1][1]
        net_displacement = np.hypot(end[0] - start[0], end[1] - start[1])

        activity = (path_length / height) / dt
        straightness = min(net_displacement / path_length, 1.0)
        return activity, straightness

    def _estimate_shape_jitter(self, track_id: int, current_time: float, window: float) -> float:
        """近身扭打的补充信号，专门覆盖 activity/straightness（髋部位移）测不出来的
        场景：两人贴身缠斗时脚下几乎不挪动，髋部几乎不动，activity 天然很低，但拉扯/
        推搡会让检测框的宽高剧烈跳动（一会儿被对方半抱住变窄，一会儿挣脱变宽）。这里
        直接测框宽高本身的抖动幅度，跟 activity 是两个独立、互补的信号，不是同一个
        指标的另一种算法——正常站立/行走时框的宽高应该是平稳的，只有肢体大幅度、
        不规则地拉扯才会让宽高在短时间内反复跳变。

        返回值：最近 window 秒内宽/高相对自身均值的波动幅度（(max-min)/mean），宽高
        取较大者，没有足够历史时返回 0.0（保守，不会把新出现的目标误判成正在扭打）。
        """
        tracker = self.trackers.get(track_id)
        if tracker is None:
            return 0.0
        box_dims = tracker.get('box_dims')
        if not box_dims or len(box_dims) < 3:
            return 0.0

        recent = [d for d in box_dims if current_time - d[0] <= window]
        if len(recent) < 3:
            recent = list(box_dims)[-3:]

        widths = [d[1] for d in recent]
        heights = [d[2] for d in recent]

        def _jitter(values):
            mean_v = sum(values) / len(values)
            if mean_v <= 0:
                return 0.0
            return (max(values) - min(values)) / mean_v

        return max(_jitter(widths), _jitter(heights))

    def _analyze_count(self, all_track_boxes: Optional[Dict[int, np.ndarray]],
                       current_time: float) -> Optional[Dict]:
        # total_box_max_count / total_box_min_count: 区域内目标总数上下限
        total_box_max_count = self.params.get('total_box_max_count',
                               self.params.get('max', 100))
        total_box_min_count = self.params.get('total_box_min_count',
                               self.params.get('min', 0))
        alert_cooldown = self.alert_cooldown

        if all_track_boxes is None:
            return None

        count_in_region = 0

        for track_id, box in all_track_boxes.items():
            center = self._get_box_center(box)
            if self._is_point_in_region(center):
                count_in_region += 1

        if 'count' not in self.trackers:
            self.trackers['count'] = {
                'count': 0,
                'alert_sent': False,
                'last_alert_time': 0,
                'last_alert_type': None
            }

        count_tracker = self.trackers['count']
        count_tracker['count'] = count_in_region

        should_alert = False
        alert_type = None

        if count_in_region > total_box_max_count:
            should_alert = True
            alert_type = 'COUNT_EXCEED_MAX'
        elif count_in_region < total_box_min_count:
            should_alert = True
            alert_type = 'COUNT_BELOW_MIN'

        if should_alert:
            count_tracker['last_alert_type'] = alert_type
            if (not count_tracker['alert_sent'] or
                current_time - count_tracker['last_alert_time'] > alert_cooldown):
                count_tracker['alert_sent'] = True
                count_tracker['last_alert_time'] = current_time
                return {
                    'type': alert_type,
                    'count': count_in_region,
                    'total_box_min_count': total_box_min_count,
                    'total_box_max_count': total_box_max_count
                }
        else:
            was_alerting = count_tracker['alert_sent']
            last_alert_type = count_tracker['last_alert_type']
            count_tracker['alert_sent'] = False
            count_tracker['last_alert_type'] = None
            if was_alerting:
                return {'type': last_alert_type, 'level': 0}

        return None

    def get_face_display_name(self, track_id: int) -> Optional[str]:
        """FACERECOGNITION 专用：这一帧该 track_id 识别出的姓名（没识别出/非
        FACERECOGNITION 则是 None），供 _advanced.py 画到检测框上方。独立于
        alert_cooldown——告警会被限流跳过，但画面上"当前是谁"不应该跟着消失。
        """
        return self.trackers.get(track_id, {}).get('face_display_name')

    def cleanup(self, track_id: int):
        self.trackers.pop(track_id, None)