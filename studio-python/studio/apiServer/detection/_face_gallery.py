"""人脸黑名单库缓存：Go 服务端负责人脸库的增删改查（身份+参考照片，纯 CRUD，
不做任何 ML），这里负责收到变更通知或定时从 Go 拉取库列表、读取参考照片、用 insightface 计算
特征向量并缓存在内存里，供 _behavior.py 的 FACERECOGNITION 行为步骤跟实时视频里的
人脸做相似度比对。整个刷新逻辑是进程级单例（不管有多少个算法/布控引用了
FACERECOGNITION，后台线程只会启动一次），避免重复拉取/重复计算同一份人脸库。

参考照片是直接从 Go 和本进程共享的本地磁盘读取的（Go 的 GetFaceGalleries 接口
在列表之外顺带返回 basePath，即人脸库照片在磁盘上的存储根目录），不再走
GET /v1/faceGallery/{id}/photo 这个 HTTP 接口下载——跟 Go 传给 python 的 AI 模型
权重路径是同一个"裸文件系统路径"约定，省一次没必要的网络传输。该接口本身还在，
只是前端预览照片用，不是给这里用的了。

这里自己内部持有一个独立的 FaceAnalysis 实例，只用来给参考照片算特征向量，不
直接复用 detection 步骤那个模型对象（避免跨模块传递模型对象增加耦合），但会
复用 detection 步骤（framework=insightface）已经上传好的模型目录（见
set_model_root/start_gallery_refresh）——两边本来就是同一套 buffalo_l/ArcFace
权重，算出来的向量可以直接比对，边缘部署也不用再单独联网下载一份。
"""
import os
import threading
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import requests

import config as _cfg
from logger import logger as LOGGER

_gallery_lock = threading.Lock()
_gallery_embeddings: Dict[str, np.ndarray] = {}
_gallery_versions: Dict[str, int] = {}  # id -> updateTimeStamp，判断某个身份是否需要重新计算

_refresh_started = False
_refresh_started_lock = threading.Lock()
_refresh_requested = threading.Event()

_face_app = None
_face_app_warned = False
_face_app_load_failed = False

# detection 步骤（framework=insightface）用的模型目录，由 start_gallery_refresh
# 透传进来——跟 detection 步骤用的是同一套 buffalo_l 权重，直接复用这个已经上传
# 好的路径当 FaceAnalysis 的 root，不必让这里自己走 insightface 默认缓存目录联网
# 下载（边缘部署大概率没有外网，见 _models.py._load_insightface_model 的同款处理）
_model_root: Optional[str] = None

# 库为空时具体原因（配合 match_face 里的日志用，不用每次都去翻刷新线程的历史
# 日志才能知道是哪一种情况）
_empty_reason = "尚未完成过一次刷新"


def set_model_root(model_root: Optional[str]) -> None:
    """记录 detection 步骤（framework=insightface）用的模型目录，供 _get_face_app
    复用。FaceAnalysis 实例是懒加载的进程级单例，只有第一次真正用到的路径生效——
    多个算法都配了 FACERECOGNITION 时，以先到的为准，不做切换（同一进程内本来就该
    是同一份人脸库/同一个模型，不存在需要热切换模型目录的场景）。"""
    global _model_root
    if model_root and not _model_root:
        _model_root = model_root


def _get_face_app():
    """懒加载一个独立的 insightface FaceAnalysis 实例，只用来给人脸库的参考照片
    算特征向量。没装 insightface，或者模型加载失败（比如没配 _model_root 又连不上
    外网自动下载），就返回 None，刷新逻辑会跳过并只打印一次警告——跟 paddleocr 的
    优雅降级模式一致，不影响其它算法正常运行。"""
    global _face_app, _face_app_warned, _face_app_load_failed, _empty_reason
    if _face_app is not None:
        return _face_app
    if _face_app_load_failed:
        return None
    try:
        from insightface.app import FaceAnalysis
    except ImportError as e:
        _empty_reason = f"未安装 insightface（import 失败: {e}）"
        _face_app_load_failed = True
        if not _face_app_warned:
            msg = (f"[face_gallery] 未安装 insightface（import 失败: {e}），人脸黑名单库无法"
                   f"计算特征向量，FACERECOGNITION 会一直空库运行（不报错，只是永远不会命中）。"
                   f"安装: pip install insightface onnxruntime")
            LOGGER.warning(msg)
            print(f"[DEBUG] {msg}")  # 排查用：跟上面同一条，只是顺带打到 stdout，
                                       # 不用非得去翻 EdgeMindStudio.log
            _face_app_warned = True
        return None

    kwargs = {'name': 'buffalo_l'}
    if _model_root:
        # insightface 期望 root 目录下有 models/<name>/ 结构；detection 步骤配的
        # weight 直接当 root 传入，由 Go 端上传模型时准备好的目录结构负责匹配这个约定
        kwargs['root'] = _model_root
    try:
        app = FaceAnalysis(**kwargs)
        app.prepare(ctx_id=-1)
    except Exception as e:
        # 排查用：没配 _model_root（没有任何 FACERECOGNITION 算法的 detection 步骤
        # 用了 insightface）或者 root 目录下没有对应的模型文件时，insightface 会尝试
        # 联网下载到 ~/.insightface——边缘部署大概率没有外网，这里就会失败。看到这个
        # 报错，去检查 detection 步骤的 weight 路径下是否真的有 models/buffalo_l/*.onnx
        _empty_reason = f"insightface 模型加载失败（root={_model_root!r}）: {type(e).__name__}: {e}"
        _face_app_load_failed = True
        msg = (f"[face_gallery] insightface 模型加载失败（root={_model_root!r}）: {e}，"
               f"人脸黑名单库无法计算特征向量，FACERECOGNITION 会一直空库运行")
        LOGGER.warning(msg)
        print(f"[DEBUG] {msg}")
        return None

    _face_app = app
    LOGGER.info(f"[face_gallery] insightface 模型加载成功 (name=buffalo_l, root={_model_root!r})")
    return _face_app


def _go_base_url() -> str:
    # 复用 notify.py 已经在用的同一个 Go 服务地址配置，不新增一个容易配错/配漏的
    # 独立配置项
    return _cfg.get('notify', 'url', 'http://127.0.0.1:8080')


def _refresh_once():
    global _empty_reason
    face_app = _get_face_app()
    if face_app is None:
        return

    base_url = _go_base_url()
    try:
        resp = requests.get(f"{base_url}/v1/faceGallery", timeout=10)
        resp.raise_for_status()
        raw_data = resp.json().get('data')
        payload = raw_data or {}
        entries = payload.get('list') or []
        base_path = payload.get('basePath')
    except Exception as e:
        # 排查用：这里的异常类型很关键——如果 Go 服务端还没升级到最新代码
        # （GetFaceGalleries 以前直接返回裸数组，现在改成了 {list, basePath}），
        # resp.json().get('data') 拿到的会是一个 list 而不是 dict，下面
        # payload.get('list') 会直接抛 AttributeError: 'list' object has no
        # attribute 'get'——看到这个具体报错就说明 Go 服务端没有用最新代码
        # 重新编译/重启，而不是网络或权限问题
        if not _gallery_embeddings:
            _empty_reason = f"拉取人脸库列表失败 ({base_url}/v1/faceGallery): {type(e).__name__}: {e}"
        print(f"[DEBUG] face_gallery refresh: 拉取列表失败 ({base_url}/v1/faceGallery), "
              f"异常类型={type(e).__name__}, 详情={e}")
        LOGGER.warning(f"[face_gallery] 拉取人脸库列表失败 ({base_url}/v1/faceGallery): {e}，"
                        f"保留上一次的缓存不动")
        return

    if not base_path:
        if not _gallery_embeddings:
            _empty_reason = f"Go 未返回 basePath（响应 data={raw_data!r}），疑似 Go 服务端跑的是旧代码"
        print(f"[DEBUG] face_gallery refresh: Go 未返回 basePath，本次响应 data={raw_data!r}"
              f"——如果这里是个 list 而不是带 basePath 的 dict，说明 Go 服务端跑的还是旧代码，"
              f"需要重新编译并重启")
        LOGGER.warning("[face_gallery] Go 服务端未返回 basePath（人脸库照片存储目录），"
                        "本轮刷新跳过，保留上一次的缓存不动")
        return

    if not entries:
        if not _gallery_embeddings:
            _empty_reason = "Go 返回的人脸库列表为空（未在人脸库管理页面添加任何身份）"
        print("[DEBUG] face_gallery refresh: Go 返回的人脸库列表为空（列表长度为 0）——"
              "需要先在人脸库管理页面添加至少一个身份，库才不会一直是空的")

    seen_ids = set()
    loaded, skipped, failed = 0, 0, 0
    last_fail_detail = None
    for entry in entries:
        entry_id = entry.get('id')
        name = entry.get('name')
        filename = entry.get('filename')
        version = entry.get('updateTimeStamp') or entry.get('createTimeStamp') or 0
        if not entry_id or not name:
            continue
        seen_ids.add(entry_id)

        if _gallery_versions.get(entry_id) == version and name in _gallery_embeddings:
            skipped += 1
            continue

        try:
            # 跟 Go 服务端和本进程共享的本地磁盘直接读取，而不是走 HTTP 下载——
            # 路径拼法要跟 Go 的 ai.GetFaceGalleryPath(id, filename) 保持一致：
            # basePath/id/filename
            photo_path = os.path.join(base_path, entry_id, filename or '')
            img = cv2.imread(photo_path, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"读取/解码本地参考照片失败: {photo_path}")

            faces = face_app.get(img)
            if not faces:
                raise ValueError("参考照片里没有检测到人脸")
            # 参考照片理应只有一张脸；多张时取面积最大的那张，避免背景里
            # 偶然入镜的路人脸被当成这个身份的特征
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

            with _gallery_lock:
                _gallery_embeddings[name] = face.embedding
                _gallery_versions[entry_id] = version
            loaded += 1
        except Exception as e:
            failed += 1
            last_fail_detail = f"{name} (id={entry_id}): {type(e).__name__}: {e}"
            print(f"[DEBUG] face_gallery refresh: 身份 {name} (id={entry_id}) 特征向量计算失败: "
                  f"{type(e).__name__}: {e}")
            LOGGER.warning(f"[face_gallery] 身份 {name} (id={entry_id}) 特征向量计算失败，跳过: {e}")

    if not _gallery_embeddings:
        if failed and loaded == 0:
            _empty_reason = f"本轮 {failed} 个身份全部特征向量计算失败，最后一个: {last_fail_detail}"
        elif loaded == 0 and skipped == 0 and failed == 0 and entries:
            _empty_reason = "本轮刷新未处理任何身份（entry 缺 id/name，数据格式异常）"
    else:
        _empty_reason = None

    # 清理已经从 Go 那边删除的身份：_gallery_embeddings 是按 name 存的，没有
    # id->name 的反向映射，所以直接按"这一轮 Go 返回的 name 集合"跟当前缓存
    # 做差集来清理，而不是逐个按 id 删除
    with _gallery_lock:
        for entry_id in set(_gallery_versions.keys()) - seen_ids:
            _gallery_versions.pop(entry_id, None)
        current_names = {entry.get('name') for entry in entries if entry.get('name')}
        for name in set(_gallery_embeddings.keys()) - current_names:
            _gallery_embeddings.pop(name, None)

    print(f"[DEBUG] face_gallery refresh: 刷新完成，新增/更新 {loaded}，跳过(未变) {skipped}，"
          f"失败 {failed}，当前库大小 {len(_gallery_embeddings)}，basePath={base_path}")
    LOGGER.info(f"[face_gallery] 刷新完成: 新增/更新 {loaded}，跳过(未变) {skipped}，"
                f"失败 {failed}，当前库大小 {len(_gallery_embeddings)}")


def request_gallery_refresh() -> None:
    """唤醒已有的刷新线程；未启动识别时，首次启动线程仍会立即加载最新库。"""
    _refresh_requested.set()


def _refresh_loop(interval: float):
    while True:
        # 必须在刷新前清除，刷新期间收到的变更通知才能触发紧接着的下一轮。
        _refresh_requested.clear()
        try:
            _refresh_once()
        except Exception as e:
            LOGGER.warning(f"[face_gallery] 刷新过程异常（不影响下一轮继续尝试）: {e}")
        _refresh_requested.wait(interval)


def start_gallery_refresh(model_root: Optional[str] = None):
    """启动后台人脸库刷新线程，进程内只会真正启动一次（哪怕多个算法/布控都用了
    FACERECOGNITION，反复调用这个函数也是安全的空操作）。model_root 是调用方
    （FACERECOGNITION 所在算法的 detection 步骤，framework=insightface）已经上传
    好的模型目录，见 set_model_root。"""
    global _refresh_started
    set_model_root(model_root)
    with _refresh_started_lock:
        if _refresh_started:
            return
        interval = _cfg.get('face', 'gallery_refresh_seconds', 300)
        threading.Thread(target=_refresh_loop, args=(interval,), daemon=True).start()
        _refresh_started = True
        LOGGER.info(f"[face_gallery] 后台刷新线程已启动，刷新周期 {interval} 秒")


def get_gallery_size() -> int:
    with _gallery_lock:
        return len(_gallery_embeddings)


def match_face(embedding: np.ndarray, match_thresh: float) -> Optional[Tuple[str, float]]:
    """拿一个实时检测到的人脸特征向量，跟内存里缓存的人脸库做余弦相似度比对，
    返回相似度最高且达到阈值的 (身份名字, 相似度分数)；库是空的或者没有任何一个
    达到阈值就返回 None（未识别/不在库里，不触发任何分类结果，行为步骤那边
    class_name 会是 None，AREA 的 violation_labels 自然不会命中）。"""
    with _gallery_lock:
        if not _gallery_embeddings:
            # 排查用：库是空的，所有比对都会直接走这里，永远不会打印下面那两条
            # "命中/未命中"日志——这条线索本身就说明问题不在阈值/角度，而在人脸库
            # 压根没加载出来。具体是哪一种原因（没装 insightface/拉取失败/没
            # basePath/列表为空/身份全部计算失败）由 _refresh_once 记在
            # _empty_reason 里，这里直接带出来，不用再去翻刷新线程的历史日志
            print(f"[DEBUG] face_gallery match: 库为空，直接判定未知——原因: {_empty_reason}")
            return None
        names = list(_gallery_embeddings.keys())
        vectors = np.stack([_gallery_embeddings[n] for n in names])

    query = embedding / (np.linalg.norm(embedding) + 1e-6)
    gallery_norm = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-6)
    similarities = gallery_norm @ query

    best_idx = int(np.argmax(similarities))
    best_score = float(similarities[best_idx])
    best_name = names[best_idx]

    # 排查用：不管命中与否都打出这一帧算出来的最高相似度，方便判断"同一个人偶尔
    # 没识别上"到底是分数差一点点没到阈值（大概率是角度/光线导致的坏帧，确实是
    # 同一个人）还是分数很低（这一帧的人脸特征跟库里任何一张参考照片都对不上）
    if best_score >= match_thresh:
        print(f"[DEBUG] face_gallery match: {best_name} 相似度={best_score:.4f} >= 阈值={match_thresh} -> 命中")
        return best_name, best_score

    print(f"[DEBUG] face_gallery match: 最接近 {best_name} 相似度={best_score:.4f} < 阈值={match_thresh} -> 未命中(未知)")
    return None
