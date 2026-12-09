FROM harbor.arfa.wise-paas.com/jetsondocker/jetpack6-pytorch-ai-demo:v0.0.1
WORKDIR /opt/AI-demo/EdgeMindStudio/

# 系统依赖：FFmpeg/GStreamer 运行时 + bad 插件(含 webrtcbin) + nice；
# GPU OpenCV 4.10 的 cv2 绑定依赖 libhdf5_serial.so.103(hdf) 与 libtesseract.so.4(text)；
# PyGObject 需编译，故装 girepository/glib/ffi/cairo 开发头 + pkg-config；
# gir typelib 提供 Gst/GstSdp/GstWebRTC 的 introspection 绑定（webrtcbin 探测需要）。
RUN apt-get update && apt-get install -y \
    libavdevice58 ffmpeg gstreamer1.0-plugins-bad gstreamer1.0-nice \
    libhdf5-103 libtesseract4 fonts-noto-cjk libnss-mdns \
    libgirepository1.0-dev libglib2.0-dev libffi-dev libcairo2-dev pkg-config \
    gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 gir1.2-gst-plugins-bad-1.0

COPY ./studio/requirements.txt /opt/AI-demo/EdgeMindStudio/studio-python/requirements.txt
# 安装 Python 依赖；ultralytics/insightface 等会传递性安装 CPU 版 opencv-python（无 GStreamer/CUDA，
# 会遮蔽 GPU 版），必须显式卸载。cryptography pin 到 50.0.1（51.x 破坏 aiortc 1.13.0 的 DTLS 握手）。
# 关键：PyGObject 用 pip 装进 venv（不是 apt python3-gi）——venv 关闭了 system-site-packages，
# 系统装的 gi 不会被 venv 解释器看到；pip 编译的 gi 落在 venv site-packages 内，import gi 直接命中。
# 构建期只断言 webrtcbin（GStreamer bad 插件提供）；nvv4l2h264enc 由 NVIDIA runtime 在运行期注入
# (libgstnvvideo4linux2 依赖 libnvbufsurface，仅 runtime: nvidia 时挂载)，构建期拿不到，故不在此断言。
RUN . /opt/AI-demo/bin/activate \
    && pip install --no-cache-dir -r ./studio-python/requirements.txt -i https://mirrors.aliyun.com/pypi/simple \
    && pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple "PyGObject==3.42.1" \
    && (pip uninstall -y opencv-python opencv-python-headless || true) \
    && python3 -c "import gi; gi.require_version('Gst','1.0'); gi.require_version('GstSdp','1.0'); gi.require_version('GstWebRTC','1.0'); from gi.repository import Gst; Gst.init(None); assert Gst.ElementFactory.find('webrtcbin') is not None; print('gi+webrtcbin OK; gi at', gi.__file__)"

# 安装自编译的 GPU/OpenCL 加速版 OpenCV 4.10（含 GStreamer 后端 + CUDA 模块），替代 CPU 轮子。
# install.sh 用相对路径，必须在 opencv-4.10-patch 目录内执行；库装到 /usr/local/opencv-4.10、写 ld.so.conf、ldconfig。
# venv 关闭 system-site-packages，install.sh 放在 /usr/local/lib/python3.10/dist-packages 的 cv2 不会被 venv 看到，
# 因此把整个 cv2 包拷进 venv site-packages。末尾断言 GStreamer 后端可用，否则 _camera.py 硬解路径不会启用。
COPY ./opencv-4.10-patch /tmp/opencv-4.10-patch
RUN mkdir -p /usr/local/lib/python3.10/dist-packages \
    && cd /tmp/opencv-4.10-patch && bash install.sh \
    && rm -rf /opt/AI-demo/lib/python3.10/site-packages/cv2 /opt/AI-demo/lib/python3.10/site-packages/cv2.so \
    && cp -r /usr/local/opencv-4.10/lib/python3.10/dist-packages/cv2 /opt/AI-demo/lib/python3.10/site-packages/ \
    && ldconfig \
    && rm -rf /tmp/opencv-4.10-patch /usr/local/opencv-4.10.tar.gz /usr/local/*.deb \
    && . /opt/AI-demo/bin/activate \
    && python3 -c "import cv2; assert cv2.videoio_registry.hasBackend(cv2.CAP_GSTREAMER), 'GStreamer backend missing'; print('cv2', cv2.__version__, 'GStreamer OK')"

COPY ./studio/ /opt/AI-demo/EdgeMindStudio/studio-python/
COPY ./run.sh /opt/AI-demo/EdgeMindStudio/
RUN ls /opt/AI-demo/EdgeMindStudio
EXPOSE 8090 8765

# 定义启动命令
CMD ["/opt/AI-demo/EdgeMindStudio/run.sh"]
