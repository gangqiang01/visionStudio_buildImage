# 修复说明（2026-12-07）：
# 原基座 arm64v8/golang:1.22-alpine 为 musl 环境，而镜像内 EdgeMind-Studio-ARM64
# 是 glibc 动态链接二进制（PT_INTERP=ld-linux-aarch64.so.1，需 GLIBC_2.28+），
# 在 Alpine 下必然无法执行，日志表现为 "exec run.sh: no such file or directory"。
# 现改为与 studio-python 同源的 Ubuntu 22.04 arm64 基座（glibc 2.35，自带 bash）。
FROM harbor.arfa.wise-paas.com/jetsondocker/jetpack6-pytorch-ai-demo:v0.0.1
WORKDIR /opt/AI-demo/EdgeMindStudio/
COPY ./studio/ /opt/AI-demo/EdgeMindStudio/studio-go/
COPY ./run.sh /opt/AI-demo/EdgeMindStudio/
RUN ls /opt/AI-demo/EdgeMindStudio
EXPOSE 8080

# 定义启动命令
CMD ["/opt/AI-demo/EdgeMindStudio/run.sh"]
