FROM harbor.arfa.wise-paas.com/jetsondocker/jetpack6-pytorch-ai-demo:v0.0.1
WORKDIR /opt/AI-demo/EdgeMindStudio/
COPY ./studio/requirements.txt /opt/AI-demo/EdgeMindStudio/studio-python/requirements.txt
RUN . /opt/AI-demo/bin/activate && pip install -r ./studio-python/requirements.txt -i https://mirrors.aliyun.com/pypi/simple
RUN apt-get update && apt-get install -y libavdevice58 ffmpeg

COPY ./studio/ /opt/AI-demo/EdgeMindStudio/studio-python/
COPY ./run.sh /opt/AI-demo/EdgeMindStudio/
RUN ls /opt/AI-demo/EdgeMindStudio
EXPOSE 8090 8765

# 定义启动命令
CMD ["/opt/AI-demo/EdgeMindStudio/run.sh"] 
