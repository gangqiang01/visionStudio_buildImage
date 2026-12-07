# faulthandler 必须在任何重导入（torch / cv2 / av 等 C 扩展）之前启用：
# 进程偶发 C 层 segfault（如 nvv4l2/CUDA/FFmpeg 段错误）时，默认没有任何
# Python 栈可看，只能对着一个 "Segmentation fault (core dumped)" 猜。启用后，
# 致命信号（SIGSEGV/SIGABRT/SIGFPE/SIGBUS）会在 stderr 打出崩溃线程的 Python
# 回溯，把范围从"整个进程"缩到"哪个线程的哪段代码"。零运行时开销，可随时去掉。
import faulthandler
faulthandler.enable()

from apiServer import run_api_server

if __name__ == '__main__':
    run_api_server()
