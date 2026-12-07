
import os
import threading
from . import routes
from apiServer.transport.webrtc import run_webrtc_server
from apiServer.detection import _traffic_store
import config as _cfg
# from apiServer.test import run

def run_flask_server():
    port = _cfg.get('server', 'flask_port', 8090)
    # 环境变量 PORT 优先级高于配置文件
    if os.getenv('PORT') is not None:
        port = int(os.getenv('PORT'))
    _traffic_store.init_db()
    routes.app.register_blueprint(routes.bp)
    print(f"[config] Flask API 服务器启动，监听端口 {port}")
    routes.app.run(host='0.0.0.0', port=port)

def run_api_server():
    # run()
    flask_thread = threading.Thread(target=run_flask_server, daemon=True)
    flask_thread.start()
    run_webrtc_server()
    
