VID_FORMATS = ['asf', 'avi', 'gif', 'm4v', 'mkv', 'mov', 'mp4', 'mpeg', 'mpg', 'ts', 'wmv', 'webm']

# Step type constants
STEP_DETECTION = 'detection'
STEP_CLASSIFY = 'classify'
STEP_BEHAVIOR = 'behavior'
STEP_FEATURE = 'feature'
# 只是 steps 数组里的一个标记位（{"type": "llm_verification", "enabled": true}），
# 不参与 _load_steps/_process_frame 的模型加载/推理循环——真正的大模型连接配置
# 在算法层面平级的 "llm" 字段里（AdvancedDetection._load_steps 读到 algo_data
# ['llm_config']），核实逻辑挂在告警发送前，不是一个跟 detect/classify/feature/
# behavior 一样需要按帧跑的 step
STEP_LLM_VERIFICATION = 'llm_verification'
