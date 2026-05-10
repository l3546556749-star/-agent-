"""
全局配置文件 — 所有可调超参数集中管理
"""

from pathlib import Path

# ========================
# 路径配置
# ========================
PROJECT_ROOT = Path(__file__).parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "logs"

for d in [DATA_DIR, CHECKPOINT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ========================
# 摄像头 & 画面参数
# ========================
CAMERA_ID = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
DISPLAY_FPS = 30
INFERENCE_INTERVAL = 3

# ========================
# 关键点提取 (MediaPipe)
# ========================
MP_MAX_NUM_HANDS = 2
MP_MIN_DETECTION_CONFIDENCE = 0.7
MP_MIN_TRACKING_CONFIDENCE = 0.5

# ========================
# 手形 Agent 参数
# ========================
HAND_SHAPE_FEATURES = 126       # 21点 × 2手 × 3坐标
HAND_SHAPE_CLASSES = 30         # 手形基元数（握拳、五指张开、食指指等）

# ========================
# 运动 Agent 参数 (复用原时序模型)
# ========================
WINDOW_SIZE = 30
HAND_LANDMARKS = 21
COORDS_PER_POINT = 3
NUM_HANDS = 2
INPUT_FEATURES = HAND_LANDMARKS * NUM_HANDS * COORDS_PER_POINT  # 126

LSTM_HIDDEN_SIZE = 256
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.3
LSTM_BIDIRECTIONAL = True
ATTENTION_SIZE = 128

MOTION_CLASSES = 50             # 运动模式数（推、摆、画圆、上下等）

# ========================
# 语义 Agent 参数
# ========================
SEMANTIC_USE_LLM = False        # 是否使用外部 LLM API
SEMANTIC_RULES_PATH = ""        # 语义规则文件路径
SEMANTIC_HISTORY_LEN = 10       # 上下文历史长度
SEMANTIC_CONFIDENCE_BOOST = 0.1 # 语义匹配成功时的置信度加成

# ========================
# 融合 Agent 参数
# ========================
FUSION_STRATEGY = "weighted"    # weighted / majority / confidence_first
HAND_SHAPE_WEIGHT = 0.35        # 手形 Agent 投票权重
MOTION_WEIGHT = 0.40            # 运动 Agent 投票权重
SEMANTIC_WEIGHT = 0.25          # 语义 Agent 投票权重
FUSION_CONFLICT_THRESHOLD = 0.3 # 冲突阈值（低于此值触发重评估）

# ========================
# 推理 & 后处理
# ========================
CONFIDENCE_THRESHOLD = 0.70
SMOOTHING_WINDOW = 3
DEBOUNCE_FRAMES = 5

# ========================
# 训练超参数
# ========================
BATCH_SIZE = 64
EPOCHS = 200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
SCHEDULER_STEP_SIZE = 30
SCHEDULER_GAMMA = 0.5

TRAIN_SPLIT = 0.8
VALID_SPLIT = 0.1
TEST_SPLIT = 0.1

# ========================
# 数据增强
# ========================
AUGMENTATION = {
    "rotation_range": 15,
    "scale_range": 0.1,
    "time_warp_range": 3,
    "gaussian_noise_std": 0.01,
}

# ========================
# 输出配置
# ========================
ENABLE_TTS = False
OUTPUT_LANGUAGE = "zh-CN"
