class Feature:
    """IncomingRequest.features 的已知旗標"""

    LIVE2D = "live2d"  # 前端可呈現情緒 / 播放音訊
    LIPSYNC = "lipsync"  # 前端需要後端計算 viseme（模型無原生 lipsync）


class SessionMeta:
    """Session.metadata 的已知 key"""

    LIVE2D_EXPRESSIONS = "live2d_expressions"  # 前端 live2dsync 回報的可用表情列表


class RequestMeta:
    """IncomingRequest.metadata 的已知 key"""

    SKIP_AUTO_TITLE = "skip_auto_title"  # True 時不自動產生對話標題
    OWNER = "owner"
    PRIORITY = "priority"  # "low" 或不設（一般）
    GREETING = "greeting"  # int: 0 = first_mes, 1.. = alternate_greetings[i-1]
    CHARACTER = "character"  # 新對話 / 未綁定對話的預設角色名稱
    WORKER_RESULT = "worker_result"  # True: 外部 worker 完成後的內部回報請求
    AUTONOMOUS = "autonomous"  # True: 自主回合（AI 主動行動，非使用者觸發）
    WORLD = "world"  # dict: 自主回合所在世界的 {world_id, instance_id, name, players}
    BATCH_MESSAGES = "batch_messages"  # list[dict]: 群組批次的逐則 {user_id, display_name, content}
    SYSTEM_TRIGGER = "system_trigger"  # True: 內部系統觸發指令，只在當次呼叫使用，不進歷史與記憶


class EventName:
    """Event.event 的內建名稱"""

    STREAM_RESET = "stream_reset"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TOOL_ERROR = "tool_error"
    TITLE_UPDATE = "title_update"
    EMOTION = "emotion"
    AUDIO = "audio"
    SUBTITLE = "subtitle"
    LIPSYNC = "lipsync"
    DIALOGUE = "dialogue"
    HEARTBEAT_STARTED = "heartbeat_started"
    HEARTBEAT_FINISHED = "heartbeat_finished"
    ACTIVE = "active"
    PET = "pet"
    IDLE = "idle"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    DELEGATE_STARTED = "delegate_started"
    DELEGATE_FINISHED = "delegate_finished"
    CONTEXT_COMPACTED = "context_compacted"
    PLAN_UPDATED = "plan_updated"
    WORKER_PROGRESS = "worker_progress"


class ResponseError:
    """OutgoingResponse.error 的已知錯誤分類"""

    QUOTA = "quota"
    NETWORK = "network"
    CONTEXT_OVERFLOW = "context_overflow"
    PAUSED = "paused"
    UNKNOWN = "unknown"
