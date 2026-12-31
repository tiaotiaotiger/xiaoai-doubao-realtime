"""
小爱音箱 Pro (LX06) x 火山引擎「豆包端到端实时语音大模型」服务端
- 离线待机：本机 sherpa-onnx 唤醒词检测（豆包豆包 / 你好豆包），待机零 Token 消耗
- 实时通话：直连 wss://openspeech.bytedance.com/api/v3/realtime/dialogue（PCM 16kHz 入 / 24kHz 出）
- 自动静默拦截原版小爱同学，避免抢话冲突
- 25 秒无对话自动结束会话，节省免费额度
"""
import asyncio
from collections import deque
import dataclasses
import datetime
import gzip
import hashlib
import json
import os
import random
import re
import struct
import sys
import threading
import time
import uuid

import numpy as np
import sherpa_onnx
import websockets

import amap_nav
import music_player

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
CHAT_LOG_DIR = os.path.join(BASE_DIR, "chat_logs")
USAGE_LEDGER_PATH = os.path.join(BASE_DIR, "usage_ledger.jsonl")
USAGE_TOTALS_PATH = os.path.join(BASE_DIR, "usage_totals.json")


def log_chat(role: str, text: str):
    """按日期将对话与唤醒记录追加写入 D:\\open-xiaoai\\chat_logs\\YYYY-MM-DD.jsonl"""
    try:
        os.makedirs(CHAT_LOG_DIR, exist_ok=True)
        now = datetime.datetime.now()
        path = os.path.join(CHAT_LOG_DIR, f"{now.strftime('%Y-%m-%d')}.jsonl")
        rec = {
            "time": now.strftime("%H:%M:%S"),
            "date": now.strftime("%Y-%m-%d"),
            "role": role,
            "text": text,
        }
        with open(path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # 实时顺手刷新 index.html，确保浏览器直接按 F5 刷新也能立刻看到最新对话
        try:
            import open_chat_logs
            open_chat_logs.build_html()
        except Exception:
            pass
    except Exception:
        pass

# ==================== 火山引擎豆包实时语音配置（从 config.json 读取，零硬编码密钥） ====================
if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError(
        f"未找到配置文件 {CONFIG_PATH}，请先复制 config.example.json 为 config.json 并填入火山引擎密钥。"
    )

with open(CONFIG_PATH, "r", encoding="utf-8") as _fp:
    CFG = json.load(_fp)

VOLC = CFG["volcengine"]
AST = CFG["assistant"]
SRV = CFG["server"]

API_KEY = VOLC.get("api_key", "")
APP_ID = VOLC.get("app_id", "")
ACCESS_TOKEN = VOLC.get("access_token", "")
RESOURCE_ID = VOLC.get("resource_id", "volc.speech.dialog")
APP_KEY = VOLC.get("app_key", "PlgvMymc7f3tQnJ6")
WS_URL = VOLC.get("ws_url", "wss://openspeech.bytedance.com/api/v3/realtime/dialogue")
MODEL = VOLC.get("model", "1.2.1.1")


def build_auth_headers() -> dict:
    headers = {
        "X-Api-Resource-Id": RESOURCE_ID,
        "X-Api-App-Key": APP_KEY,
        "X-Api-Connect-Id": str(uuid.uuid4()),
    }
    if API_KEY:
        headers["X-Api-Key"] = API_KEY
    else:
        headers["X-Api-App-ID"] = APP_ID
        headers["X-Api-Access-Key"] = ACCESS_TOKEN
    return headers


WEBSEARCH = VOLC.get("websearch", {})
WEBSEARCH_API_KEY = WEBSEARCH.get("api_key", "")
WEBSEARCH_TYPE = WEBSEARCH.get("type", "web_custom_api")
WEBSEARCH_ENABLED = bool(WEBSEARCH.get("enabled", False) and WEBSEARCH_API_KEY and not WEBSEARCH_API_KEY.startswith("YOUR_"))

USER_LOCATION = AST.get("user_location", "中国北京")
BOT_NAME = AST.get("bot_name", "小何")
SYSTEM_ROLE = (
    f"你是家里音箱助手{BOT_NAME}，音色是小何，底层是火山引擎豆包端到端语音。"
    "像朋友聊天，自然口语，两三句说完，不要像讲课、不要列提纲。"
    "点歌只回好的，不念歌词。"
)
if WEBSEARCH_ENABLED:
    SYSTEM_ROLE += (
        f"家在{USER_LOCATION}。"
        "严禁搜索闲聊、常识、百科、模型、音色、token费用。"
        "用户明确问新闻、路况、股价、金价、黄金、汇率时必须联网搜索，根据结果简短说出现价。"
        "天气走本地查询，不要用搜索。"
        "没说城市就按南京浦口。"
    )
else:
    SYSTEM_ROLE += f"家在{USER_LOCATION}。没有实时搜索。天气问路由系统处理，闲聊直接答。"
NAV = amap_nav.AmapNav(CFG.get("amap", {}))
HOME_ADDRESS = AST.get("home_address", "")
if HOME_ADDRESS:
    SYSTEM_ROLE += (
        f"家在{HOME_ADDRESS}，问路默认从家走，最近地铁天润城站（3号线）。不要反问出发地。"
    )
SPEAKING_STYLE = AST.get("speaking_style", "口语自然，像聊天，两三句说完。")
SPEAKER = VOLC.get("speaker", "zh_female_xiaohe_jupiter_bigtts")
SPEECH_RATE = max(-50, min(100, int(AST.get("speech_rate", 30))))
XIAOHE_VOICE_DIR = os.path.join(BASE_DIR, "xiaohe_voices")
XIAOHE_DYN_CACHE_DIR = os.path.join(XIAOHE_VOICE_DIR, "dyn_cache")
HELLO_PCM_PATH = os.path.join(BASE_DIR, AST.get("hello_pcm_path", "hello_xiaohe_zai.pcm"))
SAY_HELLO = ""
SESSION_IDLE_TIMEOUT = float(AST.get("session_idle_timeout", 10.0))
ECHO_GUARD_SEC = float(AST.get("echo_guard_sec", 0.8))
# 本地「在」很短，尾音保护必须短，否则会话建好后用户开口的前一两字会被回声窗吃掉
HELLO_ECHO_GUARD_SEC = float(AST.get("hello_echo_guard_sec", 0.22))
SPEECH_PREROLL_FRAMES = 5  # ~450ms @90ms/帧，补上 VAD 起振前的字头
# 句尾继续上传静音，略长于 ASR end_smooth_window_ms，便于豆包断句；之后的空闲静音不再消耗 token
SPEECH_HANGOVER_SEC = float(AST.get("speech_hangover_sec", 0.9))
MODELS_DIR = os.path.normpath(os.path.join(BASE_DIR, SRV.get("models_dir", "./models")))

VOICE_BANK_TEXTS = {
    "zai": "在",
    "haode": "好的",
    "connected": "已连接",
    "meizhaodao": "抱歉，没有找到",
    "zanshimeizhaodao": "暂时没有找到",
    "jiazai_shibai": "加载失败了",
    "yijingzanting": "已经暂停",
    "yijingtingzhi": "已经停止",
    "timer_30m": "好，半个小时后帮你关掉",
    "timer_60m": "好，一个小时后帮你关掉",
    "danquxunhuan": "已切换为单曲循环",
    "suijibofang": "已切换为随机播放",
    "shunxubofang": "已切换为顺序播放",
    "no_seek": "这首歌暂时不支持跳转",
    "no_next_single": "现在只有这一首歌，想听别的可以告诉我歌名",
    "no_collection": "还没有播放过合集",
    "no_song": "现在还没有在播放的歌",
    "no_history": "还没有播放记录",
}

# ==================== 协议常量 ====================
PROTOCOL_VERSION = 0x1
HEADER_SIZE = 0x1
HEADER_BYTE0 = (PROTOCOL_VERSION << 4) | HEADER_SIZE

MSG_FULL_CLIENT_REQ = 0x1
MSG_AUDIO_ONLY_REQ = 0x2
MSG_FULL_SERVER_RESP = 0x9
MSG_AUDIO_ONLY_RESP = 0xB
MSG_ERROR_INFO = 0xF

SER_RAW = 0x0
SER_JSON = 0x1
COMP_NONE = 0x0
COMP_GZIP = 0x1

EVT_START_CONN = 1
EVT_FINISH_CONN = 2
EVT_CONN_STARTED = 50
EVT_CONN_FAILED = 51
EVT_CONN_FINISHED = 52
EVT_START_SESSION = 100
EVT_FINISH_SESSION = 102
EVT_SESSION_STARTED = 150
EVT_SESSION_FINISHED = 152
EVT_SESSION_FAILED = 153
EVT_USAGE = 154
EVT_TASK_REQUEST = 200
EVT_SAY_HELLO = 300
EVT_TTS_RESPONSE = 352
EVT_TTS_ENDED = 359
EVT_ASR_INFO = 450
EVT_ASR_RESPONSE = 451
EVT_CHAT_RESPONSE = 550
EVT_CHAT_ENDED = 559
EVT_DIALOG_ERROR = 599

CONNECT_EVENTS = {EVT_START_CONN, EVT_FINISH_CONN, EVT_CONN_STARTED, EVT_CONN_FAILED, EVT_CONN_FINISHED}
CONNECT_SERVER_EVENTS = {EVT_CONN_STARTED, EVT_CONN_FAILED, EVT_CONN_FINISHED}


def build_frame(msg_type: int, serialization: int, event_id: int, payload: bytes, session_id: str | None = None) -> bytes:
    flags = 0x4
    header = bytes([
        HEADER_BYTE0,
        (msg_type << 4) | (flags & 0x0F),
        (serialization << 4) | COMP_NONE,
        0x00,
    ])
    parts = [header, struct.pack(">I", event_id)]
    if event_id not in CONNECT_EVENTS:
        sid_bytes = (session_id or "").encode("utf-8")
        parts.append(struct.pack(">I", len(sid_bytes)))
        parts.append(sid_bytes)
    parts.append(struct.pack(">I", len(payload)))
    parts.append(payload)
    return b"".join(parts)


def build_json_frame(event_id: int, obj: dict, session_id: str | None = None) -> bytes:
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    return build_frame(MSG_FULL_CLIENT_REQ, SER_JSON, event_id, raw, session_id)


def build_audio_frame(session_id: str, audio_bytes: bytes) -> bytes:
    return build_frame(MSG_AUDIO_ONLY_REQ, SER_RAW, EVT_TASK_REQUEST, audio_bytes, session_id)


def decode_frame(data: bytes) -> dict:
    if len(data) < 4:
        raise ValueError("frame too short")
    header_words = data[0] & 0x0F
    offset = header_words * 4
    b1, b2 = data[1], data[2]
    msg_type = (b1 >> 4) & 0x0F
    flags = b1 & 0x0F
    serialization = (b2 >> 4) & 0x0F
    compression = b2 & 0x0F

    frame = {
        "msg_type": msg_type,
        "flags": flags,
        "serialization": serialization,
        "event_id": None,
        "session_id": None,
        "error_code": None,
        "payload": b"",
    }

    if msg_type == MSG_ERROR_INFO:
        frame["error_code"] = struct.unpack_from(">I", data, offset)[0]
        offset += 4

    seq_bits = flags & 0x03
    if seq_bits in (0x01, 0x03):
        offset += 4

    if (flags & 0x04) == 0x04:
        frame["event_id"] = struct.unpack_from(">I", data, offset)[0]
        offset += 4

    eid = frame["event_id"]
    if eid is not None:
        if eid in CONNECT_SERVER_EVENTS:
            if offset + 4 <= len(data):
                cid_len = struct.unpack_from(">I", data, offset)[0]
                if len(data) - (offset + 4) >= cid_len + 4:
                    offset += 4 + cid_len
        elif eid not in CONNECT_EVENTS:
            sid_len = struct.unpack_from(">I", data, offset)[0]
            offset += 4
            if sid_len > 0:
                frame["session_id"] = data[offset:offset + sid_len].decode("utf-8", errors="ignore")
                offset += sid_len

    if offset + 4 <= len(data):
        payload_len = struct.unpack_from(">I", data, offset)[0]
        offset += 4
        payload = data[offset:offset + payload_len]
        if compression == COMP_GZIP and payload:
            payload = gzip.decompress(payload)
        frame["payload"] = payload

    return frame


# ==================== 本地离线唤醒引擎 ====================
class LocalKWS:
    def __init__(self, models_dir: str):
        self.spotter = sherpa_onnx.KeywordSpotter(
            provider="cpu",
            num_threads=1,
            max_active_paths=8,
            keywords_score=2.0,
            keywords_threshold=0.15,
            num_trailing_blanks=0,
            keywords_file=os.path.join(models_dir, "keywords.txt"),
            tokens=os.path.join(models_dir, "tokens.txt"),
            encoder=os.path.join(models_dir, "encoder.onnx"),
            decoder=os.path.join(models_dir, "decoder.onnx"),
            joiner=os.path.join(models_dir, "joiner.onnx"),
        )
        self.stream = self.spotter.create_stream()

    def feed(self, pcm_bytes: bytes) -> str | None:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self.stream.accept_waveform(16000, samples)
        while self.spotter.is_ready(self.stream):
            self.spotter.decode_stream(self.stream)
            res = self.spotter.get_result(self.stream)
            if res:
                self.spotter.reset_stream(self.stream)
                return res.strip()
        return None

    def reset(self):
        self.spotter.reset_stream(self.stream)


# ==================== 唤醒与 ASR 专项诊断结构（三段音频统计，脱敏，不存录音） ====================
@dataclasses.dataclass
class AudioStageStat:
    frames: int = 0
    nonzero_frames: int = 0
    rms_sum: float = 0.0
    max_rms: float = 0.0
    max_peak: int = 0
    nonzero_ratio_sum: float = 0.0

    def record(self, pcm: bytes):
        self.frames += 1
        if not pcm:
            return
        arr = np.frombuffer(pcm, dtype=np.int16)
        if len(arr) == 0:
            return
        nz = int(np.count_nonzero(arr))
        ratio = nz / len(arr)
        self.nonzero_ratio_sum += ratio
        if nz > 0:
            self.nonzero_frames += 1
        peak = int(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))
        self.rms_sum += rms
        if rms > self.max_rms:
            self.max_rms = rms
        if peak > self.max_peak:
            self.max_peak = peak

    def fmt(self) -> str:
        if self.frames == 0:
            return "f=0"
        avg_rms = self.rms_sum / self.frames
        avg_nz = (self.nonzero_ratio_sum / self.frames) * 100.0
        return f"f={self.frames},avgR={avg_rms:.1f},maxR={self.max_rms:.1f},pk={self.max_peak},nz={avg_nz:.0f}%"


# 火山引擎豆包端到端实时语音：元/百万 token（后付费）
TOKEN_PRICE_PER_MILLION = {
    "input_text_tokens": 10.0,
    "input_audio_tokens": 80.0,
    "cached_text_tokens": 5.0,
    "cached_audio_tokens": 5.0,
    "output_text_tokens": 80.0,
    "output_audio_tokens": 300.0,
}
USAGE_TOKEN_KEYS = tuple(TOKEN_PRICE_PER_MILLION.keys())
MIC_FRAME_SEC = 2880 / 2 / 16000  # 16kHz s16le 2880 字节/帧 ≈ 90ms
TTS_BYTES_PER_SEC = 24000 * 2  # 24kHz s16le


def _fmt_cny(yuan: float) -> str:
    if yuan <= 0:
        return "¥0"
    return f"¥{yuan:.4f}"


@dataclasses.dataclass
class SessionUsage:
    turns: int = 0
    tts_out_bytes: int = 0
    official: dict = dataclasses.field(default_factory=lambda: {k: 0 for k in USAGE_TOKEN_KEYS})
    saw_official: bool = False

    def add_official(self, payload: dict):
        blob = payload.get("usage") if isinstance(payload.get("usage"), dict) else payload
        self.turns += 1
        self.saw_official = True
        for k in USAGE_TOKEN_KEYS:
            self.official[k] += int(blob.get(k) or 0)

    def format_report(self, uploaded_frames: int = 0) -> str:
        if self.saw_official:
            total = sum(self.official.values())
            cost = sum(
                self.official[k] * TOKEN_PRICE_PER_MILLION[k] / 1_000_000
                for k in USAGE_TOKEN_KEYS
            )
            parts = " ".join(f"{k.replace('_tokens', '')}={self.official[k]}" for k in USAGE_TOKEN_KEYS)
            return (
                f"💰 本轮用量(服务端) turns={self.turns} {parts} "
                f"合计={total} token 约{_fmt_cny(cost)}"
            )
        in_sec = uploaded_frames * MIC_FRAME_SEC
        out_sec = self.tts_out_bytes / TTS_BYTES_PER_SEC if TTS_BYTES_PER_SEC else 0.0
        in_tok = int(round(in_sec * 6.25))
        out_tok = int(round(out_sec * 25.0))
        cost = in_tok * 80 / 1_000_000 + out_tok * 300 / 1_000_000
        return (
            f"💰 本轮用量(预计量) "
            f"上传人声={in_sec:.1f}s≈{in_tok}token "
            f"小何出声={out_sec:.1f}s≈{out_tok}token "
            f"音频合计≈{in_tok + out_tok} token 约{_fmt_cny(cost)}"
        )

    def to_record(self, uploaded_frames: int = 0) -> dict:
        if self.saw_official:
            tokens = {k: int(self.official.get(k) or 0) for k in USAGE_TOKEN_KEYS}
            source = "official"
        else:
            in_tok = int(round(uploaded_frames * MIC_FRAME_SEC * 6.25))
            out_tok = int(round((self.tts_out_bytes / TTS_BYTES_PER_SEC) * 25.0)) if TTS_BYTES_PER_SEC else 0
            tokens = {k: 0 for k in USAGE_TOKEN_KEYS}
            tokens["input_audio_tokens"] = in_tok
            tokens["output_audio_tokens"] = out_tok
            source = "estimate"
        cost = sum(tokens[k] * TOKEN_PRICE_PER_MILLION[k] / 1_000_000 for k in USAGE_TOKEN_KEYS)
        return {
            "source": source,
            "turns": self.turns,
            "tokens": tokens,
            "total_tokens": sum(tokens.values()),
            "cost_yuan": round(cost, 6),
        }


def persist_session_usage(usage: SessionUsage, uploaded_frames: int, reason: str, session_seq: int):
    rec = usage.to_record(uploaded_frames)
    rec.update({
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "session_seq": session_seq,
        "reason": reason,
    })
    try:
        with open(USAGE_LEDGER_PATH, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass
    try:
        totals = {
            "updated_at": rec["ts"],
            "sessions": 0,
            "official_sessions": 0,
            "estimate_sessions": 0,
            "tokens": {k: 0 for k in USAGE_TOKEN_KEYS},
            "cost_yuan": 0.0,
        }
        if os.path.exists(USAGE_TOTALS_PATH):
            with open(USAGE_TOTALS_PATH, "r", encoding="utf-8") as fp:
                loaded = json.load(fp) or {}
            if isinstance(loaded, dict):
                totals.update(loaded)
                tok = totals.setdefault("tokens", {})
                for k in USAGE_TOKEN_KEYS:
                    tok[k] = int(tok.get(k) or 0)
        totals["sessions"] = int(totals.get("sessions") or 0) + 1
        key = "official_sessions" if rec["source"] == "official" else "estimate_sessions"
        totals[key] = int(totals.get(key) or 0) + 1
        for k in USAGE_TOKEN_KEYS:
            totals["tokens"][k] = int(totals["tokens"].get(k) or 0) + int(rec["tokens"].get(k) or 0)
        totals["cost_yuan"] = round(float(totals.get("cost_yuan") or 0) + float(rec["cost_yuan"] or 0), 6)
        totals["updated_at"] = rec["ts"]
        tmp = USAGE_TOTALS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(totals, fp, ensure_ascii=False, indent=2)
        os.replace(tmp, USAGE_TOTALS_PATH)
    except Exception:
        pass


@dataclasses.dataclass
class WakeupDiag:
    session_seq: int
    session_id: str = ""
    keyword: str = ""
    t_wakeup: float = 0.0
    t_hello_start: float = 0.0
    t_hello_end: float = 0.0
    t_ws_ready: float = 0.0
    t_first_mic: float = 0.0
    t_first_upload: float = 0.0
    t_first_speech: float = 0.0
    t_first_interim: float = 0.0
    t_first_final: float = 0.0
    mic_total_frames: int = 0
    mic_speech_frames: int = 0
    mic_silent_frames: int = 0
    echo_filtered_frames: int = 0
    ring_replayed_frames: int = 0
    ring_dropped_frames: int = 0
    uploaded_frames: int = 0
    skip_upload_frames: int = 0
    raw_stat: AudioStageStat = dataclasses.field(default_factory=AudioStageStat)
    filtered_stat: AudioStageStat = dataclasses.field(default_factory=AudioStageStat)
    uploaded_stat: AudioStageStat = dataclasses.field(default_factory=AudioStageStat)
    raw_asr_text: str = ""
    cleaned_asr_text: str = ""
    mic_recovered: bool = False
    usage: SessionUsage = dataclasses.field(default_factory=SessionUsage)

    def diagnose_idle_reason(self) -> str:
        if self.mic_total_frames == 0:
            return "no_mic_data(麦克风无帧输入)"
        if self.raw_stat.nonzero_frames == 0:
            return "raw_mic_all_zero(音箱麦克风原始PCM全零/静音)"
        if self.uploaded_frames == 0:
            return "not_uploaded(音频未上传到豆包)"
        if self.uploaded_stat.nonzero_frames == 0:
            return "uploaded_all_zero(上传音频全零，可能被回声过滤误杀)"
        if self.ring_dropped_frames > 0:
            return f"ring_overflow(建连期环形缓冲溢出丢帧={self.ring_dropped_frames})"
        if self.mic_speech_frames == 0:
            return "low_volume_or_no_speech(未检测到高于底噪的人声)"
        if self.t_first_interim == 0.0 and self.t_first_final == 0.0:
            return "no_asr_from_doubao(已上传有效人声但豆包未返回转写)"
        return "normal_idle_after_dialog"

    def format_summary(self, end_reason: str) -> str:
        def rel(t: float) -> str:
            return f"{(t - self.t_wakeup) * 1000:.0f}ms" if (t > 0 and self.t_wakeup > 0) else "null"
        diag = self.diagnose_idle_reason() if end_reason == "idle_timeout" else end_reason
        return (
            f"📋 [WAKEUP_DIAG seq={self.session_seq} sid={self.session_id or 'none'}] "
            f"hello={rel(self.t_hello_start)}~{rel(self.t_hello_end)} ws_ready={rel(self.t_ws_ready)} "
            f"first_mic={rel(self.t_first_mic)} first_up={rel(self.t_first_upload)} "
            f"first_speech={rel(self.t_first_speech)} interim={rel(self.t_first_interim)} final={rel(self.t_first_final)} | "
            f"frames(tot={self.mic_total_frames},speech={self.mic_speech_frames},silent={self.mic_silent_frames},"
            f"echo_cut={self.echo_filtered_frames},skip={self.skip_upload_frames},"
            f"ring={self.ring_replayed_frames}/drop={self.ring_dropped_frames},up={self.uploaded_frames}) | "
            f"raw[{self.raw_stat.fmt()}] filt[{self.filtered_stat.fmt()}] up[{self.uploaded_stat.fmt()}] "
            f"recover={self.mic_recovered} diag={diag}"
        )


# ==================== 豆包实时语音桥接核心 ====================
class DoubaoBridge:
    def __init__(self, kws: LocalKWS):
        self.kws = kws
        self.xiaoai_ws = None
        self.xiaoai_send_lock = asyncio.Lock()
        self.pending_rpc: dict[str, asyncio.Future] = {}

        self.doubao_ws = None
        self.session_id: str | None = None
        self._session_seq: int = 0
        self.in_session = False
        self._connecting_session = False
        self.is_bot_speaking = False
        self._playing_chunk = False
        self._play_gen = 0
        self._drop_tts = False
        self._nav_state = ""  # "" / "lookup" / "speak"
        self._nav_buffer: list[bytes] = []
        self._nav_buffer_ended = False
        self._nav_task: asyncio.Task | None = None
        self._nav_last: amap_nav.NavIntent | None = None
        self._music_ctx: dict | None = None
        self._nav_reply_id = ""
        self._nav_text = ""
        self._interrupt_flag = False
        self._led_state = "off"
        self._led_gen = 0
        self._led_lock = asyncio.Lock()
        self._last_xiaoai_wakeup = 0.0
        self._native_ignore_until = 0.0  # 转交酷狗/米家后短时忽略底层回传的假唤醒事件
        self.playback_end_time = 0.0  # 精确追踪音箱喇叭实际播完的时间戳（防回声）
        self._echo_guard_sec = ECHO_GUARD_SEC
        self.last_activity = 0.0
        self._speech_hangover_until = 0.0
        self.audio_in_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=240)
        self.audio_out_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=400)
        # 扩容至 100 帧 (~9.0秒，仅 ~280KB 内存，不落盘)，彻底防止豆包建连 3~5 秒期间把用户刚说完的指令挤出丢弃！
        self._pre_connect_ring: deque[tuple[int, bytes]] = deque(maxlen=100)
        self._speech_preroll: deque[bytes] = deque(maxlen=SPEECH_PREROLL_FRAMES)
        self._recent_mic_probe: deque[dict] = deque(maxlen=20)
        self._noise_floor_rms: float = 20.0
        self._wakeup_diag: WakeupDiag | None = None
        self._hello_played_ts: float = 0.0
        self._session_tasks: list[asyncio.Task] = []
        self._last_asr_text = ""
        self._pending_cmd_text = ""
        self._pending_cmd_type = ""
        self._last_presearch_key = None
        self._last_first_intent_ts = 0.0
        self._last_presearch_ts = 0.0
        self._last_wakeup_ts = time.monotonic()  # "free_music" | "native"
        self._pending_cmd_task: asyncio.Task | None = None
        self._music_task: asyncio.Task | None = None
        self._music_cancel_evt: threading.Event | None = None
        self._presearch_task: asyncio.Task | None = None
        self._last_presearch_key: tuple | None = None
        self._last_wakeup_ts: float = 0.0
        self._last_first_intent_ts: float = 0.0
        self._last_presearch_ts: float = 0.0
        self._last_wait_ms: float = 0.0
        self._active_trace: music_player.PerfTrace | None = None
        self._watchdog_task: asyncio.Task | None = None
        self._chapter_watch_task: asyncio.Task | None = None
        self._sleep_timer_task: asyncio.Task | None = None
        self._sleep_timer_end: float = 0.0
        self._manual_stop_or_pause: bool = False
        self._last_music_push_ts: float = 0.0
        self._playlist_continue_task: asyncio.Task | None = None
        self._last_xiaoai_play_state: str = ""
        self._hello_pcm = b""
        self._native_tip_muted = False
        self._voice_bank: dict[str, bytes] = {}
        self._dyn_voice_cache: dict[str, bytes] = {}
        self._voice_cancel_seq: int = 0
        self._local_voice_end_time: float = 0.0
        self._load_xiaohe_voice_bank()

    def _load_xiaohe_voice_bank(self):
        """启动时预加载全部小何高频本地 PCM 与动态缓存到内存，实现 0ms 瞬发响应"""
        if os.path.exists(HELLO_PCM_PATH):
            with open(HELLO_PCM_PATH, "rb") as fp:
                raw_pcm = fp.read()
            self._hello_pcm = raw_pcm[44:] if raw_pcm.startswith(b"RIFF") else raw_pcm
        if os.path.isdir(XIAOHE_VOICE_DIR):
            for fn in os.listdir(XIAOHE_VOICE_DIR):
                if fn.endswith(".pcm"):
                    key = os.path.splitext(fn)[0]
                    try:
                        with open(os.path.join(XIAOHE_VOICE_DIR, fn), "rb") as fp:
                            data = fp.read()
                        self._voice_bank[key] = data[44:] if data.startswith(b"RIFF") else data
                    except Exception:
                        pass
        if "zai" in self._voice_bank and not self._hello_pcm:
            self._hello_pcm = self._voice_bank["zai"]
        if os.path.isdir(XIAOHE_DYN_CACHE_DIR):
            for fn in os.listdir(XIAOHE_DYN_CACHE_DIR):
                if fn.endswith(".pcm"):
                    key = os.path.splitext(fn)[0]
                    try:
                        with open(os.path.join(XIAOHE_DYN_CACHE_DIR, fn), "rb") as fp:
                            self._dyn_voice_cache[key] = fp.read()
                    except Exception:
                        pass
        print(f"🎙️ 已预加载台湾腔小何本地语音库: 固定高频 {len(self._voice_bank)} 条, 动态缓存 {len(self._dyn_voice_cache)} 条", flush=True)

    async def send_xiaoai(self, data):
        ws = self.xiaoai_ws
        if ws is None:
            return
        async with self.xiaoai_send_lock:
            await ws.send(data)

    async def call_xiaoai_rpc(self, command: str, payload=None, timeout=8.0):
        req_id = str(uuid.uuid4())
        req = {"Request": {"id": req_id, "command": command, "payload": payload}}
        fut = asyncio.get_running_loop().create_future()
        self.pending_rpc[req_id] = fut
        try:
            await self.send_xiaoai(json.dumps(req, ensure_ascii=False))
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self.pending_rpc.pop(req_id, None)

    def _set_led(self, state: str):
        """对齐原厂小爱对话灯环：listen=聆听星幻 / think=思考转圈 / speak=说话炫彩 / off=熄灭。"""
        if state != "off" and not self.in_session:
            return
        if state == self._led_state:
            return
        self._led_state = state
        self._led_gen += 1
        asyncio.create_task(self._apply_led(state, self._led_gen))

    async def _apply_led(self, state: str, gen: int):
        async with self._led_lock:
            if gen != self._led_gen or self.xiaoai_ws is None:
                return
            if state == "off":
                cmd = (
                    "ubus -t 1 call led shut '{\"L\":1}' >/dev/null 2>&1; "
                    "ubus -t 1 call led shut '{\"L\":2}' >/dev/null 2>&1; "
                    "ubus -t 1 call led shut '{\"L\":3}' >/dev/null 2>&1; "
                    "ubus -t 1 call led shut_all >/dev/null 2>&1; "
                    "/bin/show_led c >/dev/null 2>&1"
                )
            else:
                led_id = {"listen": 1, "think": 2, "speak": 3}.get(state, 1)
                cmd = f"/bin/show_led {led_id} >/dev/null 2>&1"
            try:
                await self.call_xiaoai_rpc("run_shell", cmd, timeout=3.0)
            except Exception:
                pass

    async def _led_off_now(self):
        self._led_state = "off"
        self._led_gen += 1
        await self._apply_led("off", self._led_gen)

    async def _reset_speaker_idle(self, reason: str = ""):
        """停掉残留 mediaplayer/miplayer 并熄灯。进程重启或断线重连后硬件灯/播放器不会自己清。"""
        self._led_state = "off"
        self._led_gen += 1
        cmd = (
            "killall -9 miplayer 2>/dev/null; "
            "ubus -t 1 call mediaplayer player_play_operation '{\"action\":\"stop\"}' >/dev/null 2>&1; "
            "mphelper pause >/dev/null 2>&1; "
            "ubus -t 1 call led shut '{\"L\":1}' >/dev/null 2>&1; "
            "ubus -t 1 call led shut '{\"L\":2}' >/dev/null 2>&1; "
            "ubus -t 1 call led shut '{\"L\":3}' >/dev/null 2>&1; "
            "ubus -t 1 call led shut_all >/dev/null 2>&1; "
            "/bin/show_led c >/dev/null 2>&1"
        )
        try:
            await self.call_xiaoai_rpc("run_shell", cmd, timeout=3.0)
            if reason:
                print(f"💡 已停止残留播放并熄灯 ({reason})", flush=True)
        except Exception:
            pass

    def _cancel_local_voice(self):
        """立即打断当前正在播报的小何本地提示语音"""
        self._voice_cancel_seq += 1
        self._local_voice_end_time = 0.0

    def _cancel_inflight_music(self):
        """新点歌、暂停、停止或重新唤醒时，立即作废旧检索/预检索/超时恢复任务与旧提示音"""
        self._cancel_local_voice()
        if self._music_cancel_evt is not None:
            self._music_cancel_evt.set()
        if self._presearch_task and not self._presearch_task.done():
            self._presearch_task.cancel()
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
        if self._chapter_watch_task and not self._chapter_watch_task.done():
            self._chapter_watch_task.cancel()
        if self._music_task and not self._music_task.done() and self._music_task is not asyncio.current_task():
            self._music_task.cancel()
        if self._active_trace and self._active_trace.state not in ("PLAYBACK_PROGRESSING", "PLAYBACK_FAILED"):
            self._active_trace.state = "PLAYBACK_CANCELLED"
        music_player.PLAY_STATE.next_seq()
        music_player.close_unused_prebuffers()

    async def _mute_native_wakeup_tip(self):
        """静音原厂 wakeup/tip 提示音，避免和小何「在」叠声。可逆：ln -sfn /usr/share/sound-vendor/XiaoMi /data/sound"""
        if self._native_tip_muted:
            return
        cmd = (
            "mkdir -p /data/sound_custom; rm -f /data/sound_custom/*; "
            "for f in /usr/share/sound-vendor/XiaoMi/*; do "
            "[ -e \"$f\" ] || continue; b=$(basename \"$f\"); "
            "case \"$b\" in wakeup_*|tip_*) ;; *) ln -s \"$f\" \"/data/sound_custom/$b\" ;; esac; "
            "done; rm -f /data/sound; ln -s /data/sound_custom /data/sound"
        )
        try:
            await self.call_xiaoai_rpc("run_shell", cmd, timeout=8.0)
            self._native_tip_muted = True
            print("🔇 已静音原厂小爱唤醒提示音，唤醒只回小何「在」", flush=True)
        except Exception as e:
            print(f"⚠️ 静音原厂提示音失败: {type(e).__name__}", flush=True)

    async def abort_xiaoai(self):
        try:
            self._last_wakeup_ts = time.monotonic()
            # 唤醒小爱时立刻取消在途旧检索防抢播，并记录当前播放进度
            self._cancel_inflight_music()
            st = music_player.PLAY_STATE
            if st.is_playing and not st.is_paused:
                self._manual_stop_or_pause = True
                pos = st.estimated_position()
                st.base_position_sec = pos
                st.is_playing = False
                st.is_paused = True
                music_player.MEMORY.update_progress(pos, st.queue_idx)
            # 毫秒级强杀原版小爱对话与外部 miplayer，同时停止/暂停原生 mediaplayer，确保音乐瞬间静音不盖人声
            await self.call_xiaoai_rpc(
                "run_shell",
                "killall -9 miplayer mico_aivs_lab 2>/dev/null; mphelper pause >/dev/null 2>&1; ubus call mediaplayer player_play_operation '{\"action\":\"stop\"}' >/dev/null 2>&1; (sleep 1; /etc/init.d/mico_aivs_lab start >/dev/null 2>&1) &",
                timeout=5.0,
            )
        except Exception:
            pass

    async def on_xiaoai_hardware_wakeup(self):
        now = time.monotonic()
        if now < self._native_ignore_until:
            return
        if now - self._last_xiaoai_wakeup < 1.8:
            return
        self._last_xiaoai_wakeup = now
        # 1. 立即后台打断原版小爱（同时停掉正在播放的酷狗音乐），绝不让它抢话
        asyncio.create_task(self.abort_xiaoai())
        # 2. 若豆包正在说话 -> 瞬间打断；若待机中 -> 瞬间唤醒豆包
        if self.in_session:
            if self._is_speaker_playing():
                await self.interrupt_speaking("小爱同学")
        else:
            await self.start_doubao_session("小爱同学(硬件极速唤醒)")

    async def play_pcm_to_xiaoai(self, pcm_bytes: bytes):
        if not pcm_bytes or self.xiaoai_ws is None:
            return
        # 按 2400 字节 (50ms @ 24kHz 16-bit) 实时节奏流式推送，避免音箱缓冲区积压导致无法秒打断
        chunk_size = 2400
        gen = self._play_gen
        for i in range(0, len(pcm_bytes), chunk_size):
            if not self.in_session or self._interrupt_flag or gen != self._play_gen:
                return
            chunk = pcm_bytes[i:i + chunk_size]
            now = time.monotonic()
            # 最多只提前推送 120ms 到音箱缓冲，确保随时打断能在 100ms 内静音
            if self.playback_end_time > now + 0.12:
                await asyncio.sleep(self.playback_end_time - now - 0.12)
                if not self.in_session or self._interrupt_flag or gen != self._play_gen:
                    return
                now = time.monotonic()
            self.playback_end_time = max(now, self.playback_end_time) + (len(chunk) / 48000.0)
            stream_obj = {"id": str(uuid.uuid4()), "tag": "play", "bytes": list(chunk)}
            raw = json.dumps(stream_obj, separators=(",", ":")).encode("utf-8")
            await self.send_xiaoai(raw)

    def _is_speaker_playing(self) -> bool:
        if self._pending_cmd_type:
            return False
        # 结合 0.348s 单字“在”精准设置 0.22s 尾音保护期，既防自身“在”字回录又不吞用户紧接着说的第一句话
        if self._interrupt_flag:
            return False
        return (
            self.is_bot_speaking
            or self._playing_chunk
            or not self.audio_out_queue.empty()
            or (time.monotonic() < self.playback_end_time + self._echo_guard_sec)
        )

    def _idle_elapsed(self) -> float:
        """空闲从喇叭真正说完开始算，不能从 TTS 生成结束算，否则长回答会把超时窗口吃掉。"""
        now = time.monotonic()
        anchor = self.last_activity
        if self.playback_end_time > 0:
            anchor = max(anchor, self.playback_end_time)
        local_end = float(getattr(self, "_local_voice_end_time", 0.0) or 0.0)
        if local_end > 0:
            anchor = max(anchor, local_end)
        return now - anchor

    def _enqueue_upload_pcm(self, cur_seq: int, pcm: bytes, diag: WakeupDiag | None):
        if self._connecting_session:
            if len(self._pre_connect_ring) == self._pre_connect_ring.maxlen and diag:
                diag.ring_dropped_frames += 1
            self._pre_connect_ring.append((cur_seq, pcm))
            return
        try:
            self.audio_in_queue.put_nowait(pcm)
        except asyncio.QueueFull:
            pass

    async def interrupt_speaking(self, trigger_kw: str):
        print(f"✋ 检测到打断词 [{trigger_kw}]，瞬间停止豆包播报！", flush=True)
        self._play_gen += 1
        self._drop_tts = self.is_bot_speaking
        self._interrupt_flag = True
        self.is_bot_speaking = False
        self.playback_end_time = 0.0
        self.last_activity = time.monotonic()
        while not self.audio_out_queue.empty():
            try:
                self.audio_out_queue.get_nowait()
            except Exception:
                break
        # 立即清空音箱底层播放缓冲并重新就绪
        try:
            await self.call_xiaoai_rpc("stop_play", None, timeout=2.0)
            await self.call_xiaoai_rpc(
                "start_play",
                {"pcm": "noop", "channels": 1, "bits_per_sample": 16, "sample_rate": 24000, "period_size": 360, "buffer_size": 1440},
                timeout=2.0,
            )
        except Exception:
            pass
        self._interrupt_flag = False
        if self.in_session:
            self._set_led("listen")

    async def start_doubao_session(self, keyword: str):
        if self.in_session:
            return
        self._session_seq += 1
        my_seq = self._session_seq
        self.in_session = True
        self._connecting_session = True
        now = time.monotonic()
        self.last_activity = now
        self._speech_hangover_until = 0.0
        self.is_bot_speaking = False
        self._drop_tts = False
        self._reset_nav()
        self._nav_last = None
        self._music_ctx = None
        self._interrupt_flag = False
        self.playback_end_time = 0.0
        self._last_asr_text = ""
        self._pending_cmd_text = ""
        self._pending_cmd_type = ""
        self._last_presearch_key = None
        self._last_first_intent_ts = 0.0
        self._last_presearch_ts = 0.0
        self._last_wakeup_ts = now
        self._pre_connect_ring.clear()
        self._speech_preroll.clear()
        diag = WakeupDiag(session_seq=my_seq, keyword=keyword, t_wakeup=now)
        self._wakeup_diag = diag

        if self._pending_cmd_task and not self._pending_cmd_task.done():
            self._pending_cmd_task.cancel()
        self._pending_cmd_task = None
        while not self.audio_in_queue.empty():
            self.audio_in_queue.get_nowait()
        while not self.audio_out_queue.empty():
            self.audio_out_queue.get_nowait()

        print(f"🔥 唤醒成功 [seq={my_seq}|{keyword}]，0ms 本地极速应答 + 并行连接豆包...", flush=True)
        log_chat("system", f"唤醒成功（{keyword}）")
        self._set_led("listen")
        if self._hello_pcm:
            hello_dur = len(self._hello_pcm) / 48000.0
            diag.t_hello_start = time.monotonic()
            diag.t_hello_end = diag.t_hello_start + hello_dur
            self._hello_played_ts = diag.t_hello_start
            # 从当前时刻起算「在」的时长，避免预置 hello_end 后再被 play_pcm 累加一次（否则回声窗拖到 ~1.5s）
            self._echo_guard_sec = HELLO_ECHO_GUARD_SEC
            self.playback_end_time = diag.t_hello_start
            asyncio.create_task(self.play_pcm_to_xiaoai(self._hello_pcm))
        headers = build_auth_headers()
        try:
            ws = await websockets.connect(
                WS_URL,
                additional_headers=headers,
                max_size=16 * 1024 * 1024,
                ping_interval=20,
                ping_timeout=20,
            )
            if my_seq != self._session_seq or not self.in_session:
                await ws.close()
                return
            self.doubao_ws = ws

            # 1. StartConnection
            await ws.send(build_json_frame(EVT_START_CONN, {}))
            raw = await asyncio.wait_for(ws.recv(), timeout=8.0)
            f = decode_frame(raw)
            if f["event_id"] != EVT_CONN_STARTED:
                raise RuntimeError(f"StartConnection 失败: event={f['event_id']} payload={f['payload']}")

            # 2. StartSession
            sid = f"sid-{int(time.time() * 1000)}"
            self.session_id = sid
            diag.session_id = sid
            start_payload = {
                "asr": {
                    "extra": {
                        "end_smooth_window_ms": 800,
                    }
                },
                "dialog": {
                    "bot_name": BOT_NAME,
                    "system_role": SYSTEM_ROLE,
                    "speaking_style": SPEAKING_STYLE,
                    "extra": {
                        "input_mod": "keep_alive",
                        "model": MODEL,
                        "enable_volc_websearch": WEBSEARCH_ENABLED,
                        "enable_music": False,
                    },
                },
                "tts": {
                    "speaker": SPEAKER,
                    "audio_config": {
                        "channel": 1,
                        "format": "pcm_s16le",
                        "sample_rate": 24000,
                        "speech_rate": SPEECH_RATE,
                    },
                },
            }
            if WEBSEARCH_ENABLED:
                loc = AST.get("location") or {}
                if loc:
                    start_payload["dialog"]["location"] = {
                        "city": loc.get("city") or "",
                        "district": loc.get("district") or "",
                        "country": loc.get("country") or "中国",
                        "country_code": loc.get("country_code") or "CN",
                    }
                start_payload["dialog"]["extra"].update({
                    "volc_websearch_type": WEBSEARCH_TYPE,
                    "volc_websearch_api_key": WEBSEARCH_API_KEY,
                    "volc_websearch_result_count": int(WEBSEARCH.get("result_count", 1)),
                })
            await ws.send(build_json_frame(EVT_START_SESSION, start_payload, sid))
            raw = await asyncio.wait_for(ws.recv(), timeout=8.0)
            f = decode_frame(raw)
            if f["event_id"] != EVT_SESSION_STARTED:
                raise RuntimeError(f"StartSession 失败: event={f['event_id']} payload={f['payload']}")

            if my_seq != self._session_seq or not self.in_session:
                await ws.close()
                return

            diag.t_ws_ready = time.monotonic()
            self._connecting_session = False
            print(f"✅ 豆包实时语音会话已建立 (seq={my_seq}, sid={sid}, 建连={(diag.t_ws_ready - now)*1000:.0f}ms)", flush=True)

            if SAY_HELLO:
                await ws.send(build_json_frame(EVT_SAY_HELLO, {"content": SAY_HELLO}, sid))

            # 启动发送/接收/播放/超时与麦克风自恢复监控协程（全部绑定 my_seq）
            self._session_tasks = [
                asyncio.create_task(self._doubao_recv_loop(ws, my_seq)),
                asyncio.create_task(self._doubao_send_loop(ws, sid, my_seq)),
                asyncio.create_task(self._audio_play_loop(my_seq)),
                asyncio.create_task(self._idle_watchdog(my_seq)),
            ]
        except Exception as e:
            self._connecting_session = False
            print(f"❌ 豆包实时语音连接失败 (seq={my_seq}): {e}", flush=True)
            await self.stop_doubao_session("connect_failed", expected_seq=my_seq)

    async def stop_doubao_session(self, reason: str = "done", expected_seq: int | None = None):
        # 严格生命周期隔离：旧会话退出绝不允许误关新会话！
        if expected_seq is not None and expected_seq != self._session_seq:
            return
        if not self.in_session and self.doubao_ws is None:
            return
        cur_seq = self._session_seq
        self.in_session = False
        self._connecting_session = False
        self.is_bot_speaking = False
        self._reset_nav()
        ws = self.doubao_ws
        sid = self.session_id
        self.doubao_ws = None
        self.session_id = None

        for t in self._session_tasks:
            if not t.done():
                t.cancel()
        self._session_tasks.clear()

        if ws is not None:
            try:
                if sid:
                    await ws.send(build_json_frame(EVT_FINISH_SESSION, {}, sid))
                await ws.send(build_json_frame(EVT_FINISH_CONN, {}))
            except Exception:
                pass
            try:
                await ws.close()
            except Exception:
                pass

        if self._wakeup_diag and self._wakeup_diag.session_seq == cur_seq:
            print(self._wakeup_diag.format_summary(reason), flush=True)
            print(self._wakeup_diag.usage.format_report(self._wakeup_diag.uploaded_frames), flush=True)
            persist_session_usage(
                self._wakeup_diag.usage,
                self._wakeup_diag.uploaded_frames,
                reason,
                cur_seq,
            )

        self.kws.reset()
        await self._led_off_now()
        print(f"👋 豆包会话已结束 (seq={cur_seq}, {reason})，已断开。此后待机 0 token。", flush=True)

    async def _doubao_send_loop(self, ws, sid: str, my_seq: int):
        diag = self._wakeup_diag if (self._wakeup_diag and self._wakeup_diag.session_seq == my_seq) else None
        try:
            # 1. 先补发豆包建连期间在内存环形缓冲中缓存的当前会话有效语音帧（已做采集端防回声过滤）
            while self._pre_connect_ring and self.in_session and self._session_seq == my_seq and self.doubao_ws is ws:
                f_seq, chunk = self._pre_connect_ring.popleft()
                if f_seq != my_seq:
                    continue
                if diag:
                    diag.ring_replayed_frames += 1
                    diag.uploaded_frames += 1
                    diag.uploaded_stat.record(chunk)
                    if diag.t_first_upload == 0.0:
                        diag.t_first_upload = time.monotonic()
                await ws.send(build_audio_frame(sid, chunk))

            # 2. 持续上传实时麦克风音频帧（采集端已过滤回声，消费端不再滞后二次错杀）
            while self.in_session and self._session_seq == my_seq and self.doubao_ws is ws:
                chunk = await self.audio_in_queue.get()
                if diag:
                    diag.uploaded_frames += 1
                    diag.uploaded_stat.record(chunk)
                    if diag.t_first_upload == 0.0:
                        diag.t_first_upload = time.monotonic()
                await ws.send(build_audio_frame(sid, chunk))
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"⚠️ 发送音频异常 (seq={my_seq}): {e}", flush=True)
            asyncio.create_task(self.stop_doubao_session("send_error", expected_seq=my_seq))

    async def _audio_play_loop(self, my_seq: int):
        try:
            while self.in_session and self._session_seq == my_seq:
                pcm = await self.audio_out_queue.get()
                self._playing_chunk = True
                try:
                    await self.play_pcm_to_xiaoai(pcm)
                finally:
                    self._playing_chunk = False
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"⚠️ 播放音频异常: {e}", flush=True)

    async def _idle_watchdog(self, my_seq: int):
        try:
            recovered_once = False
            while self.in_session and self._session_seq == my_seq:
                await asyncio.sleep(1.5)
                diag = self._wakeup_diag if (self._wakeup_diag and self._wakeup_diag.session_seq == my_seq) else None
                # 自动检测并恢复麦克风无数据或全零静音（防止原厂进程重启瞬间抢占/静音录音通道）
                need_recover = (
                    diag
                    and not recovered_once
                    and (time.monotonic() - diag.t_wakeup) >= 3.0
                    and (
                        diag.mic_total_frames == 0
                        or (diag.raw_stat.frames >= 25 and diag.raw_stat.nonzero_frames == 0)
                    )
                )
                if need_recover:
                    recovered_once = True
                    diag.mic_recovered = True
                    reason_tag = "无麦克风帧" if diag.mic_total_frames == 0 else "原始PCM连续全零"
                    print(f"🛠️ [MIC_RECOVER seq={my_seq}] 唤醒3秒检测到{reason_tag}，自动重启 start_recording 恢复采集", flush=True)
                    try:
                        await self.call_xiaoai_rpc("stop_recording", None, timeout=2.0)
                    except Exception:
                        pass
                    try:
                        await self.call_xiaoai_rpc(
                            "start_recording",
                            {"pcm": "noop", "channels": 1, "bits_per_sample": 16, "sample_rate": 16000, "period_size": 360, "buffer_size": 1440},
                            timeout=3.0,
                        )
                    except Exception:
                        pass
                idle_sec = self._idle_elapsed()
                if not self._is_speaker_playing() and idle_sec > SESSION_IDLE_TIMEOUT:
                    print(
                        f"⏱️ 会话空闲 {idle_sec:.1f}s > {SESSION_IDLE_TIMEOUT:.0f}s（从播报结束起算），结束对话",
                        flush=True,
                    )
                    asyncio.create_task(self.stop_doubao_session("idle_timeout", expected_seq=my_seq))
                    return
        except asyncio.CancelledError:
            pass

    async def play_local_pcm_direct(self, pcm_bytes: bytes):
        """
        统一小何本地音频直推通道（24kHz 16-bit mono PCM）：
        不依赖活跃豆包会话，随时可用、支持毫秒级打断，精确更新防回声时间戳，
        绝不调用小米原厂 tts_play.sh，也绝不干扰 mediaplayer 音乐播放状态。
        """
        if not pcm_bytes or self.xiaoai_ws is None:
            return
        self._voice_cancel_seq += 1
        my_seq = self._voice_cancel_seq
        chunk_size = 2400  # 50ms @ 24kHz 16-bit
        play_cursor = time.monotonic()
        total_dur = len(pcm_bytes) / 48000.0
        self._local_voice_end_time = play_cursor + total_dur
        for i in range(0, len(pcm_bytes), chunk_size):
            if my_seq != self._voice_cancel_seq or self.xiaoai_ws is None:
                return
            chunk = pcm_bytes[i:i + chunk_size]
            now = time.monotonic()
            if play_cursor > now + 0.12:
                await asyncio.sleep(play_cursor - now - 0.12)
                if my_seq != self._voice_cancel_seq or self.xiaoai_ws is None:
                    return
                now = time.monotonic()
            play_cursor = max(now, play_cursor) + (len(chunk) / 48000.0)
            self.playback_end_time = max(self.playback_end_time, play_cursor)
            self._local_voice_end_time = play_cursor
            stream_obj = {"id": str(uuid.uuid4()), "tag": "play", "bytes": list(chunk)}
            raw = json.dumps(stream_obj, separators=(",", ":")).encode("utf-8")
            await self.send_xiaoai(raw)

    @staticmethod
    def _trim_pcm_silence(pcm: bytes, sr: int = 24000, pad_ms: int = 18) -> bytes:
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        if len(arr) == 0:
            return b""
        frame = int(sr * 0.01)
        n_frames = len(arr) // frame
        if n_frames == 0:
            return pcm
        rms = np.array([np.sqrt(np.mean(arr[i * frame:(i + 1) * frame] ** 2)) for i in range(n_frames)])
        peak = float(np.max(rms)) if len(rms) else 0.0
        thr = max(180.0, peak * 0.04)
        active = np.where(rms >= thr)[0]
        if len(active) == 0:
            return pcm
        pad = int(sr * pad_ms / 1000.0)
        start = max(0, int(active[0]) * frame - pad)
        end = min(len(arr), (int(active[-1]) + 1) * frame + pad)
        seg = arr[start:end].copy()
        fade = min(int(sr * 0.005), len(seg) // 4)
        if fade > 0:
            seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        return np.clip(seg, -32768, 32767).astype(np.int16).tobytes()

    async def _synth_xiaohe_dynamic(self, text: str) -> bytes:
        """使用同源台湾腔小何音色 (zh_female_xiaohe_jupiter_bigtts) 动态合成短语并缓存到本地"""
        if not text:
            return b""
        hkey = hashlib.md5(text.encode("utf-8")).hexdigest()[:16]
        if hkey in self._dyn_voice_cache:
            return self._dyn_voice_cache[hkey]
        headers = build_auth_headers()
        chunks = []
        try:
            async with websockets.connect(WS_URL, additional_headers=headers, max_size=16 * 1024 * 1024) as ws:
                await ws.send(build_json_frame(EVT_START_CONN, {}))
                f = decode_frame(await asyncio.wait_for(ws.recv(), timeout=6.0))
                if f["event_id"] != EVT_CONN_STARTED:
                    return b""
                sid = f"dyn-{hkey}-{int(time.time() * 1000)}"
                payload = {
                    "dialog": {
                        "bot_name": BOT_NAME,
                        "system_role": "你是温柔亲切的台湾女生小何，像朋友在身边聊天一样自然、轻快、简短。",
                        "speaking_style": "台湾腔女声，自然温柔轻快，简短干脆，不要机械播报感。",
                        "extra": {"input_mod": "keep_alive", "model": MODEL},
                    },
                    "tts": {
                        "speaker": SPEAKER,
                        "audio_config": {
                            "channel": 1,
                            "format": "pcm_s16le",
                            "sample_rate": 24000,
                            "speech_rate": SPEECH_RATE,
                        },
                    },
                }
                await ws.send(build_json_frame(EVT_START_SESSION, payload, sid))
                f = decode_frame(await asyncio.wait_for(ws.recv(), timeout=6.0))
                if f["event_id"] != EVT_SESSION_STARTED:
                    return b""
                await ws.send(build_json_frame(EVT_SAY_HELLO, {"content": text}, sid))
                t0 = time.monotonic()
                while time.monotonic() - t0 < 8.0:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    if not isinstance(raw, bytes):
                        continue
                    fr = decode_frame(raw)
                    if fr["event_id"] == EVT_TTS_RESPONSE and fr["payload"]:
                        chunks.append(fr["payload"])
                    elif fr["event_id"] == EVT_TTS_ENDED:
                        break
                await ws.send(build_json_frame(EVT_FINISH_SESSION, {}, sid))
                await ws.send(build_json_frame(EVT_FINISH_CONN, {}))
            raw_pcm = b"".join(chunks)
            if not raw_pcm:
                return b""
            trimmed = self._trim_pcm_silence(raw_pcm)
            self._dyn_voice_cache[hkey] = trimmed
            os.makedirs(XIAOHE_DYN_CACHE_DIR, exist_ok=True)
            with open(os.path.join(XIAOHE_DYN_CACHE_DIR, f"{hkey}.pcm"), "wb") as fp:
                fp.write(trimmed)
            return trimmed
        except Exception as e:
            print(f"⚠️ 小何动态语音合成失败: {type(e).__name__}", flush=True)
            return b""

    async def _ensure_voice(self, key: str) -> bytes:
        if key in self._voice_bank:
            return self._voice_bank[key]
        text = VOICE_BANK_TEXTS.get(key)
        if not text:
            return b""
        pcm = await self._synth_xiaohe_dynamic(text)
        if pcm:
            self._voice_bank[key] = pcm
            os.makedirs(XIAOHE_VOICE_DIR, exist_ok=True)
            with open(os.path.join(XIAOHE_VOICE_DIR, f"{key}.pcm"), "wb") as fp:
                fp.write(pcm)
            if key == "zai" and not self._hello_pcm:
                self._hello_pcm = pcm
        return pcm

    async def prepare_voice_bank(self):
        for key in VOICE_BANK_TEXTS:
            if key not in self._voice_bank and not await self._ensure_voice(key):
                print(f"⚠️ 本地提示音 {key} 生成失败，稍后按需重试", flush=True)
                return
        print(f"🎙️ 本地提示音已就绪: {len(self._voice_bank)} 条", flush=True)

    async def speak_xiaohe(self, key_or_text: str, fallback_key: str = ""):
        """
        统一小何发声入口：
        1. 优先 0ms 播放内存预加载的高频词库 (self._voice_bank)
        2. 其次 0ms 播放已缓存的动态小何短语 (self._dyn_voice_cache)
        3. 未缓存的动态短语：若有 fallback_key 则 0ms 先播 fallback 并在后台静默合成缓存，否则实时用同源小何合成播放
        彻底告别小米原厂 tts_play.sh！
        """
        if not key_or_text:
            return
        if key_or_text in VOICE_BANK_TEXTS:
            pcm = await self._ensure_voice(key_or_text)
            if not pcm and fallback_key:
                pcm = self._voice_bank.get(fallback_key, b"")
            if pcm:
                await self.play_local_pcm_direct(pcm)
            return
        if key_or_text in self._voice_bank:
            await self.play_local_pcm_direct(self._voice_bank[key_or_text])
            return
        hkey = hashlib.md5(key_or_text.encode("utf-8")).hexdigest()[:16]
        if hkey in self._dyn_voice_cache:
            await self.play_local_pcm_direct(self._dyn_voice_cache[hkey])
            return
        if fallback_key and fallback_key in self._voice_bank:
            asyncio.create_task(self._synth_xiaohe_dynamic(key_or_text))
            await self.play_local_pcm_direct(self._voice_bank[fallback_key])
            return
        pcm = await self._synth_xiaohe_dynamic(key_or_text)
        if pcm:
            await self.play_local_pcm_direct(pcm)

    async def _speak_short(self, text: str):
        """兼容保留方法名，全部路由至统一台湾腔小何音色（绝不再调用 tts_play.sh）"""
        await self.speak_xiaohe(text)

    async def _query_speaker_position(self) -> int | None:
        """优先从音箱原生 mediaplayer 查询真实播放进度（秒），失败返回 None"""
        try:
            resp = await self.call_xiaoai_rpc(
                "run_shell",
                "ubus call mediaplayer player_play_status 2>/dev/null",
                timeout=2.5,
            )
            data = (resp or {}).get("data")
            raw_out = ""
            if isinstance(data, dict):
                raw_out = data.get("stdout") or data.get("output") or ""
            elif isinstance(data, str):
                raw_out = data
            if raw_out:
                m = re.search(r'"position"\s*:\s*(\d+)', raw_out)
                if m:
                    val = int(m.group(1))
                    # 某些固件返回毫秒，大于 86400 视为毫秒转秒
                    return val // 1000 if val > 86400 else val
        except Exception:
            pass
        return None

    async def _seek_speaker_position(self, pos_sec: int) -> bool:
        """尝试调用音箱原生 mediaplayer 跳转播放进度，返回是否执行成功"""
        if pos_sec <= 0:
            return True
        try:
            payload = json.dumps({"position": int(pos_sec)}).replace("'", "'\\''")
            resp = await self.call_xiaoai_rpc(
                "run_shell",
                f"ubus call mediaplayer player_set_positon '{payload}' 2>&1",
                timeout=3.0,
            )
            data = (resp or {}).get("data")
            out = str(data or "")
            if "not found" in out.lower() or "invalid" in out.lower() or "failed" in out.lower():
                return False
            return True
        except Exception:
            return False

    def _start_chapter_watch(self, seq: int):
        if self._chapter_watch_task and not self._chapter_watch_task.done():
            self._chapter_watch_task.cancel()
        self._chapter_watch_task = asyncio.create_task(self._watch_chapter_progress(seq))

    async def _watch_chapter_progress(self, seq: int):
        """合集按时间轴顺序播放时，跨过下一首的时间点就在控制台打印当前歌名。"""
        st = music_player.PLAY_STATE
        last_idx = st.chapter_idx
        try:
            while st.is_latest(seq):
                await asyncio.sleep(1.0)
                if not st.is_latest(seq):
                    return
                if not st.is_playing or st.is_paused:
                    continue
                if len(st.chapters) < 3:
                    continue
                pos = st.estimated_position()
                idx = st.chapter_index_at(pos)
                if idx != last_idx:
                    st.chapter_idx = idx
                    last_idx = idx
                    print(f"🎶 当前播放 {st.format_now_playing(pos_sec=pos)}", flush=True)
                dur = int(st.current_result.duration_sec or 0) if st.current_result else 0
                if (
                    dur
                    and pos >= max(dur - 1, 1)
                    and idx >= len(st.chapters) - 1
                    and not self._manual_stop_or_pause
                    and not (self._playlist_continue_task and not self._playlist_continue_task.done())
                ):
                    print(f"🔁 歌单时间轴已播完 ({pos}s/{dur}s)", flush=True)
                    self._playlist_continue_task = asyncio.create_task(self._continue_after_playlist_end())
                    return
        except asyncio.CancelledError:
            return

    async def _stop_speaker_music(self):
        """统一彻底停止当前音箱音乐，防止切歌或点新歌时出现双音频重叠"""
        cmd = "killall -9 miplayer 2>/dev/null; ubus call mediaplayer player_play_operation '{\"action\":\"stop\"}' >/dev/null 2>&1"
        await self.call_xiaoai_rpc("run_shell", cmd, timeout=4.0)

    async def _push_url_to_speaker(self, url: str, seek_sec: int = 0) -> bool:
        """先停旧音频再推送新直链到原生 mediaplayer（失败回退 miplayer），杜绝多音频同时播放"""
        play_payload = json.dumps({"url": url, "type": 1}, ensure_ascii=False).replace("'", "'\\''")
        cmd = (
            "killall -9 miplayer 2>/dev/null; "
            "ubus call mediaplayer player_play_operation '{\"action\":\"stop\"}' >/dev/null 2>&1; "
            f"(ubus call mediaplayer player_play_url '{play_payload}' >/dev/null 2>&1 || miplayer -f '{url}' >/dev/null 2>&1) &"
        )
        try:
            await self.call_xiaoai_rpc("run_shell", cmd, timeout=5.0)
            self._last_music_push_ts = time.monotonic()
            self._manual_stop_or_pause = False
            if seek_sec > 5:
                async def _delayed_seek():
                    await asyncio.sleep(1.5)
                    ok = await self._seek_speaker_position(seek_sec)
                    print(f"⏩ 断点/章节跳转 {seek_sec}s -> {'成功' if ok else '音箱不支持URL流跳转'}", flush=True)
                asyncio.create_task(_delayed_seek())
            return True
        except Exception as e:
            print(f"⚠️ 推送音乐到音箱失败: {e}", flush=True)
            return False

    def _silence_doubao_for_music(self, ignore_sec: float = 8.0):
        self._native_ignore_until = time.monotonic() + ignore_sec
        self._interrupt_flag = True
        self.is_bot_speaking = False
        while not self.audio_out_queue.empty():
            try:
                self.audio_out_queue.get_nowait()
            except Exception:
                break
        cur_seq = self._session_seq
        asyncio.create_task(self.stop_doubao_session("music_action", expected_seq=cur_seq))

    async def play_music_intent(
        self,
        intent: music_player.MusicIntent,
        skip_bvids: set[str] | None = None,
        pick_random_top: bool = True,
        start_part: int = 0,
        seek_sec: int = 0,
        announce_searching: bool = True,
        wait_ms: float = 0.0,
        intent_parse_ms: float = 0.0,
    ) -> dict:
        """执行智能点歌意图：支持取消旧检索防抢播、1.5s 延迟短提示、17 项性能追踪与四级缓存"""
        # 立刻屏蔽旧曲目自然播完触发自动连播，并取消所有旧在途检索与预检索
        self._manual_stop_or_pause = True
        if self._music_cancel_evt is not None:
            self._music_cancel_evt.set()
        if self._presearch_task and not self._presearch_task.done():
            self._presearch_task.cancel()
        if self._music_task and not self._music_task.done() and self._music_task is not asyncio.current_task():
            self._music_task.cancel()

        seq = music_player.PLAY_STATE.next_seq()
        cancel_evt = threading.Event()
        self._music_cancel_evt = cancel_evt

        req_id = uuid.uuid4().hex[:8]
        trace = music_player.PerfTrace(
            req_id=req_id,
            raw_text=intent.raw_text,
            t_wakeup=(self._last_wakeup_ts if self._last_wakeup_ts > 0 else None),
            t_first_intent=(self._last_first_intent_ts if self._last_first_intent_ts > 0 else None),
            t_presearch_start=(self._last_presearch_ts if self._last_presearch_ts > 0 else None),
            t_asr_final=time.monotonic(),
            wait_ms=(wait_ms if wait_ms > 0 else None),
            intent_parse_ms=(intent_parse_ms if intent_parse_ms > 0 else None),
            mode=intent.mode,
        )
        music_player.register_trace(trace)
        self._active_trace = trace

        if intent.mode == "library_radio" or not intent.query:
            avoid = ""
            if st_now := music_player.PLAY_STATE:
                if st_now.current_result and st_now.current_result.bvid:
                    avoid = st_now.current_result.bvid
            picked = music_player.SPACE_LIB.pick_random_lib_track(avoid_bvid=avoid)
            if picked:
                rec, ch, chs, artist = picked
                jump = int(ch.get("time_sec") or 0)
                intent = music_player.MusicIntent(
                    action="play",
                    mode="artist_collection",
                    raw_text=intent.raw_text,
                    query=f"{artist}的歌",
                    artist=artist,
                    song=(ch.get("title") or "").strip(),
                    search_keyword=f"{artist} 经典歌曲合集",
                )
                if jump and seek_sec < 3:
                    seek_sec = jump
                print(
                    f"📻 曲库随机 {artist}《{ch.get('title') or rec.get('title')}》 @{jump}s",
                    flush=True,
                )
            elif not intent.query:
                await self.forward_to_xiaoai_native(intent.raw_text)
                return {"ok": True, "source": "原生酷狗", "mode": intent.mode, "title": "随机播放"}

        # 任务 A（点歌只允许小何简短回复“好的”）与 任务 B（后台检索音乐）同一毫秒同步启动！
        if announce_searching:
            asyncio.create_task(self.speak_xiaohe("haode"))

        res, candidates, queue_items = await music_player.resolve_music_intent(
            intent,
            skip_bvids=skip_bvids,
            pick_random_top=pick_random_top,
            trace=trace,
            cancel_evt=cancel_evt,
            start_sec=seek_sec,
        )

        # 防止新点歌/停止/打断到来后旧检索突然抢播
        if not music_player.PLAY_STATE.is_latest(seq) or cancel_evt.is_set():
            music_player.close_unused_prebuffers()
            print(f"🚫 丢弃过期的旧检索结果 (seq={seq}): {intent.query}", flush=True)
            return {"ok": False, "cancelled": True, "mode": intent.mode}

        if not res or not res.ok:
            if intent.mode == "single":
                print(f"⚠️ 单曲未命中 B站/YouTube，回退原生酷狗（绝不误播合集）: {intent.raw_text}", flush=True)
                await self.forward_to_xiaoai_native(intent.raw_text, announce=not announce_searching)
                return {"ok": True, "source": "原生酷狗", "mode": intent.mode, "title": intent.query}
            print(f"⚠️ 未找到符合条件的{intent.mode}内容: {intent.search_keyword}", flush=True)
            asyncio.create_task(self.speak_xiaohe("meizhaodao", fallback_key="zanshimeizhaodao"))
            return {"ok": False, "mode": intent.mode, "error": "not_found"}

        # 若指定了分P续播且不是第 0 P
        if start_part > 0 and queue_items and start_part < len(queue_items) and res.bvid:
            part_res = await music_player.resolve_queue_part(res.bvid, intent, start_part, trace=trace)
            if part_res and part_res.ok and music_player.PLAY_STATE.is_latest(seq):
                part_res.search_time = res.search_time
                res = part_res

        # 发送播放命令前二次校验有效性
        if not music_player.PLAY_STATE.is_latest(seq) or cancel_evt.is_set():
            music_player.close_unused_prebuffers()
            return {"ok": False, "cancelled": True, "mode": intent.mode}

        # 更新全局播放会话状态
        st = music_player.PLAY_STATE
        prev_bvid = (st.current_result.bvid if st.current_result else "") or ""
        prev_chs = list(st.chapters or [])
        if len(res.chapters or []) < 3:
            if res.bvid and res.bvid == prev_bvid and len(prev_chs) >= 3:
                res.chapters = prev_chs
            elif res.bvid:
                rec = music_player.SPACE_LIB.get_video(res.bvid) or {}
                chs = list(rec.get("chapters") or [])
                if len(chs) < 3:
                    idx_rec = music_player.MEDIA_INDEX.get_by_bvid(res.bvid)
                    chs = list((idx_rec or {}).get("chapters") or [])
                if len(chs) >= 3:
                    res.chapters = chs
        st.current_intent = intent
        st.current_result = res
        if candidates:
            st.candidates = candidates
            st.candidate_idx = next((i for i, c in enumerate(candidates) if c.get("bvid") == res.bvid), 0)
        st.queue = queue_items or [{
            "bvid": res.bvid,
            "cid": res.cid,
            "title": res.title,
            "duration": res.duration_sec,
            "part_index": 0,
        }]
        st.queue_idx = res.part_index
        if intent.mode == "single" and len(res.chapters or []) >= 3:
            intent.mode = "artist_collection"
            trace.mode = "artist_collection"
        if not (intent.artist or "").strip() and res.bvid:
            rec = music_player.SPACE_LIB.get_video(res.bvid)
            arts = (rec or {}).get("artists") or []
            if arts:
                intent.artist = arts[0]
        st.chapters = res.chapters or []
        jump = max(int(seek_sec or 0), int(getattr(res, "start_sec", 0) or 0))
        if jump < 3 and st.chapters:
            jump = int(st.chapters[0].get("time_sec") or 0)
        if jump >= 3 and res.token:
            music_player.set_stream_start_sec(res.token, jump)
        if jump > 0 and st.chapters:
            st.chapter_idx = max(
                (i for i, c in enumerate(st.chapters) if int(c.get("time_sec") or 0) <= jump),
                default=0,
            )
        else:
            st.chapter_idx = 0
        st.base_position_sec = jump
        st.started_at = time.monotonic()
        st.is_playing = True
        st.is_paused = False
        st._preloaded.clear()

        music_player.MEMORY.record_play(intent, res, st.queue)

        # 若小何刚说完“好的”还有极短尾音（<=0.75s），平滑衔接等其落音再起音乐，避免重叠也不拖慢
        rem_voice = self._local_voice_end_time - time.monotonic()
        if 0.0 < rem_voice <= 0.75:
            await asyncio.sleep(rem_voice)
            if not music_player.PLAY_STATE.is_latest(seq) or cancel_evt.is_set():
                return {"ok": False, "cancelled": True, "mode": intent.mode}

        trace.t_play_cmd_sent = time.monotonic()
        trace.state = "PLAY_COMMAND_SENT"
        trace.title = res.title
        trace.source = res.source
        pushed = await self._push_url_to_speaker(res.url, seek_sec=0 if jump >= 3 else seek_sec)
        music_player.schedule_preload_next()

        # 启动有限次数、总预算 <=10s 的播放超时自动恢复监控（严格绑定 seq 与 token）
        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()

        async def _playback_watchdog(_seq: int, _trace: music_player.PerfTrace, _url: str):
            try:
                await asyncio.sleep(4.0)
                if not music_player.PLAY_STATE.is_latest(_seq) or self._manual_stop_or_pause:
                    return
                if _trace.t_speaker_req is None:
                    print(f"⚠️ [WATCHDOG req={_trace.req_id}] 4s内音箱未请求音频，自动重试下发1次", flush=True)
                    await self._push_url_to_speaker(_url)
                await asyncio.sleep(6.0)
                if not music_player.PLAY_STATE.is_latest(_seq) or self._manual_stop_or_pause:
                    return
                if _trace.t_proxy_first_byte is None:
                    _trace.state = "PLAYBACK_FAILED"
                    print(f"❌ [PLAYBACK_FAILED req={_trace.req_id}] 10s内未收到首包音频，停止重试", flush=True)
                    await self.speak_xiaohe("meizhaodao", fallback_key="jiazai_shibai")
            except asyncio.CancelledError:
                pass

        self._watchdog_task = asyncio.create_task(_playback_watchdog(seq, trace, res.url))

        src_label = f"{res.source}{f'({res.cache_level})' if res.cache_level else ''}"
        part_info = f" [分P {res.part_index + 1}/{res.part_total}]" if res.is_multipart else ""
        now_playing = st.format_now_playing(pos_sec=jump)
        print(
            f"🎵 播放指令已下发 [{intent.mode}|{src_label}]{part_info}: {res.title} "
            f"({res.duration_sec}s, 检索={res.search_time:.2f}s, 解析={res.parse_time:.2f}s)",
            flush=True,
        )
        print(f"🎶 当前播放 {now_playing}", flush=True)
        print(trace.format_log(), flush=True)
        log_chat("action", f"智能点歌[{intent.mode}|{src_label}]：{now_playing}")
        self._start_chapter_watch(seq)

        return {
            "ok": pushed,
            "req_id": req_id,
            "mode": intent.mode,
            "search_keyword": res.search_keyword,
            "title": res.title,
            "duration_sec": res.duration_sec,
            "source": res.source,
            "cached": res.cached,
            "cache_level": res.cache_level,
            "bvid": res.bvid,
            "search_time": round(res.search_time, 3),
            "parse_time": round(res.parse_time, 3),
            "first_byte_time": round(res.first_byte_time, 3),
            "is_multipart": res.is_multipart,
            "part_total": res.part_total,
            "chapters_count": len(res.chapters),
            "metrics": trace.to_summary_dict(),
        }

    async def play_free_music(self, text: str, wait_ms: float = 0.0):
        """统一智能点歌入口（替代旧版单一歌曲解析，保留原生兜底）"""
        self._silence_doubao_for_music(ignore_sec=8.0)
        t_i = time.monotonic()
        intent = music_player.parse_music_intent(text)
        intent_ms = (time.monotonic() - t_i) * 1000.0
        if not intent:
            await self.forward_to_xiaoai_native(text)
            return
        if intent.action == "control":
            await self.handle_music_control(intent)
            return
        self._music_task = asyncio.create_task(
            self.play_music_intent(intent, wait_ms=wait_ms, intent_parse_ms=intent_ms)
        )
        try:
            await self._music_task
        except asyncio.CancelledError:
            pass

    async def _play_queue_index(self, new_idx: int) -> dict:
        """切换多分P / 视频合集队列中的指定曲目（优先命中后台预加载直链）"""
        st = music_player.PLAY_STATE
        if not st.queue or not st.current_intent:
            return {"ok": False, "error": "empty_queue"}
        new_idx = new_idx % len(st.queue)
        item = st.queue[new_idx]
        seq = st.next_seq()

        key = (item["bvid"], item["cid"])
        preloaded_url = st._preloaded.pop(key, None)
        if preloaded_url:
            url = preloaded_url
            res = music_player.PlayResult(
                ok=True, mode=st.current_intent.mode, query=st.current_intent.query,
                search_keyword=st.current_intent.search_keyword, source="B站",
                url=url, title=item["title"], duration_sec=item["duration"],
                bvid=item["bvid"], cid=item["cid"], cached=True,
                is_multipart=True, part_index=new_idx, part_total=len(st.queue),
            )
        else:
            res = await music_player.resolve_queue_part(item["bvid"], st.current_intent, new_idx)
            if not res or not res.ok or not st.is_latest(seq):
                return {"ok": False, "error": "resolve_part_failed"}

        st.queue_idx = new_idx
        st.current_result = res
        st.base_position_sec = 0
        st.started_at = time.monotonic()
        st.is_playing = True
        st.is_paused = False
        music_player.MEMORY.record_play(st.current_intent, res, st.queue)

        pushed = await self._push_url_to_speaker(res.url)
        music_player.schedule_preload_next()
        print(f"⏭️ 切换分P [{new_idx + 1}/{len(st.queue)}]: {res.title}", flush=True)
        print(f"🎶 当前播放 {st.format_now_playing()}", flush=True)
        log_chat("action", f"切歌[{new_idx + 1}/{len(st.queue)}]：{res.title}")
        self._start_chapter_watch(seq)
        return {"ok": pushed, "mode": "queue_switch", "title": res.title, "part_index": new_idx, "part_total": len(st.queue), "source": res.source}

    def _should_continue_playlist(self, st: music_player.PlaybackSessionState) -> bool:
        if len(st.chapters or []) >= 3:
            return True
        mode = st.current_intent.mode if st.current_intent else ""
        return mode in ("artist_collection", "library_radio", "medley", "theme_playlist", "timed_content")

    async def _on_playback_truly_ended(self, reason: str = "playback_ended"):
        st = music_player.PLAY_STATE
        st.is_playing = False
        st.is_paused = False
        print(f"⏹️ 播放结束 ({reason})", flush=True)
        await self._reset_speaker_idle(reason)

    async def _continue_after_playlist_end(self):
        """当前精选/时间轴歌单自然播完后，先换同一歌手下一期，没有则随机下一张曲库歌单，都从第一首起播。"""
        st = music_player.PLAY_STATE
        if self._manual_stop_or_pause or st.is_paused:
            await self._on_playback_truly_ended("stopped")
            return
        skip: set[str] = set()
        cur_bvid = (st.current_result.bvid if st.current_result else "") or ""
        if cur_bvid:
            skip.add(cur_bvid)
        artist = ((st.current_intent.artist if st.current_intent else "") or "").strip()
        more = []
        if artist:
            hits = music_player.SPACE_LIB.lookup_artist(artist)
            idx = next((i for i, h in enumerate(hits) if (h.get("bvid") or "") == cur_bvid), -1)
            if idx >= 0:
                more = hits[idx + 1:]
                skip = {h.get("bvid") for h in hits[: idx + 1] if h.get("bvid")}
            else:
                more = [h for h in hits if (h.get("bvid") or "") not in skip]
        try:
            if more:
                print(f"🔁 歌单播完，继续播放 {artist} 下一期", flush=True)
                prev = st.current_intent
                intent = music_player.MusicIntent(
                    action="play", mode="artist_collection",
                    raw_text=(prev.raw_text if prev else "") or f"播放{artist}的歌",
                    query=f"{artist}的歌", artist=artist, song="",
                    search_keyword=(prev.search_keyword if prev else "") or f"{artist} 经典歌曲合集",
                )
                res = await self.play_music_intent(
                    intent, skip_bvids=skip, pick_random_top=False,
                    announce_searching=False, seek_sec=0,
                )
            else:
                print("🔁 歌单播完，随机下一张曲库歌单", flush=True)
                res = await self.play_music_intent(
                    music_player.MusicIntent(
                        action="play", mode="library_radio",
                        raw_text="播放音乐", query="随机播放",
                    ),
                    skip_bvids=skip, announce_searching=False,
                )
            if not res or not res.get("ok") or res.get("cancelled"):
                await self._on_playback_truly_ended("next_playlist_failed")
        except Exception as e:
            print(f"⚠️ 歌单连播失败: {e}", flush=True)
            await self._on_playback_truly_ended("next_playlist_error")

    async def handle_music_control(self, intent: music_player.MusicIntent) -> dict:
        """处理全部音乐语音控制指令：切歌/换合集/换版本/循环模式/暂停继续停止/定时停止/播放记忆"""
        self._silence_doubao_for_music(ignore_sec=4.0)
        ctrl = intent.mode
        st = music_player.PLAY_STATE
        print(f"🎛️ 执行音乐控制指令 [{ctrl}]: {intent.raw_text}", flush=True)
        log_chat("action", f"音乐控制：{intent.raw_text} ({ctrl})")

        # 1. 暂停播放
        if ctrl == "pause":
            self._manual_stop_or_pause = True
            self._cancel_inflight_music()
            real_pos = await self._query_speaker_position()
            pos = real_pos if real_pos is not None else st.estimated_position()
            st.base_position_sec = pos
            st.is_paused = True
            music_player.MEMORY.update_progress(pos, st.queue_idx)
            await self.call_xiaoai_rpc(
                "run_shell",
                "ubus call mediaplayer player_play_operation '{\"action\":\"pause\"}' >/dev/null 2>&1; mphelper pause >/dev/null 2>&1",
                timeout=3.0,
            )
            asyncio.create_task(self.speak_xiaohe("yijingzanting"))
            return {"ok": True, "control": "pause", "position_sec": pos}

        # 2. 继续播放
        if ctrl == "resume":
            self._manual_stop_or_pause = False
            if st.current_result:
                st.is_paused = False
                st.is_playing = True
                st.started_at = time.monotonic()
                await self.call_xiaoai_rpc(
                    "run_shell",
                    "ubus call mediaplayer player_play_operation '{\"action\":\"play\"}' >/dev/null 2>&1",
                    timeout=3.0,
                )
                # LX06 固件对外部 HTTP 流执行 pause 后可能会直接释放流(status=0)，若未恢复为 playing(status=1) 则自动重推直链续播
                await asyncio.sleep(0.35)
                try:
                    resp = await self.call_xiaoai_rpc("run_shell", "ubus call mediaplayer player_play_status 2>/dev/null", timeout=2.5)
                    raw_st = str((resp or {}).get("data") or "")
                    if '"status": 1' not in raw_st and '\\"status\\": 1' not in raw_st:
                        await self._push_url_to_speaker(st.current_result.url, seek_sec=st.base_position_sec)
                except Exception:
                    pass
                return {"ok": True, "control": "resume", "title": st.current_result.title}
            # 若无当前会话则自动续播上次记忆
            ctrl = "resume_last_song"

        # 3. 停止播放
        if ctrl == "stop":
            self._manual_stop_or_pause = True
            self._cancel_inflight_music()
            real_pos = await self._query_speaker_position()
            pos = real_pos if real_pos is not None else st.estimated_position()
            st.base_position_sec = pos
            st.is_playing = False
            st.is_paused = False
            music_player.MEMORY.update_progress(pos, st.queue_idx)
            if self._sleep_timer_task and not self._sleep_timer_task.done():
                self._sleep_timer_task.cancel()
                self._sleep_timer_task = None
                self._sleep_timer_end = 0.0
            await self._stop_speaker_music()
            asyncio.create_task(self.speak_xiaohe("yijingtingzhi"))
            return {"ok": True, "control": "stop", "position_sec": pos}

        # 4. 定时停止播放
        if ctrl == "sleep_timer":
            sec = intent.timer_sec
            if sec <= 0:
                return {"ok": False, "control": "sleep_timer", "error": "invalid_duration"}
            if self._sleep_timer_task and not self._sleep_timer_task.done():
                self._sleep_timer_task.cancel()
            self._sleep_timer_end = time.time() + sec
            mins = sec // 60

            async def _timer_worker(wait_sec: int):
                try:
                    await asyncio.sleep(wait_sec)
                    print(f"⏰ 定时停止时间到（{wait_sec}s），自动停止播放", flush=True)
                    log_chat("action", f"定时停止生效：已自动停止音乐播放")
                    self._manual_stop_or_pause = True
                    st.is_playing = False
                    st.is_paused = False
                    await self._stop_speaker_music()
                except asyncio.CancelledError:
                    pass

            self._sleep_timer_task = asyncio.create_task(_timer_worker(sec))
            if mins == 30:
                tip = "好，半个小时后帮你关掉"
                asyncio.create_task(self.speak_xiaohe("timer_30m"))
            elif mins == 60:
                tip = "好，一个小时后帮你关掉"
                asyncio.create_task(self.speak_xiaohe("timer_60m"))
            else:
                tip = f"好，{mins}分钟后帮你关掉" if mins > 0 else f"好，{sec}秒后帮你关掉"
                asyncio.create_task(self.speak_xiaohe(tip))
            return {"ok": True, "control": "sleep_timer", "timer_sec": sec, "tip": tip}

        # 5. 循环模式切换
        if ctrl in ("loop_single", "loop_random", "loop_order"):
            mode_map = {
                "loop_single": ("single_loop", "danquxunhuan"),
                "loop_random": ("random", "suijibofang"),
                "loop_order": ("order", "shunxubofang"),
            }
            st.play_mode, vkey = mode_map[ctrl]
            asyncio.create_task(self.speak_xiaohe(vkey))
            return {"ok": True, "control": ctrl, "play_mode": st.play_mode}

        # 5b. 换一首：再随机一张歌单，从第一首起播，随后按该精选顺序播
        if ctrl == "shuffle_track":
            return await self.play_music_intent(
                music_player.MusicIntent(action="play", mode="library_radio", raw_text=intent.raw_text, query="随机播放"),
                announce_searching=True,
            )

        # 6. 下一首 / 上一首
        if ctrl in ("next", "prev"):
            step = 1 if ctrl == "next" else -1
            mixed_queue = len({(it.get("bvid") or "") for it in (st.queue or [])}) > 1
            cur_bvid = (st.current_result.bvid if st.current_result else "") or ""
            if (mixed_queue or len(st.chapters) < 3) and cur_bvid:
                chs = music_player.ensure_chapters_for_bvid(cur_bvid)
                if len(chs) >= 3:
                    st.chapters = chs
                    if st.current_result:
                        st.queue = [{
                            "bvid": st.current_result.bvid,
                            "cid": st.current_result.cid,
                            "title": st.current_result.title,
                            "duration": st.current_result.duration_sec,
                            "part_index": 0,
                        }]
                        st.queue_idx = 0
                    mixed_queue = False

            # 6a. 真多分P（同一 bvid）才切分P；跨视频合集队列不走这里
            if len(st.queue) > 1 and not mixed_queue and len(st.chapters) < 3:
                asyncio.create_task(self.speak_xiaohe("haode"))
                if st.play_mode == "random" and len(st.queue) > 2:
                    choices = [i for i in range(len(st.queue)) if i != st.queue_idx]
                    nxt = random.choice(choices)
                else:
                    nxt = (st.queue_idx + step) % len(st.queue)
                return await self._play_queue_index(nxt)

            # 6b. 置顶评论/简介时间轴 -> 从下一首歌的时间点重新拉流
            if len(st.chapters) >= 3:
                pos = st.estimated_position()
                if st.chapter_idx == 0 and pos > 20:
                    for i, c in enumerate(st.chapters):
                        if int(c.get("time_sec") or 0) <= pos:
                            st.chapter_idx = i
                nxt_ch = max(0, min(len(st.chapters) - 1, st.chapter_idx + step))
                if nxt_ch == st.chapter_idx and step > 0:
                    nxt_ch = min(len(st.chapters) - 1, st.chapter_idx + 1)
                target_ch = st.chapters[nxt_ch]
                base_intent = st.current_intent
                if not base_intent or base_intent.mode == "single":
                    last_col = music_player.MEMORY.get_last_collection()
                    if last_col:
                        base_intent = music_player.MusicIntent(
                            action="play",
                            mode="artist_collection",
                            raw_text=last_col.get("raw_text", ""),
                            query=last_col.get("query", ""),
                            artist=last_col.get("artist", ""),
                            search_keyword=last_col.get("search_keyword", ""),
                        )
                if not base_intent:
                    asyncio.create_task(self.speak_xiaohe("no_next_single"))
                    return {"ok": False, "control": ctrl, "reason": "no_collection_for_chapter"}
                st.chapter_idx = nxt_ch
                print(f"⏭️ 时间轴切歌 {st.format_now_playing()}", flush=True)
                return await self.play_music_intent(
                    base_intent, pick_random_top=False,
                    seek_sec=int(target_ch["time_sec"]), announce_searching=True,
                )

            # 6c. 合集/串烧/歌单且无分P无时间轴 -> 切换下一个候选合集（小何并行回复“好的”）
            if st.current_intent and st.current_intent.mode in ("artist_collection", "medley", "theme_playlist", "timed_content"):
                skip = {st.current_result.bvid} if (st.current_result and st.current_result.bvid) else set()
                return await self.play_music_intent(st.current_intent, skip_bvids=skip, pick_random_top=True, announce_searching=True)

            # 6d. 单曲模式无队列 -> 小何温柔如实提示
            asyncio.create_task(self.speak_xiaohe("no_next_single"))
            return {"ok": False, "control": ctrl, "reason": "single_track_no_queue"}

        # 7. 换一个合集 / 换一批歌
        if ctrl == "switch_collection":
            base_intent = st.current_intent
            if not base_intent or base_intent.mode == "single":
                last_col = music_player.MEMORY.get_last_collection()
                if last_col:
                    base_intent = music_player.MusicIntent(
                        action="play",
                        mode=last_col.get("mode", "artist_collection"),
                        raw_text=last_col.get("raw_text", ""),
                        query=last_col.get("query", ""),
                        artist=last_col.get("artist", ""),
                        search_keyword=last_col.get("search_keyword", ""),
                    )
            if not base_intent:
                asyncio.create_task(self.speak_xiaohe("no_collection"))
                return {"ok": False, "control": ctrl, "reason": "no_collection_context"}
            skip = {st.current_result.bvid} if (st.current_result and st.current_result.bvid) else set()
            return await self.play_music_intent(base_intent, skip_bvids=skip, pick_random_top=True)

        # 8. 换个版本 / 播放原唱 / 播放翻唱版本
        if ctrl in ("switch_version", "play_original", "play_cover"):
            base_intent = st.current_intent
            if not base_intent:
                last_s = music_player.MEMORY.get_last_song()
                if last_s:
                    base_intent = music_player.MusicIntent(
                        action="play", mode="single", raw_text=last_s.get("raw_text", ""),
                        query=last_s.get("query", ""), artist=last_s.get("artist", ""),
                        song=last_s.get("song", ""), search_keyword=last_s.get("search_keyword", ""),
                    )
            if not base_intent:
                asyncio.create_task(self.speak_xiaohe("no_song"))
                return {"ok": False, "control": ctrl, "reason": "no_song_context"}
            new_intent = music_player.MusicIntent(
                action="play",
                mode="single",
                raw_text=base_intent.raw_text,
                query=base_intent.query,
                artist=base_intent.artist,
                song=base_intent.song or base_intent.query,
                search_keyword=(f"{base_intent.query} 翻唱" if ctrl == "play_cover" else (f"{base_intent.query} 原唱" if ctrl == "play_original" else base_intent.search_keyword)),
                version_pref=("cover" if ctrl == "play_cover" else ("original" if ctrl == "play_original" else base_intent.version_pref)),
            )
            skip = {st.current_result.bvid} if (st.current_result and st.current_result.bvid) else set()
            return await self.play_music_intent(new_intent, skip_bvids=skip, pick_random_top=False)

        # 9. 播放记忆：继续播放上次的歌 / 继续播放上次的合集 / 播放最近听过的歌
        if ctrl in ("resume_last_song", "resume_last_collection", "play_recent"):
            if ctrl == "resume_last_collection":
                rec = music_player.MEMORY.get_last_collection()
            elif ctrl == "resume_last_song":
                rec = music_player.MEMORY.get_last_song()
            else:
                hist = music_player.MEMORY.get_recent_songs(10)
                rec = hist[0] if hist else None
            if not rec:
                asyncio.create_task(self.speak_xiaohe("no_history"))
                return {"ok": False, "control": ctrl, "reason": "no_history"}

            mem_intent = music_player.MusicIntent(
                action="play",
                mode=rec.get("mode", "single"),
                raw_text=rec.get("raw_text", rec.get("query", "")),
                query=rec.get("query", ""),
                artist=rec.get("artist", ""),
                song=rec.get("song", ""),
                search_keyword=rec.get("search_keyword", rec.get("query", "")),
            )
            pos = int(rec.get("position_sec") or 0)
            part_idx = int(rec.get("part_index") or 0)
            if rec.get("bvid"):
                res = await music_player.resolve_queue_part(rec["bvid"], mem_intent, part_idx)
                if res and res.ok:
                    st.current_intent = mem_intent
                    st.current_result = res
                    st.base_position_sec = pos
                    st.started_at = time.monotonic()
                    st.is_playing = True
                    st.is_paused = False
                    pushed = await self._push_url_to_speaker(res.url, seek_sec=pos)
                    print(f"🔁 续播记忆 [{ctrl}]: {res.title} (part={part_idx}, pos={pos}s)", flush=True)
                    return {"ok": pushed, "control": ctrl, "title": res.title, "position_sec": pos, "part_index": part_idx}
            return await self.play_music_intent(mem_intent, start_part=part_idx, seek_sec=pos, pick_random_top=False)

        return {"ok": False, "control": ctrl, "error": "unknown_control"}

    @staticmethod
    def _is_sleep_command(text: str) -> bool:
        s = re.sub(r"[。！？!?，,\s]+", "", text)
        if len(s) > 10:
            return False
        return bool(re.search(r"^(休息|休息吧|去休息|去休息吧|先休息|你休息吧|退下|退下吧|退出|退出吧|退出小爱|退出小爱同学|拜拜|再见|闭嘴|安静|没事了|不用了|好了|行了|停下|停止)$", s))

    @staticmethod
    def _is_weather_query(txt: str) -> bool:
        s = re.sub(r"[。！？!?，,、\s]+", "", txt or "")
        if not s or re.search(r"(为什么|原理|怎么形成)", s):
            return False
        return bool(re.search(r"(天气|气温|下雨|下雪|几度|多少度|冷不冷|热不热|带伞|有没有雨|天气预报)", s))

    async def handle_sleep_command(self, text: str):
        print(f"💤 收到休息/退下指令: {text} -> 立即结束会话", flush=True)
        log_chat("action", f"收到休息指令，立即待机：{text}")
        self._interrupt_flag = True
        self.is_bot_speaking = False
        while not self.audio_out_queue.empty():
            try:
                self.audio_out_queue.get_nowait()
            except Exception:
                break
        cur_seq = self._session_seq
        asyncio.create_task(self.stop_doubao_session("user_sleep", expected_seq=cur_seq))
        asyncio.create_task(self.speak_xiaohe("haode"))

    def _schedule_interim_presearch(self, interim_text: str):
        """
        实时语音预检索（仅利用 interim ASR 防抖 250ms 后在后台预热 L2 搜索列表，严禁提前播放）
        """
        if self._presearch_task and not self._presearch_task.done():
            self._presearch_task.cancel()
        if not interim_text or len(interim_text.strip()) < 4:
            return

        async def _debounced():
            try:
                await asyncio.sleep(0.25)
                intent = music_player.parse_music_intent(interim_text)
                if not intent or intent.action != "play" or not intent.query or len(intent.query) < 2:
                    return
                if interim_text.strip().endswith(("的", "一首", "播放")):
                    return
                ckey = intent.cache_key()
                if ckey == self._last_presearch_key:
                    return
                self._last_presearch_key = ckey
                if self._last_first_intent_ts == 0.0:
                    self._last_first_intent_ts = time.monotonic()
                self._last_presearch_ts = time.monotonic()
                music_player.schedule_presearch(intent)
            except asyncio.CancelledError:
                pass

        self._presearch_task = asyncio.create_task(_debounced())

    def _schedule_delayed_command(self, cmd_type: str, text_piece: str = "", append: bool = True):
        """动态语音等待：完整单曲 0.28s、完整合集 0.35s、未说完 1.6s，持续说话自动续期"""
        if append and text_piece:
            piece = text_piece.strip().rstrip("。！？!?")
            if self._pending_cmd_text:
                self._pending_cmd_text += piece
            else:
                self._pending_cmd_text = piece
        self._pending_cmd_type = cmd_type

        if self._pending_cmd_task and not self._pending_cmd_task.done():
            self._pending_cmd_task.cancel()

        async def _fire():
            try:
                delay = 1.6
                if self._pending_cmd_type == "free_music" and append:
                    _, dyn_delay = music_player.is_utterance_complete(self._pending_cmd_text)
                    delay = dyn_delay
                elif self._pending_cmd_type == "native":
                    delay = 0.45
                t_w0 = time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                wait_ms = (time.monotonic() - t_w0) * 1000.0
                full_text = self._pending_cmd_text
                ctype = self._pending_cmd_type
                self._pending_cmd_text = ""
                self._pending_cmd_type = ""
                if not full_text:
                    return
                if ctype == "free_music":
                    await self.play_free_music(full_text, wait_ms=wait_ms)
                elif ctype == "native":
                    await self.forward_to_xiaoai_native(full_text)
            except asyncio.CancelledError:
                pass

        self._pending_cmd_task = asyncio.create_task(_fire())

    @staticmethod
    def _is_free_music_request(text: str) -> bool:
        intent = music_player.parse_music_intent(text)
        return intent is not None and intent.action == "play"

    async def forward_to_xiaoai_native(self, text: str, announce: bool = True):
        """将酷狗/音量/闹钟/米家指令转交音箱底层执行，播报走原厂小爱 TTS，小何不再跟读。"""
        print(f"🎵 极速转交音箱底层（酷狗/米家）: {text}", flush=True)
        log_chat("action", f"转交酷狗/米家执行：{text}")
        self._native_ignore_until = time.monotonic() + 8.0
        self._interrupt_flag = True
        self.is_bot_speaking = False
        while not self.audio_out_queue.empty():
            try:
                self.audio_out_queue.get_nowait()
            except Exception:
                break
        safe_payload = json.dumps(
            {"nlp": 1, "nlp_execute": 1, "nlp_text": text, "tts": 1},
            ensure_ascii=False,
        ).replace("'", "'\\''")
        cmd = (
            f"ubus call mibrain ai_service '{safe_payload}' >/dev/null 2>&1 || "
            f"(/etc/init.d/mico_aivs_lab start >/dev/null 2>&1; "
            f"ubus call mibrain ai_service '{safe_payload}' >/dev/null 2>&1) &"
        )
        asyncio.create_task(self.call_xiaoai_rpc("run_shell", cmd, timeout=5.0))
        cur_seq = self._session_seq
        asyncio.create_task(self.stop_doubao_session("forwarded_to_native", expected_seq=cur_seq))

    @staticmethod
    def _is_native_device_command(text: str) -> bool:
        pattern = r"(酷狗|播放|放一首|放首|放歌|来一首|来首|听.*歌|听听|换一首|下一首|上一首|暂停播放|继续播放|停止播放|声音大|声音小|大点声|小点声|音量|定.*闹钟|设.*闹钟|打开.*(灯|空调|电视|风扇|窗帘|扫地机|插座)|关闭.*(灯|空调|电视|风扇|窗帘|扫地机|插座))"
        if re.search(pattern, text):
            return True
        s = re.sub(r"[。！？!?，,\s]+", "", text)
        if not WEBSEARCH_ENABLED and len(s) <= 16 and re.search(r"(天气|气温|会不会下雨|下雨吗|几度)", s) and not re.search(r"(为什么|原理)", s):
            return True
        if len(s) > 20 or re.search(r"(怎么|如何|为什么|什么|能不能|可以吗|吗$)", s):
            return False
        dev = r"(灯|空调|电视|风扇|电扇|窗帘|扫地机|扫地机器人|插座|净化器|加湿器|热水器|新风|洗衣机|投影仪|晾衣架|浴霸)"
        extra = (
            rf"(开|关|开启|关掉|关上|启动|停止|调)[^，。]*{dev}"
            rf"|{dev}[^，。]*(打开|关闭|关掉|关上|开一下|关一下|调到|调成|调高|调低|调亮|调暗|度|模式)"
            r"|(声音|大声|小声)(一点|点|些)|大声点|小声点|静音|闹钟|倒计时|提醒我"
        )
        return bool(re.search(extra, s))

    def _strip_wakeup_echo_prefix(self, text: str) -> str:
        """
        受控句首回声纠错：仅在刚唤醒 <=8s、小何刚回复过“在”、且后续明确是点歌/控制指令时清理句首“在”。
        绝不误删“在北京今天多少度？”、“在家怎么做饭？”等正常句首“在”字！
        """
        if not text:
            return text
        if (time.monotonic() - self._hello_played_ts) > 8.0:
            return text
        m = re.match(
            r"^在[，,\s]*(?=(?:播放|放一首|放首|放一曲|放个|放点|放歌|放(?!(?:假|心|弃|手|下|大|小|学|晴|凉|水|电|盐|糖|油))|来一首|来首|来个|来点|我想听|想听|我要听|给我放|帮我放|听一首|听首|听个|点一首|点歌|换一首|换个|换一个|下一首|上一首|暂停|继续|停止|关闭音乐|休息))(.+)$",
            text.strip(),
        )
        return m.group(1) if m else text

    def _reset_nav(self):
        if self._nav_task and not self._nav_task.done() and self._nav_task is not asyncio.current_task():
            self._nav_task.cancel()
        self._nav_task = None
        self._nav_state = ""
        self._nav_buffer = []
        self._nav_buffer_ended = False
        self._nav_reply_id = ""
        self._nav_text = ""

    async def _speak_weather(self, ws, query: str, my_seq: int):
        loc = AST.get("location") or {}
        city = loc.get("district") or loc.get("city") or "南京"
        try:
            text = await asyncio.wait_for(asyncio.to_thread(NAV.weather_report, query, city), timeout=6.0)
        except Exception as e:
            print(f"⚠️ 天气查询失败: {e}", flush=True)
            text = ""
        if my_seq != self._session_seq or not self.in_session:
            return
        text = (text or "").strip()
        if not text:
            print("⚠️ 天气未查到，改用豆包回答", flush=True)
            self._nav_state = ""
            self._drop_tts = False
            return
        print(f"🌤️ 天气：{text}", flush=True)
        log_chat("assistant", text)
        self._drop_tts = True
        self._nav_state = "speak"
        self._nav_text = text
        self.last_activity = time.monotonic()
        try:
            if ws is not None and self.doubao_ws is ws:
                sid = self.session_id
                await ws.send(build_json_frame(500, {"start": True, "content": text, "end": False}, sid))
                await ws.send(build_json_frame(500, {"start": False, "content": "", "end": True}, sid))
                await asyncio.sleep(min(5.0, 0.8 + len(text) / 6.0))
            if self._nav_state == "speak" and my_seq == self._session_seq:
                pcm = await self._synth_xiaohe_dynamic(text)
                if pcm and my_seq == self._session_seq:
                    self.audio_out_queue.put_nowait(pcm)
                self._nav_state = ""
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"⚠️ 天气播报异常: {e}", flush=True)
            self._nav_state = ""

    def _start_nav(self, ws, intent: amap_nav.NavIntent, raw_text: str, my_seq: int):
        self._reset_nav()
        self._nav_state = "lookup"
        self._nav_last = intent
        self._set_led("think")
        self._nav_task = asyncio.create_task(self._run_nav(ws, intent, raw_text, my_seq))

    async def _run_nav(self, ws, intent: amap_nav.NavIntent, raw_text: str, my_seq: int):
        try:
            try:
                text = await asyncio.wait_for(asyncio.to_thread(NAV.plan, intent, raw_text), timeout=8.0)
            except Exception as e:
                print(f"⚠️ 高德路线查询失败: {e}", flush=True)
                text = ""
            if my_seq != self._session_seq or self.doubao_ws is not ws or self._nav_state != "lookup":
                return
            self.last_activity = time.monotonic()
            if not text:
                print("⚠️ 高德未返回路线，改用豆包回答", flush=True)
                self._nav_state = ""
                for chunk in self._nav_buffer:
                    self.audio_out_queue.put_nowait(chunk)
                self.is_bot_speaking = bool(self._nav_buffer) and not self._nav_buffer_ended
                self._nav_buffer = []
                return
            print(f"🗺️ 高德路线：{text}", flush=True)
            log_chat("assistant", text)
            self._nav_text = text
            self._nav_state = "speak"
            sid = self.session_id
            await ws.send(build_json_frame(500, {"start": True, "content": text, "end": False}, sid))
            await ws.send(build_json_frame(500, {"start": False, "content": "", "end": True}, sid))
            await asyncio.sleep(6.0)
            if self._nav_state == "speak" and my_seq == self._session_seq:
                self._nav_state = ""
                pcm = await self._synth_xiaohe_dynamic(text)
                if pcm and my_seq == self._session_seq:
                    self.audio_out_queue.put_nowait(pcm)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"⚠️ 路线播报异常: {e}", flush=True)
            self._nav_state = ""

    async def _doubao_recv_loop(self, ws, my_seq: int):
        chat_buf = []
        searched = False
        diag = self._wakeup_diag if (self._wakeup_diag and self._wakeup_diag.session_seq == my_seq) else None
        try:
            async for raw in ws:
                if not isinstance(raw, bytes):
                    continue
                if my_seq != self._session_seq:
                    return
                f = decode_frame(raw)
                eid = f["event_id"]

                if f["msg_type"] == MSG_ERROR_INFO or eid in (EVT_SESSION_FAILED, EVT_DIALOG_ERROR):
                    print(f"❌ 豆包服务端报错 (seq={my_seq}, event={eid}, code={f['error_code']}): {f['payload'].decode(errors='ignore')}", flush=True)
                    asyncio.create_task(self.stop_doubao_session("server_error", expected_seq=my_seq))
                    return

                if eid == EVT_USAGE:
                    if diag:
                        try:
                            usage_payload = json.loads(f["payload"].decode("utf-8") or "{}")
                        except Exception:
                            usage_payload = {}
                        diag.usage.add_official(usage_payload if isinstance(usage_payload, dict) else {})
                    continue

                if eid == 350:
                    try:
                        tts_info = json.loads(f["payload"])
                        if self._nav_state == "speak" and tts_info.get("tts_type") == "chat_tts_text":
                            if self._nav_task and not self._nav_task.done():
                                self._nav_task.cancel()
                            self._nav_task = None
                            self._nav_state = "playing"
                            self._nav_buffer = []
                            self._drop_tts = False
                            self._set_led("speak")
                            if self._nav_reply_id and self._nav_text:
                                await ws.send(build_json_frame(511, {"items": [{"item_id": self._nav_reply_id, "text": self._nav_text}]}, self.session_id))
                        if tts_info.get("tts_type") == "network" and not searched and not self._nav_state:
                            searched = True
                            print("🌐 已触发联网搜索", flush=True)
                            self._set_led("think")
                    except Exception:
                        pass
                elif eid == EVT_TTS_RESPONSE:
                    if diag and f["payload"]:
                        diag.usage.tts_out_bytes += len(f["payload"])
                    if self._nav_state in ("lookup", "speak"):
                        self.last_activity = time.monotonic()
                        if self._nav_state == "lookup" and f["payload"] and len(self._nav_buffer) < 300:
                            self._nav_buffer.append(f["payload"])
                        continue
                    if self._pending_cmd_type or self._drop_tts:
                        continue
                    self.is_bot_speaking = True
                    self._echo_guard_sec = ECHO_GUARD_SEC
                    self.last_activity = time.monotonic()
                    self._set_led("speak")
                    if f["payload"]:
                        try:
                            self.audio_out_queue.put_nowait(f["payload"])
                        except asyncio.QueueFull:
                            pass
                elif eid == EVT_TTS_ENDED:
                    searched = False
                    if self._nav_state in ("lookup", "speak"):
                        self._nav_buffer_ended = True
                        continue
                    if self._nav_state == "playing":
                        self._nav_state = ""
                    self._drop_tts = False
                    self.is_bot_speaking = False
                    self.last_activity = time.monotonic()
                    self._set_led("listen")
                elif eid == EVT_ASR_INFO:
                    # 检测到用户开口说话 / 插话打断，清空待播放队列
                    self._drop_tts = False
                    self._reset_nav()
                    self.last_activity = time.monotonic()
                    self.is_bot_speaking = False
                    while not self.audio_out_queue.empty():
                        try:
                            self.audio_out_queue.get_nowait()
                        except Exception:
                            break
                    self._set_led("listen")
                elif eid == EVT_ASR_RESPONSE:
                    self.last_activity = time.monotonic()
                    try:
                        j = json.loads(f["payload"].decode("utf-8"))
                        results = j.get("results", [])
                        if results:
                            txt = results[0].get("text", "")
                            is_interim = results[0].get("is_interim", True)
                            if txt and is_interim:
                                if diag and diag.t_first_interim == 0.0:
                                    diag.t_first_interim = time.monotonic()
                                clean_interim = self._strip_wakeup_echo_prefix(txt)
                                if self._is_weather_query(clean_interim):
                                    self._drop_tts = True
                                    self._nav_state = "lookup"
                                # 实时语音预检索（250ms 防抖，仅预热 L2 搜索列表，绝不提前播放）
                                self._schedule_interim_presearch(clean_interim)
                                if self._pending_cmd_type:
                                    # 检测到你还在继续说歌名，自动续期等待，绝不中途抢跑
                                    self._schedule_delayed_command(self._pending_cmd_type, append=False)
                            if txt and not is_interim and txt != self._last_asr_text:
                                self._last_asr_text = txt
                                cleaned_txt = self._strip_wakeup_echo_prefix(txt)
                                if diag:
                                    if diag.t_first_final == 0.0:
                                        diag.t_first_final = time.monotonic()
                                    diag.raw_asr_text = txt
                                    diag.cleaned_asr_text = cleaned_txt
                                if cleaned_txt != txt:
                                    print(f"💬 我说：{txt} -> 清理唤醒回声前缀: {cleaned_txt}", flush=True)
                                else:
                                    print(f"💬 我说：{txt}", flush=True)
                                log_chat("user", cleaned_txt)
                                txt = cleaned_txt
                                if self._is_sleep_command(txt):
                                    asyncio.create_task(self.handle_sleep_command(txt))
                                    return
                                # 如果前面已经有正在聚合的放歌/设备指令，把后续半句拼上去并续时等待
                                if self._pending_cmd_type:
                                    self._schedule_delayed_command(self._pending_cmd_type, txt)
                                    continue
                                if self._is_weather_query(txt):
                                    self._drop_tts = True
                                    self._nav_state = "lookup"
                                    self.is_bot_speaking = False
                                    while not self.audio_out_queue.empty():
                                        try:
                                            self.audio_out_queue.get_nowait()
                                        except Exception:
                                            break
                                    asyncio.create_task(self._speak_weather(ws, txt, my_seq))
                                    continue
                                if NAV.enabled:
                                    nav_intent = amap_nav.parse_nav_intent(txt, self._nav_last)
                                    if nav_intent:
                                        self._drop_tts = True
                                        self._start_nav(ws, nav_intent, txt, my_seq)
                                        continue
                                # 优先本地毫秒级识别音乐控制/点歌指令，立刻拦截并清空豆包可能正在生成的无关回复（如念歌词）
                                music_intent = music_player.parse_music_intent(txt)
                                if not music_intent and self._music_ctx:
                                    followup = music_player.resolve_music_followup(txt, self._music_ctx)
                                    if followup:
                                        music_intent = music_player.parse_music_intent(followup)
                                        if music_intent:
                                            txt = followup
                                if music_intent and music_intent.action == "control":
                                    self.is_bot_speaking = False
                                    while not self.audio_out_queue.empty():
                                        try:
                                            self.audio_out_queue.get_nowait()
                                        except Exception:
                                            break
                                    asyncio.create_task(self.handle_music_control(music_intent))
                                    continue
                                if music_intent and music_intent.action == "play":
                                    self.is_bot_speaking = False
                                    while not self.audio_out_queue.empty():
                                        try:
                                            self.audio_out_queue.get_nowait()
                                        except Exception:
                                            break
                                    self._schedule_delayed_command("free_music", txt)
                                    continue
                                if self._is_native_device_command(txt):
                                    self._drop_tts = True
                                    self.is_bot_speaking = False
                                    while not self.audio_out_queue.empty():
                                        try:
                                            self.audio_out_queue.get_nowait()
                                        except Exception:
                                            break
                                    self._schedule_delayed_command("native", txt)
                                    continue
                                self._set_led("think")
                    except Exception:
                        pass
                elif eid == EVT_CHAT_RESPONSE:
                    self.last_activity = time.monotonic()
                    try:
                        j = json.loads(f["payload"].decode("utf-8"))
                        content = j.get("content", "")
                        if self._nav_state:
                            self._nav_reply_id = j.get("reply_id") or self._nav_reply_id
                            continue
                        if content:
                            chat_buf.append(content)
                    except Exception:
                        pass
                elif eid == EVT_CHAT_ENDED:
                    if chat_buf:
                        reply = "".join(chat_buf)
                        print(f"🤖 豆包：{reply}", flush=True)
                        log_chat("assistant", reply)
                        self._music_ctx = music_player.music_followup_context(self._last_asr_text, reply, self._music_ctx)
                        chat_buf.clear()
                elif eid == EVT_SESSION_FINISHED:
                    asyncio.create_task(self.stop_doubao_session("session_finished", expected_seq=my_seq))
                    return
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"⚠️ 豆包接收连接断开 (seq={my_seq}): {e}", flush=True)
            asyncio.create_task(self.stop_doubao_session("recv_closed", expected_seq=my_seq))

    async def handle_local_cmd(self, action: str, text: str) -> dict:
        """仅供本机 127.0.0.1 验收测试与状态查询使用"""
        if action == "mic_probe":
            samples = list(self._recent_mic_probe)
            return {
                "ok": True,
                "noise_floor_rms": round(self._noise_floor_rms, 2),
                "sample_count": len(samples),
                "samples": samples[-10:],
            }
        if action == "trace":
            tr = music_player.get_trace(text) if text else self._active_trace
            if not tr:
                return {"ok": False, "error": "trace_not_found"}
            return {"ok": True, "trace": tr.to_summary_dict()}
        if action == "shell":
            resp = await self.call_xiaoai_rpc("run_shell", text, timeout=8.0)
            return {"ok": True, "data": (resp or {}).get("data")}
        if action == "native":
            await self.forward_to_xiaoai_native(text)
            return {"ok": True, "forwarded": text}
        if action == "presearch":
            intent = music_player.parse_music_intent(text)
            if intent and intent.action == "play":
                music_player.schedule_presearch(intent)
                return {"ok": True, "presearched": intent.search_keyword}
            return {"ok": False}
        if action == "status":
            st = music_player.PLAY_STATE
            pos = await self._query_speaker_position()
            sp_status = ""
            try:
                resp = await self.call_xiaoai_rpc("run_shell", "ubus call mediaplayer player_play_status 2>/dev/null", timeout=2.5)
                sp_status = str((resp or {}).get("data") or "")
            except Exception:
                pass
            return {
                "ok": True,
                "xiaoai_connected": self.xiaoai_ws is not None,
                "is_playing": st.is_playing,
                "is_paused": st.is_paused,
                "play_mode": st.play_mode,
                "current_title": st.current_result.title if st.current_result else "",
                "current_mode": st.current_intent.mode if st.current_intent else "",
                "speaker_pos": pos,
                "speaker_status": sp_status[:300],
                "sleep_timer_remaining": max(0, int(self._sleep_timer_end - time.time())) if self._sleep_timer_end else 0,
            }
        intent = music_player.parse_music_intent(text)
        if not intent:
            return {"ok": False, "raw_text": text, "parsed": None}
        if intent.action == "control":
            res = await self.handle_music_control(intent)
            return {"raw_text": text, "action": "control", "mode": intent.mode, **res}
        res = await self.play_music_intent(intent, announce_searching=False)
        return {"raw_text": text, "action": "play", "intent_mode": intent.mode, "search_keyword": intent.search_keyword, **res}

    async def handle_xiaoai_connection(self, ws):
        self.xiaoai_ws = ws
        print(f"✅ 小爱音箱已连接: {ws.remote_address}", flush=True)

        async def init_speaker():
            await asyncio.sleep(1.0)
            try:
                st = music_player.PLAY_STATE
                if not st.is_playing:
                    await self._reset_speaker_idle("speaker_connect")
                elif not self.in_session:
                    await self._led_off_now()
                await self.call_xiaoai_rpc(
                    "start_recording",
                    {"pcm": "noop", "channels": 1, "bits_per_sample": 16, "sample_rate": 16000, "period_size": 360, "buffer_size": 1440},
                )
                await self.call_xiaoai_rpc(
                    "start_play",
                    {"pcm": "noop", "channels": 1, "bits_per_sample": 16, "sample_rate": 24000, "period_size": 360, "buffer_size": 1440},
                )
                await self._mute_native_wakeup_tip()
                # 通道就绪后用台湾腔小何声音播报连接成功，彻底告别小米原厂 tts_play.sh
                asyncio.create_task(self.speak_xiaohe("connected"))
                print("🎙️ 音箱麦克风(16kHz)与扬声器(24kHz)已接管就绪！全链路统一小何音色", flush=True)
            except Exception as e:
                print(f"⚠️ 初始化音箱通道异常: {e}", flush=True)

        init_task = asyncio.create_task(init_speaker())
        got_first_audio = False
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    try:
                        stream = json.loads(message.decode("utf-8"))
                        if stream.get("tag") == "record":
                            pcm = bytes(stream.get("bytes", []))
                            if not pcm:
                                continue
                            if not got_first_audio:
                                got_first_audio = True
                                print(f"🎧 已收到音箱麦克风实时音频流 ({len(pcm)} bytes/帧)", flush=True)
                            arr_i16 = np.frombuffer(pcm, dtype=np.int16)
                            rms = float(np.sqrt(np.mean(arr_i16.astype(np.float32) ** 2))) if len(arr_i16) else 0.0
                            peak = int(np.max(np.abs(arr_i16))) if len(arr_i16) else 0
                            nz_ratio = float(np.count_nonzero(arr_i16)) / max(len(arr_i16), 1)
                            self._recent_mic_probe.append({
                                "rms": round(rms, 1),
                                "peak": peak,
                                "nz_pct": round(nz_ratio * 100.0, 1),
                                "in_session": self.in_session,
                            })
                            if not self.in_session and rms > 0.0:
                                # 空闲待机时平滑追踪真实环境底噪，避免硬编码过高阈值误把 LX06 低增益人声判为静音
                                self._noise_floor_rms = self._noise_floor_rms * 0.92 + min(rms, 150.0) * 0.08

                            if self.in_session:
                                cur_seq = self._session_seq
                                diag = self._wakeup_diag if (self._wakeup_diag and self._wakeup_diag.session_seq == cur_seq) else None
                                if diag:
                                    diag.mic_total_frames += 1
                                    diag.raw_stat.record(pcm)
                                    if diag.t_first_mic == 0.0:
                                        diag.t_first_mic = time.monotonic()

                                # 动态人声检测阈值（适配 LX06 noop 通道实际增益，不盲目写死 220）
                                speech_thr = max(35.0, self._noise_floor_rms * 2.2)

                                # 核心修复：在采集时刻实时执行防回声过滤（彻底杜绝建连期间入队的“在”字回声帧在消费时逃逸！）
                                is_echo_window = self._is_speaker_playing()
                                is_speech = False
                                if is_echo_window:
                                    kw = self.kws.feed(pcm)
                                    # 播报回声里「停下来」会被听成「停一下」，单字「豆包」也容易自触发；打断只用明确唤醒词
                                    if kw and kw in ("豆包豆包", "你好豆包"):
                                        asyncio.create_task(self.interrupt_speaking(kw))
                                    out_pcm = b"\x00" * len(pcm)
                                    if diag:
                                        diag.echo_filtered_frames += 1
                                else:
                                    out_pcm = pcm
                                    is_speech = rms >= speech_thr and peak >= 100
                                    if diag:
                                        if is_speech:
                                            diag.mic_speech_frames += 1
                                            if diag.t_first_speech == 0.0:
                                                diag.t_first_speech = time.monotonic()
                                        else:
                                            diag.mic_silent_frames += 1

                                now_m = time.monotonic()
                                if is_speech:
                                    self._speech_hangover_until = now_m + SPEECH_HANGOVER_SEC
                                    should_upload = True
                                elif is_echo_window:
                                    should_upload = False
                                else:
                                    should_upload = now_m < self._speech_hangover_until

                                if diag:
                                    diag.filtered_stat.record(out_pcm)

                                if not should_upload:
                                    if not is_echo_window:
                                        self._speech_preroll.append(pcm)
                                    if diag:
                                        diag.skip_upload_frames += 1
                                else:
                                    if self._speech_preroll:
                                        for pre in self._speech_preroll:
                                            self._enqueue_upload_pcm(cur_seq, pre, diag)
                                        self._speech_preroll.clear()
                                    self._enqueue_upload_pcm(cur_seq, out_pcm, diag)
                            else:
                                kw = self.kws.feed(pcm)
                                if kw and kw != "停一下":
                                    asyncio.create_task(self.start_doubao_session(kw))
                    except Exception:
                        pass
                elif isinstance(message, str):
                    try:
                        msg = json.loads(message)
                    except Exception:
                        continue
                    if "Response" in msg:
                        resp = msg["Response"]
                        fut = self.pending_rpc.get(resp.get("id"))
                        if fut and not fut.done():
                            fut.set_result(resp)
                    elif "Request" in msg:
                        req = msg["Request"]
                        if req.get("command") == "get_version":
                            await self.send_xiaoai(json.dumps({"Response": {"id": req.get("id", "0"), "data": "1.0.0"}}))
                    elif "Event" in msg:
                        ev = msg["Event"]
                        if isinstance(ev, dict) and ev.get("event") == "playing":
                            new_state = str(ev.get("data") or "").lower()
                            prev_state = self._last_xiaoai_play_state
                            self._last_xiaoai_play_state = new_state
                            # 仅记录音箱播放器上报的 PLAYER_PLAYING 状态（不冒充真实出声，真实进度由代理字节流确认）
                            if (
                                new_state == "playing"
                                and self._active_trace
                                and self._active_trace.t_play_cmd_sent is not None
                                and self._active_trace.t_player_playing is None
                            ):
                                self._active_trace.t_player_playing = time.monotonic()
                            # 监测曲目自然播放结束（playing -> idle 且非手动停止/暂停）
                            st = music_player.PLAY_STATE
                            if prev_state == "playing" and new_state == "idle" and st.is_playing and not st.is_paused and not self._manual_stop_or_pause:
                                if self._last_music_push_ts and (time.monotonic() - self._last_music_push_ts) < 3.0:
                                    pass
                                elif st.play_mode == "single_loop" and st.current_result:
                                    asyncio.create_task(self._push_url_to_speaker(st.current_result.url))
                                elif len(st.queue) > 1:
                                    if st.play_mode == "random" and len(st.queue) > 2:
                                        nxt = random.choice([i for i in range(len(st.queue)) if i != st.queue_idx])
                                    else:
                                        nxt = (st.queue_idx + 1) % len(st.queue)
                                    print(f"🔁 分P自然播完，自动连播下一首 [{nxt + 1}/{len(st.queue)}]", flush=True)
                                    asyncio.create_task(self._play_queue_index(nxt))
                                elif self._should_continue_playlist(st):
                                    if not (self._playlist_continue_task and not self._playlist_continue_task.done()):
                                        self._playlist_continue_task = asyncio.create_task(
                                            self._continue_after_playlist_end()
                                        )
                                else:
                                    asyncio.create_task(self._on_playback_truly_ended("idle"))
                        elif isinstance(ev, dict) and ev.get("event") == "instruction":
                            data = ev.get("data")
                            if isinstance(data, dict) and data.get("NewLine"):
                                try:
                                    line = json.loads(data["NewLine"])
                                    hdr = line.get("header") or {}
                                    pl = line.get("payload") or {}
                                    if hdr.get("namespace") == "SpeechRecognizer" and hdr.get("name") == "RecognizeResult":
                                        results = pl.get("results") or []
                                        txt = results[0].get("text", "") if results else ""
                                        if not txt and not pl.get("is_vad_begin"):
                                            # 硬件级“小爱同学”被唤醒 -> 接管为豆包极速唤醒/打断
                                            asyncio.create_task(self.on_xiaoai_hardware_wakeup())
                                        elif txt and pl.get("is_final"):
                                            # 若刚转交酷狗/米家则放行执行，否则静默打断不让原版小爱抢答
                                            if time.monotonic() >= self._native_ignore_until:
                                                asyncio.create_task(self.abort_xiaoai())
                                except Exception:
                                    pass
        except Exception as e:
            print(f"❌ 音箱连接异常: {e}", flush=True)
        finally:
            init_task.cancel()
            if self._chapter_watch_task and not self._chapter_watch_task.done():
                self._chapter_watch_task.cancel()
            try:
                if not music_player.PLAY_STATE.is_playing:
                    await self._reset_speaker_idle("xiaoai_disconnected")
            except Exception:
                pass
            await self.stop_doubao_session("xiaoai_disconnected")
            if self.xiaoai_ws is ws:
                self.xiaoai_ws = None
            self._native_tip_muted = False
            print("❌ 小爱音箱已断开连接", flush=True)


async def main():
    music_player.start_music_http_server()
    models_dir = MODELS_DIR
    print("🚀 正在加载本地离线唤醒模型 (sherpa-onnx)...", flush=True)
    kws = LocalKWS(models_dir)
    bridge = DoubaoBridge(kws)
    await bridge._ensure_voice("zai")
    voice_task = asyncio.create_task(bridge.prepare_voice_bank())
    loop = asyncio.get_running_loop()

    def _sync_local_cmd(action: str, text: str) -> dict:
        fut = asyncio.run_coroutine_threadsafe(bridge.handle_local_cmd(action, text), loop)
        return fut.result(timeout=25.0)

    music_player.set_local_cmd_handler(_sync_local_cmd)

    async with websockets.serve(
        bridge.handle_xiaoai_connection,
        "0.0.0.0",
        4399,
        max_size=16 * 1024 * 1024,
        ping_interval=20,
        ping_timeout=20,
    ):
        print('✅ 豆包实时语音服务端已启动: "0.0.0.0:4399"', flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
