"""人流量统计的本地持久化——CROSSSTAT 行为子类型每个周期（duration_thresh 秒）
上报一次 count_in/count_out，原来只会推给 Go 后端就丢掉，这里额外落一份到本地
SQLite，供 /v1/traffic/summary 按时间范围聚合查询（比如"哪个小时人最多"）。

写入频率很低（每个配置了 CROSSSTAT 的算法最多每 duration_thresh 秒一行），所以
每次写用一个短连接（开→写→关），不需要维护常驻连接或者自己加锁；sqlite3 本身
保证同一个数据库文件的并发写入是串行、安全的。
"""
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

import config as _cfg

_DB_PATH = None


def _get_db_path() -> str:
    global _DB_PATH
    if _DB_PATH is None:
        _DB_PATH = _cfg.get('traffic_stats', 'db_path', 'data/traffic_stats.db')
    return _DB_PATH


def init_db() -> None:
    """建表 + 索引 + 开 WAL（减少查询接口读的时候跟检测线程写互相阻塞），
    进程启动时调用一次；重复调用是安全的（全部是 IF NOT EXISTS）。"""
    db_path = _get_db_path()
    dirname = os.path.dirname(db_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    conn = sqlite3.connect(db_path, timeout=5)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS foot_traffic (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detect_id TEXT NOT NULL,
                camera_name TEXT,
                algo_id TEXT NOT NULL,
                window_start REAL NOT NULL,
                window_end REAL NOT NULL,
                count_in INTEGER NOT NULL,
                count_out INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_foot_traffic_time ON foot_traffic(window_end)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_foot_traffic_detect_time "
                     "ON foot_traffic(detect_id, window_end)")
        conn.commit()
    finally:
        conn.close()


def record_window(detect_id: str, camera_name: str, algo_id: str,
                   window_start: float, window_end: float,
                   count_in: int, count_out: int) -> None:
    """插入一条周期统计记录。单条 INSERT 失败（比如磁盘满、db 文件被占用）不应该
    影响检测主循环——调用方（_advanced.py）不依赖这里的返回值，异常在这里兜底
    打日志就好，不往上抛。"""
    try:
        conn = sqlite3.connect(_get_db_path(), timeout=5)
        try:
            conn.execute(
                "INSERT INTO foot_traffic "
                "(detect_id, camera_name, algo_id, window_start, window_end, count_in, count_out, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (detect_id, camera_name, algo_id, window_start, window_end, count_in, count_out, time.time())
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        print(f"[WARN] _traffic_store.record_window failed ({e}); this window's foot-traffic count is lost")


def query_aggregated(detect_id: Optional[str], start: float, end: float,
                      granularity: str = 'hour') -> List[Dict[str, Any]]:
    """按 granularity（hour/day）把 [start, end) 时间范围内的记录分桶求和。
    detect_id 为空/None 时聚合所有摄像头。桶的时间用本地时区（跟摄像头现场的
    "几点人最多"这种问题对齐，而不是 UTC），按桶时间升序返回。"""
    bucket_fmt = '%Y-%m-%d %H:00:00' if granularity == 'hour' else '%Y-%m-%d'

    sql = f"""
        SELECT strftime('{bucket_fmt}', window_start, 'unixepoch', 'localtime') AS bucket,
               SUM(count_in) AS count_in,
               SUM(count_out) AS count_out
        FROM foot_traffic
        WHERE window_end >= ? AND window_start < ?
    """
    params: List[Any] = [start, end]
    if detect_id:
        sql += " AND detect_id = ?"
        params.append(detect_id)
    sql += " GROUP BY bucket ORDER BY bucket ASC"

    conn = sqlite3.connect(_get_db_path(), timeout=5)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    return [
        {'bucketStart': row['bucket'], 'countIn': row['count_in'] or 0, 'countOut': row['count_out'] or 0}
        for row in rows
    ]
