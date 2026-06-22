#!/usr/bin/env python3
"""
plc_watch.py — PLC 反馈寄存器只读监视工具（用于反推点表）

作用：实时读取候选 DB，把"正在变化"的字节高亮出来。
用法：操作员用遥控器单独动一个轴（如只动大车），
      看哪个 DB / 偏移的值在变 → 那就是该轴的反馈地址。

⚠️ 本工具只读 PLC（Cli_DBRead），绝不写入。

运行：
  python3 plc_watch.py                 # 监视默认候选 DB
  python3 plc_watch.py --dbs 2,9,16    # 指定要监视的 DB
  python3 plc_watch.py --ip 192.168.0.1
"""

import argparse
import ctypes
import struct
import time
from pathlib import Path

LIBSNAP7 = str(Path(__file__).parent / "动态库" / "libsnap7.so")


def decode_line(raw: bytes) -> str:
    """把一段字节按多种类型解码，方便人眼识别位置/速度。"""
    out = []
    if len(raw) >= 8:
        try:
            out.append(f"f64@0={struct.unpack('>d', raw[0:8])[0]:.3f}")
        except struct.error:
            pass
    for off in range(0, min(len(raw), 16) - 3, 4):
        i32 = struct.unpack('>i', raw[off:off + 4])[0]
        f32 = struct.unpack('>f', raw[off:off + 4])[0]
        out.append(f"i32@{off}={i32}")
        if abs(f32) > 1e-6 and abs(f32) < 1e9:
            out.append(f"f32@{off}={f32:.3f}")
    return "  ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.0.1")
    ap.add_argument("--rack", type=int, default=0)
    ap.add_argument("--slot", type=int, default=1)
    ap.add_argument("--dbs", default="2,9,16,8", help="逗号分隔的 DB 号")
    ap.add_argument("--hz", type=float, default=5.0)
    args = ap.parse_args()

    dbs = [int(x) for x in args.dbs.split(",") if x.strip()]

    snap7 = ctypes.CDLL(LIBSNAP7)
    snap7.Cli_Create.restype = ctypes.c_void_p
    snap7.Cli_ConnectTo.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    snap7.Cli_DBRead.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

    cli = snap7.Cli_Create()
    if snap7.Cli_ConnectTo(cli, args.ip.encode(), args.rack, args.slot) != 0:
        print(f"连接 PLC 失败: {args.ip} (rack={args.rack}, slot={args.slot})")
        return
    print(f"已连接 PLC {args.ip} | 监视 DB={dbs} | 只读 | Ctrl+C 退出\n")

    # 探测每个 DB 的可读大小
    sizes = {}
    for db in dbs:
        for sz in (358, 256, 128, 64, 50, 32, 18, 16, 8, 4):
            buf = (ctypes.c_ubyte * sz)()
            if snap7.Cli_DBRead(cli, db, 0, sz, buf) == 0:
                sizes[db] = min(sz, 64)  # 监视前 64 字节足够找位置
                break
    print("各 DB 监视长度:", sizes, "\n")

    prev = {db: None for db in dbs}
    rate = 1.0 / args.hz
    try:
        while True:
            ts = time.strftime("%H:%M:%S")
            for db in dbs:
                sz = sizes.get(db)
                if not sz:
                    continue
                buf = (ctypes.c_ubyte * sz)()
                if snap7.Cli_DBRead(cli, db, 0, sz, buf) != 0:
                    continue
                raw = bytes(buf)
                changed = ""
                if prev[db] is not None and raw != prev[db]:
                    diff = [i for i in range(sz) if raw[i] != prev[db][i]]
                    changed = f"  <<< 变化字节偏移: {diff}"
                if changed:  # 只在有变化时打印，方便观察
                    print(f"[{ts}] DB{db}: {decode_line(raw)}{changed}")
                prev[db] = raw
            time.sleep(rate)
    except KeyboardInterrupt:
        print("\n退出监视")
    finally:
        snap7.Cli_Disconnect(cli)


if __name__ == "__main__":
    main()
