#!/usr/bin/env python3
"""容器内音频解码器自检：PyAV 能不能开各种容器/编码，错误原文是什么。"""
import av, soundfile

FILES = ["/tmp/a_he.m4a"]
for f in FILES:
    try:
        c = av.open(f)
        s = c.streams.audio[0]
        print("PyAV 打开成功:", f, "|codec:", s.codec_context.name, "|rate:", s.rate, "|ch:", s.channels)
        n = 0
        for _ in c.decode(s):
            n += 1
        c.close()
        print("  解码帧数:", n)
    except Exception as e:
        print("PyAV 失败:", repr(e)[:300])
    try:
        print("  soundfile:", soundfile.info(f))
    except Exception as e:
        print("  soundfile 失败:", repr(e)[:150])

print("--- 容器内可用解码器 ---")
for name in ["aac", "amr_nb", "amr_wb", "opus", "vorbis", "mp3", "flac"]:
    try:
        print(f"  {name} -> ok ({av.codec.Codec(name, 'r').long_name})")
    except Exception as e:
        print(f"  {name} -> 缺失 {repr(e)[:60]}")

print("--- 容器内 ffmpeg 版本 ---")
print(av.ffmpeg_version_info)
