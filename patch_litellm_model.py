import sys

p = "/mnt/4sd/litellm/config.yaml"
key = sys.argv[1]

s = open(p, encoding="utf-8").read()
entry = f"""model_list:
- model_name: sensevoice-asr
  litellm_params:
    model: openai/whisper-1
    api_base: http://sensevoice:8000/v1
    api_key: {key}
    timeout: 120"""

if "model_list: []" not in s:
    print("!! 没找到 model_list: []，中止，避免改坏配置")
    sys.exit(1)

s = s.replace("model_list: []", entry, 1)
open(p, "w", encoding="utf-8").write(s)
print("=== 改后前 500 字符 ===")
print(s[:500])
