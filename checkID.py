import sounddevice as sd

# 列出所有音訊裝置
print(sd.query_devices())

# 若只想印出設備 ID 和名稱
for idx, device in enumerate(sd.query_devices()):
    print(f"ID {idx}: {device['name']}")
