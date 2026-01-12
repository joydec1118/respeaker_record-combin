import numpy as np
import sounddevice as sd
import librosa
import tflite_runtime.interpreter as tflite
import time
import csv
from tuning import Tuning
import usb.core
import usb.util
import time
dev = usb.core.find(idVendor=0x2886, idProduct=0x0018)
import csv
import soundfile as sf
import os
import re
# ====== 資料夾設定 ======
SAVE_FOLDER = 'save'
os.makedirs(SAVE_FOLDER, exist_ok=True)

# 搜尋 save 資料夾中最大的檔名 index
existing_files = [f for f in os.listdir(SAVE_FOLDER) if re.match(r'output_(\d+)\.wav', f)]
if existing_files:
    indices = [int(re.findall(r'output_(\d+)\.wav', f)[0]) for f in existing_files]
    index = max(indices)
else:
    index = 0


# ====== 參數設定 ======
OUTPUT_CSV = 'Record.csv'
MODEL_PATH = 'yamnet.tflite'
LABEL_PATH = 'yamnet_class_map.csv'
SAMPLE_RATE = 16000
BLOCK_DURATION = 0.5  # 每段錄音長度（秒）
# ====== 載入 labels ======
with open(LABEL_PATH, 'r') as f:
    reader = csv.reader(f)
    next(reader)  # 跳過標頭
    class_names = [row[2] for row in reader]

# ====== 載入 TFLite 模型 ======
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
INPUT_SHAPE = input_details[0]['shape']
SAMPLE_LENGTH = INPUT_SHAPE[0] if len(INPUT_SHAPE) == 1 else INPUT_SHAPE[1]

# ====== 分析音訊，回傳 top 3 ======
def classify(audio_data):
    if len(audio_data.shape) > 1:
        audio_data = audio_data.mean(axis=1)  # 多通道轉單聲道
    audio_data = librosa.resample(audio_data, orig_sr=16000, target_sr=SAMPLE_RATE)

    if len(audio_data) < SAMPLE_LENGTH:
        audio_data = np.pad(audio_data, (0, SAMPLE_LENGTH - len(audio_data)))
    else:
        audio_data = audio_data[:SAMPLE_LENGTH]

    audio_data = audio_data.astype(np.float32)

    interpreter.set_tensor(input_details[0]['index'], audio_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]
    top_indices = np.argsort(output_data)[-3:][::-1]
    top_results = [(class_names[i], output_data[i]) for i in top_indices]

    return top_results

# ====== 實時錄音與分類 ======
def callback(indata, frames, time_info, status):
    global index
    try:
        if status:
            print(f"⚠️ 音訊狀態異常: {status}")
        if indata is None:
            print("⚠️ 沒有音訊資料")
            return

        audio = indata[:, 0]  # 使用第 1 支麥克風
        label_scores = classify(audio)

        if dev:
            Mic_tuning = Tuning(dev)
            print(f"🎉 direction：{Mic_tuning.direction:.2f}")
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        index += 1
        sf.write(f'{SAVE_FOLDER}/output_{index}.wav', indata, SAMPLE_RATE)
        print(f"➡️ [{now}]==== {index}===== 前3名結果：")
        for i, (label, score) in enumerate(label_scores):
            print(f"  - {i+1}st: {label}（{score:.2f}）")
        
        
        if len(label_scores) >= 3:
            row = [
                now,
                index,
                Mic_tuning.direction,
                label_scores[0][0], f"{label_scores[0][1]:.4f}",
                label_scores[1][0], f"{label_scores[1][1]:.4f}",
                label_scores[2][0], f"{label_scores[2][1]:.4f}",
            ]
            with open(OUTPUT_CSV, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)      

    except Exception as e:
        print("❌ 發生錯誤:", e)

# ====== 主程式 ======
print("🎤 開始偵測... Ctrl+C 結束")
try:

    if not os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['時間','index','direction','1st標籤', '1st信心分數',
                             '2nd標籤', '2nd信心分數',
                             '3rd標籤', '3rd信心分數'])

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=6,
                        dtype='float32',
                        blocksize=int(SAMPLE_RATE * BLOCK_DURATION),
                        callback=callback,
                        latency='low',
                        device=2):  # 你可根據實際設備調整 device index
        while True:
            time.sleep(0.1)
except KeyboardInterrupt:
    print("🛑 結束")

