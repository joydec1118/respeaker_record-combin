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


# ====== 參數設定 ======
MODEL_PATH = 'yamnet.tflite'
LABEL_PATH = 'yamnet_class_map.csv'
SAMPLE_RATE = 16000
BLOCK_DURATION = 0.5  # 每段錄音長度（秒）
CLAP_KEYWORDS = ['clapping', 'applause', 'finger snapping', 'bang', 'slap', 'impact noise']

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
    try:
        if status:
            print(f"⚠️ 音訊狀態異常: {status}")
        if indata is None:
            print("⚠️ 沒有音訊資料")
            return

        audio = indata[:, 0]  # 使用第 1 支麥克風
        label_scores = classify(audio)
        detected = False

        for label, score in label_scores:
            if any(k in label.lower() for k in CLAP_KEYWORDS) and score > 0.1:
                print(f"🎉 拍手聲偵測到！類別：{label}, 機率：{score:.2f}")
                if dev:
                    Mic_tuning = Tuning(dev)
                    print(f"🎉 拍手聲direction：{Mic_tuning.direction:.2f}")
                detected = True

        if not detected:
            print("➡️ 前3名結果：")
            for label, score in label_scores:
                print(f"  - {label}（{score:.2f}）")

    except Exception as e:
        print("❌ 發生錯誤:", e)

# ====== 主程式 ======
print("🎤 開始偵測拍手聲... Ctrl+C 結束")
try:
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

