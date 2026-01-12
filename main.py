import numpy as np
import sounddevice as sd
import librosa
import tflite_runtime.interpreter as tflite
import time
import csv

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
# ====== 分析音訊 ======
def classify(audio_data):
    # Resample to 16kHz mono if needed
    if len(audio_data.shape) > 1:
        audio_data = audio_data.mean(axis=1)  # 多通道轉單聲道
    audio_data = librosa.resample(audio_data, orig_sr=16000, target_sr=SAMPLE_RATE)

    # 確保音訊長度符合要求
    if len(audio_data) < SAMPLE_LENGTH:
        audio_data = np.pad(audio_data, (0, SAMPLE_LENGTH - len(audio_data)))
    else:
        audio_data = audio_data[:SAMPLE_LENGTH]

    audio_data = audio_data.astype(np.float32)

    # 模型輸入
    interpreter.set_tensor(input_details[0]['index'], audio_data)
    #interpreter.set_tensor(input_details[0]['index'], np.expand_dims(audio_data, axis=0))
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]
    # 找出最大機率的類別
    top_index = np.argmax(output_data)
    top_score = output_data[top_index]
    top_label = class_names[top_index]

    return top_label, top_score

# ====== 實時錄音與分類 ======
def callback(indata, frames, time_info, status):
   try:
      if status:
          print(f"⚠️ 音訊狀態異常: {status}")
      if indata is None:
          print("⚠️ 沒有音訊資料")
          return
      audio = indata[:, 0] 
      #audio = indata.flatten()
      label, score = classify(audio)
      if any(k in label.lower() for k in CLAP_KEYWORDS) and score > 0.1:
          print(f"🎉 拍手聲偵測到！類別：{label}, 機率：{score:.2f}")
      else:
          print(f"➡️ 其他聲音：{label}（{score:.2f}）")
   except Exception as e:
      print("❌ 發生錯誤:", e)
# ====== 主程式 ======
print("🎤 開始偵測拍手聲... Ctrl+C 結束")
try:
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=6,
                        dtype='float32',
                        blocksize=int(SAMPLE_RATE * BLOCK_DURATION),
                        callback=callback,
                        #latency='low',
                        device=2):
        while True:
            time.sleep(0.1)
except KeyboardInterrupt:
    print("🛑 結束")
