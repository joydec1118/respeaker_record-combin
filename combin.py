import sys
from pydub import AudioSegment

def merge_audio_range(start_idx, end_idx, output_filename="Record.wav"):
    combined = AudioSegment.empty()

    for idx in range(start_idx, end_idx + 1):
        filename = f"save/output_{idx}.wav"
        try:
            print(f"Loading: {filename}")
            audio = AudioSegment.from_wav(filename)
            combined += audio
        except FileNotFoundError:
            print(f"Warning: {filename} not found. Skipping.")

    if len(combined) > 0:
        combined.export(output_filename, format="wav")
        print(f"Merged file saved as: {output_filename}")
    else:
        print("No valid audio files were found to merge.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python combin.py <start_index> <end_index>")
        sys.exit(1)

    try:
        start_idx = int(sys.argv[1])
        end_idx = int(sys.argv[2])
    except ValueError:
        print("Both start_index and end_index must be integers.")
        sys.exit(1)

    if start_idx > end_idx:
        print("start_index must be less than or equal to end_index.")
        sys.exit(1)

    merge_audio_range(start_idx, end_idx)

