"""Download a model into the Hugging Face cache while keeping the PC awake (an unattended download stalled when the
PC went to sleep). Resumes partial downloads.

usage: python download_model.py GD-ML/AutoDrive-R2-7B
"""
import ctypes
import sys

from huggingface_hub import snapshot_download

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def keep_awake(flags):
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def main():
    keep_awake(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        # *.jinja: newer models keep their chat template in chat_template.jinja instead of a json file
        print(snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]))
    finally:
        keep_awake(ES_CONTINUOUS)


if __name__ == "__main__":
    main()
