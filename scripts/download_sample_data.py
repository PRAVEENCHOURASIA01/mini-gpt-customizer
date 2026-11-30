import os
import re
import urllib.request

def download_file(url: str, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not os.path.exists(output_path):
        urllib.request.urlretrieve(url, output_path)

def main() -> None:
    sample_url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    target_path = os.path.join("data", "tinyshakespeare.txt")
    download_file(sample_url, target_path)

if __name__ == "__main__":
    main()
