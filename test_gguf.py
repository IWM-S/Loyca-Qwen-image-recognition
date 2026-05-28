from openai import OpenAI
from PIL import Image
import io
import base64
import time
import threading
import requests
import sys

IMAGE_PATH = "./pic/ramen.jpg"
SERVER_URL = "http://localhost:8080"

# --- 1. 画像リサイズ関数 ---
def image_to_base64_data_uri(file_path, max_size=1024):
    with Image.open(file_path) as img:
        img.thumbnail((max_size, max_size))
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        base64_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return f"data:image/jpeg;base64,{base64_data}"

# --- 2. サーバーの進捗を監視する関数（別スレッドで動かします） ---
def print_progress(stop_event):
    sys.stdout.write("画像をサーバーに送信しました。解析を開始します...\n")
    while not stop_event.is_set():
        try:
            # サーバーの隠しAPIから現在のスロット（処理）状況を取得
            res = requests.get(f"{SERVER_URL}/slots", timeout=1).json()
            if len(res) > 0 and res[0]["state"] != 0:
                processed = res[0].get("n_prompt_tokens_processed", 0)
                total = res[0].get("n_prompt_tokens", 1)
                
                if total > 0 and processed < total:
                    percent = int((processed / total) * 100)
                    # プログレスバーの描画（例: [██████....] 60%）
                    bar_length = 30
                    filled = int(bar_length * processed / total)
                    bar = '█' * filled + '-' * (bar_length - filled)
                    
                    # 同じ行を上書きしてアニメーションさせる
                    sys.stdout.write(f"\r📸 画像を読み込み中: [{bar}] {percent}% ({processed}/{total} tokens)")
                    sys.stdout.flush()
        except:
            pass
        time.sleep(0.5) # 0.5秒ごとに進捗をチェック

# --- 3. メイン処理 ---
client = OpenAI(base_url=f"{SERVER_URL}/v1", api_key="local")

print("画像の準備中...")
image_data = image_to_base64_data_uri(IMAGE_PATH, max_size=768) # 速度重視で768pxに指定

# 進捗監視スレッドの開始
stop_event = threading.Event()
progress_thread = threading.Thread(target=print_progress, args=(stop_event,))
progress_thread.start()

start_time = time.time()

try:
    # 推論の実行（ここでは画面がブロックされて待ち状態になります）
    response = client.chat.completions.create(
        model="qwen-vl",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "この画像はどのような画面ですか？また、画像内の文字をすべて抽出してください。"},
                    {"type": "image_url", "image_url": {"url": image_data}}
                ]
            }
        ],
        max_tokens=512,
        stream=True
    )

    # 最初の1文字目が返ってきたら、画像読み込み完了！
    # 監視スレッドを停止させます
    stop_event.set()
    progress_thread.join()
    
    sys.stdout.write("\r📸 画像の読み込み完了！ 文字の抽出を開始します...                                \n")
    sys.stdout.write("\n--- 解析結果 ---\n")
    
    # テキストのストリーミング表示
    for chunk in response:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)

except Exception as e:
    stop_event.set()
    print(f"\nエラーが発生しました: {e}")

finally:
    print(f"\n\n⏱️ 合計処理時間: {time.time() - start_time:.2f}秒")