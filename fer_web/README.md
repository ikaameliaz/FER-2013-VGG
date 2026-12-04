# Web App Emgit add README.mdosi Wajah + Grad-CAM

## Struktur
```
fer_web/
├── app.py
├── requirements.txt
├── fer2013_emotion.keras   <- taruh model hasil training Colab di sini
└── templates/index.html
```

## Cara menjalankan (lokal)
1. Download `fer2013_emotion.keras` dari Colab (atau dari Google Drive: MyDrive/fer_emotion/).
2. Taruh di folder yang sama dengan `app.py`.
3. Gunakan Python 3.10-3.11, lalu:
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
   pip install -r requirements.txt
   python app.py
   ```
4. Buka http://127.0.0.1:5000

Catatan: versi TensorFlow di `requirements.txt` sebaiknya sama dengan versi di Colab
saat model disimpan (cek dengan `print(tf.__version__)` di notebook), kalau tidak, file `.keras`
bisa gagal dimuat.

## Deploy online (opsional)
- Hugging Face Spaces (Docker/Gradio-Flask), Render, atau Railway.
  Start command: `gunicorn app:app --workers 1 --timeout 120`
- Webcam di web online butuh HTTPS (otomatis di layanan di atas).
