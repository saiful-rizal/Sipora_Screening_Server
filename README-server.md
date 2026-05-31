# SIPORA Screening Server Mandiri

Service ini memisahkan proses screening Python dari hosting PHP. Mobile tetap
memanggil `sipora_api.php`, lalu PHP meneruskan file ke server Python melalui
`SIPORA_SCREENING_SERVER_URL`.

## Jalankan Lokal

```powershell
python -m pip install -r api/screening/requirements.txt
python api/screening/screening_server.py --host 0.0.0.0 --port 8000
```

Tes health:

```powershell
curl http://127.0.0.1:8000/health
```

Endpoint screening:

```http
POST /screen_document
Content-Type: application/json

{
  "original_file_name": "dokumen.pdf",
  "file_bytes_base64": "...",
  "tipe_dokumen": "Laporan Akhir"
}
```

## Hubungkan Hostinger PHP ke Server Ini

Di environment Hostinger atau file `.env` backend, set:

```env
SIPORA_SCREENING_SERVER_URL=https://domain-server-python-anda.com
SIPORA_SCREENING_SERVER_TIMEOUT=180
```

Jika server Python memakai path lengkap, ini juga boleh:

```env
SIPORA_SCREENING_SERVER_URL=https://domain-server-python-anda.com/screen_document
```

Setelah itu upload ulang:

- `sipora_api/sipora_api.php`
- `sipora_api/config.php`

## Deploy Saran

Gunakan VPS, Railway, Render, Fly.io, atau server kampus yang mendukung:

- Python 3.10+
- `pip install -r api/screening/requirements.txt`
- Tesseract OCR jika ingin OCR penuh
- port publik HTTPS

Hostinger shared hosting biasanya tidak cocok untuk menjalankan Python OCR/YOLO
langsung, sehingga PHP perlu memanggil service ini lewat HTTP.
