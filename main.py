from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import cv2
import pytesseract
import numpy as np
import pandas as pd
import hashlib
import json
import base64
import re
import os

app = FastAPI(title="Keuangan Pintar - OCR Struk Belanja")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
EXCEL_FILE = "rekap_belanja.xlsx"
HASH_FILE = "scanned_hashes.json"

INVALID_DESCRIPTIONS = {
    "nama file struk",
    "tanggal transaksi",
    "total belanja",
    "keterangan",
    "-",
    "---",
    ""
}


class ManualTransaction(BaseModel):
    tanggal: str
    keterangan: str
    kategori: str
    jumlah: int


class UpdateTransaction(BaseModel):
    index: int
    tanggal: str
    keterangan: str
    kategori: str
    jumlah: int


class DeleteTransaction(BaseModel):
    index: int


def load_scanned_hashes():
    if not os.path.exists(HASH_FILE):
        return []
    try:
        with open(HASH_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_scanned_hash(file_hash):
    hashes = load_scanned_hashes()
    if file_hash not in hashes:
        hashes.append(file_hash)
        with open(HASH_FILE, "w", encoding="utf-8") as f:
            json.dump(hashes, f)


def clean_dataframe(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=["Tanggal", "Keterangan", "Kategori", "Jumlah", "Sumber"])

    for col in ["Tanggal", "Keterangan", "Kategori", "Jumlah", "Sumber"]:
        if col not in df.columns:
            if col == "Jumlah":
                df[col] = 0
            elif col == "Kategori":
                df[col] = "Pengeluaran"
            elif col == "Sumber":
                df[col] = "Catatan"
            else:
                df[col] = "-"

    df["Tanggal"] = df["Tanggal"].fillna("-").astype(str).str.strip()
    df["Keterangan"] = df["Keterangan"].fillna("-").astype(str).str.strip()
    df["Kategori"] = df["Kategori"].fillna("Pengeluaran").astype(str).str.strip()
    df["Sumber"] = df["Sumber"].fillna("Catatan").astype(str).str.strip()
    df["Jumlah"] = pd.to_numeric(df["Jumlah"], errors="coerce").fillna(0).astype(int)

    mask_valid = (
        ~df["Keterangan"].str.lower().isin(INVALID_DESCRIPTIONS)
        & (df["Jumlah"] != 0)
    )
    df_clean = df[mask_valid].copy().reset_index(drop=True)
    return df_clean


def get_excel_data():
    if not os.path.exists(EXCEL_FILE):
        df_init = pd.DataFrame(columns=["Tanggal", "Keterangan", "Kategori", "Jumlah", "Sumber"])
        df_init.to_excel(EXCEL_FILE, index=False)
        return df_init
    try:
        df = pd.read_excel(EXCEL_FILE)
        return clean_dataframe(df)
    except Exception:
        df_init = pd.DataFrame(columns=["Tanggal", "Keterangan", "Kategori", "Jumlah", "Sumber"])
        df_init.to_excel(EXCEL_FILE, index=False)
        return df_init


def save_excel_data(df):
    try:
        df_clean = clean_dataframe(df)
        df_clean.to_excel(EXCEL_FILE, index=False)
        return df_clean
    except PermissionError:
        raise HTTPException(
            status_code=500,
            detail="File 'rekap_belanja.xlsx' sedang terbuka di Excel/WPS! Tutup dulu file Excel-nya lalu coba lagi."
        )


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    if maxWidth < 80 or maxHeight < 80:
        return image

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))


def sharpen_document(gray_img):
    gaussian = cv2.GaussianBlur(gray_img, (0, 0), 1.5)
    sharpened = cv2.addWeighted(gray_img, 1.6, gaussian, -0.6, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def camscanner_stage(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 40, 140)

    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    doc_cnt = None
    img_area = img.shape[0] * img.shape[1]

    for c in contours[:5]:
        area = cv2.contourArea(c)
        if area < img_area * 0.12:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_cnt = approx.reshape(4, 2)
            break

    if doc_cnt is not None:
        cropped = four_point_transform(img, doc_cnt)
    else:
        cropped = img

    crop_gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    contrasted = clahe.apply(crop_gray)
    scanned_view = sharpen_document(contrasted)
    return cropped, scanned_view


def ocr_extraction_stage(scanned_img):
    h, w = scanned_img.shape[:2]
    scale = 2 if max(h, w) < 1800 else 1
    if scale > 1:
        proc = cv2.resize(scanned_img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    else:
        proc = scanned_img

    raw_text = pytesseract.image_to_string(proc, config=r'--oem 3 --psm 6')
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return "\n".join(lines)


def extract_total_amount(cleaned_text, lines):
    nominal_candidates = []
    for line in lines:
        if re.search(r'(?:total\s*bayar|grand\s*total|sub\s*total|total|bayar|rp)', line, re.IGNORECASE):
            found_nums = re.findall(r'(\d[\d.,]{2,})', line)
            for fn in found_nums:
                digits = re.sub(r'[^\d]', '', fn)
                if digits and len(digits) >= 3:
                    nominal_candidates.append(int(digits))

    if not nominal_candidates:
        all_nums = re.findall(r'\b\d{1,3}[.,]\d{3}\b', cleaned_text)
        for num in all_nums:
            digits = re.sub(r'[^\d]', '', num)
            if digits:
                nominal_candidates.append(int(digits))

    if not nominal_candidates:
        fallback_nums = re.findall(r'\d{3,}', cleaned_text)
        for fn in fallback_nums:
            nominal_candidates.append(int(fn))

    return int(nominal_candidates[-1]) if nominal_candidates else 0


@app.get("/", response_class=HTMLResponse)
async def read_index():
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return "<h1>File index.html tidak ditemukan!</h1>"


@app.get("/api/transactions")
def get_transactions():
    df = get_excel_data()
    records = df.to_dict(orient="records")
    for i, rec in enumerate(records):
        rec["_row_index"] = i
    return records


@app.get("/api/summary")
async def get_summary():
    df = get_excel_data()
    pemasukan = df[df["Kategori"] == "Pemasukan"]["Jumlah"].sum()
    pengeluaran = df[df["Kategori"] == "Pengeluaran"]["Jumlah"].sum()
    return {
        "pemasukan": int(pemasukan),
        "pengeluaran": int(pengeluaran),
        "saldo": int(pemasukan - pengeluaran)
    }


@app.get("/api/download-excel")
def download_excel():
    df = get_excel_data()
    save_excel_data(df)
    if os.path.exists(EXCEL_FILE):
        return FileResponse(
            path=EXCEL_FILE,
            filename="rekap_belanja.xlsx",
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    raise HTTPException(status_code=404, detail="File Excel belum tersedia.")


@app.post("/api/add-transaction")
def add_transaction(tx: ManualTransaction):
    try:
        jumlah_bersih = int(tx.jumlah)
        if jumlah_bersih <= 0:
            raise HTTPException(status_code=400, detail="Nominal transaksi harus lebih dari 0.")

        tanggal_bersih = tx.tanggal.strip() or "24 Nov 2026"
        ket_bersih = tx.keterangan.strip() or "Transaksi Manual"
        kat_bersih = tx.kategori.strip() if tx.kategori in ["Pemasukan", "Pengeluaran"] else "Pengeluaran"

        df = get_excel_data()
        sudah_ada = (
            (df["Tanggal"].str.lower() == tanggal_bersih.lower())
            & (df["Keterangan"].str.lower() == ket_bersih.lower())
            & (df["Kategori"] == kat_bersih)
            & (df["Jumlah"] == jumlah_bersih)
        ).any()

        records = df.to_dict(orient="records")
        for i, rec in enumerate(records):
            rec["_row_index"] = i

        if sudah_ada:
            return {
                "status": "success",
                "duplicate": True,
                "message": "Transaksi yang sama sudah ada dan sudah tersimpan sebelumnya!",
                "all_transactions": records
            }

        new_row = {
            "Tanggal": tanggal_bersih,
            "Keterangan": ket_bersih,
            "Kategori": kat_bersih,
            "Jumlah": jumlah_bersih,
            "Sumber": "Input Manual"
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df_clean = save_excel_data(df)
        out_records = df_clean.to_dict(orient="records")
        for i, rec in enumerate(out_records):
            rec["_row_index"] = i

        return {
            "status": "success",
            "duplicate": False,
            "message": "Transaksi manual baru berhasil disimpan.",
            "all_transactions": out_records
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/update-transaction")
def update_transaction(tx: UpdateTransaction):
    try:
        df = get_excel_data()
        if tx.index < 0 or tx.index >= len(df):
            raise HTTPException(status_code=404, detail="Data transaksi tidak ditemukan.")

        jumlah_bersih = int(tx.jumlah)
        if jumlah_bersih <= 0:
            raise HTTPException(status_code=400, detail="Nominal transaksi harus lebih dari 0.")

        df.at[tx.index, "Tanggal"] = tx.tanggal.strip() or df.at[tx.index, "Tanggal"]
        df.at[tx.index, "Keterangan"] = tx.keterangan.strip() or df.at[tx.index, "Keterangan"]
        df.at[tx.index, "Kategori"] = tx.kategori.strip() if tx.kategori in ["Pemasukan", "Pengeluaran"] else "Pengeluaran"
        df.at[tx.index, "Jumlah"] = jumlah_bersih

        df_clean = save_excel_data(df)
        out_records = df_clean.to_dict(orient="records")
        for i, rec in enumerate(out_records):
            rec["_row_index"] = i

        return {
            "status": "success",
            "message": "Transaksi berhasil diperbarui.",
            "all_transactions": out_records
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/delete-transaction")
def delete_transaction(req: DeleteTransaction):
    try:
        df = get_excel_data()
        if req.index < 0 or req.index >= len(df):
            raise HTTPException(status_code=404, detail="Data transaksi tidak ditemukan.")

        df = df.drop(index=req.index).reset_index(drop=True)
        df_clean = save_excel_data(df)
        out_records = df_clean.to_dict(orient="records")
        for i, rec in enumerate(out_records):
            rec["_row_index"] = i

        return {
            "status": "success",
            "message": "Transaksi berhasil dihapus.",
            "all_transactions": out_records
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/scan-receipt")
async def scan_receipt(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="File kosong.")

        file_hash = hashlib.sha256(contents).hexdigest()
        already_scanned = file_hash in load_scanned_hashes()

        file_bytes = np.asarray(bytearray(contents), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="File yang diupload bukan gambar yang valid.")

        _, camscanner_img = camscanner_stage(img)
        cleaned_text = ocr_extraction_stage(camscanner_img)
        lines = [line.strip() for line in cleaned_text.splitlines() if line.strip()]

        _, buffer = cv2.imencode(".png", camscanner_img)
        camscanner_b64 = base64.b64encode(buffer).decode("utf-8")

        date_match = re.search(
            r'\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|Mei|Jun|Jul|Agu|Sep|Okt|Nov|Des)[a-z]*\s+\d{2,4})\b',
            cleaned_text,
            re.IGNORECASE
        )
        tanggal = date_match.group(0) if date_match else "24 Nov 2026"

        clean_total = extract_total_amount(cleaned_text, lines)
        formatted_total = f"Rp {clean_total:,}".replace(",", ".")

        df = get_excel_data()
        nama_file = os.path.basename(file.filename or "Struk")
        ket_struk = f"Scan Struk - {nama_file}"

        sama_di_tabel = (
            (df["Tanggal"].str.lower() == tanggal.lower())
            & (df["Jumlah"] == clean_total)
            & (df["Kategori"] == "Pengeluaran")
            & (df["Sumber"] == "Scan Struk OCR")
        ).any()

        existing_records = df.to_dict(orient="records")
        for i, rec in enumerate(existing_records):
            rec["_row_index"] = i

        if already_scanned or sama_di_tabel:
            save_scanned_hash(file_hash)
            return {
                "status": "success",
                "duplicate": True,
                "message": "Struk ini sudah ada dan sudah tersimpan sebelumnya (tidak ditambah lagi).",
                "tanggal": tanggal,
                "total": formatted_total,
                "jumlah_angka": clean_total,
                "camscanner_image": f"data:image/png;base64,{camscanner_b64}",
                "raw_text": cleaned_text,
                "all_transactions": existing_records
            }

        new_row = {
            "Tanggal": tanggal,
            "Keterangan": ket_struk,
            "Kategori": "Pengeluaran",
            "Jumlah": clean_total,
            "Sumber": "Scan Struk OCR"
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df_clean = save_excel_data(df)
        save_scanned_hash(file_hash)

        out_records = df_clean.to_dict(orient="records")
        for i, rec in enumerate(out_records):
            rec["_row_index"] = i

        return {
            "status": "success",
            "duplicate": False,
            "message": "Struk berhasil diekstrak dan tersimpan ke rekap keuangan.",
            "tanggal": tanggal,
            "total": formatted_total,
            "jumlah_angka": clean_total,
            "camscanner_image": f"data:image/png;base64,{camscanner_b64}",
            "raw_text": cleaned_text,
            "all_transactions": out_records
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error OCR/Sistem: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)