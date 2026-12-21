# PM2.5 + Hotspot: เพชรบูรณ์และจังหวัดรอบข้าง

**🌐 เว็บไซต์: https://pm25-map.vercel.app/** (อัปเดตอัตโนมัติทุก 6 ชั่วโมง)

ระบบเก็บข้อมูลฝุ่น PM2.5 สภาพอากาศ และจุดความร้อนจากดาวเทียมแบบอัตโนมัติ ใช้พยากรณ์ค่า PM2.5 ของวันถัดไป และใช้ตอบคำถามว่า **"ข้อมูลจุดความร้อน (ไฟป่า/การเผา) ช่วยให้ทายฝุ่นได้แม่นขึ้นจริงไหม"**

*An automated pipeline that collects PM2.5, weather and satellite fire hotspots for 6 provinces in lower-northern Thailand, forecasts next-day PM2.5, and tests whether hotspot data improves the forecast.*

ครอบคลุม 6 จังหวัด: เพชรบูรณ์ พิษณุโลก พิจิตร เลย ชัยภูมิ นครสวรรค์ · ข้อมูลตั้งแต่ ม.ค. 2023 ถึงปัจจุบัน

## สถาปัตยกรรม

```mermaid
flowchart LR
    A[Open-Meteo<br/>PM2.5 / PM10<br/>CAMS model] --> C
    B[Open-Meteo<br/>อุณหภูมิ ความชื้น ลม ฝน] --> C
    F[NASA FIRMS<br/>VIIRS hotspots] --> C
    C[(SQLite<br/>pm25.db)] --> D[build_features.py<br/>ตารางรายวัน]
    D --> E[train_model.py<br/>เทียบ 5 โมเดล]
    D --> G[Streamlit app<br/>แผนที่ + พยากรณ์]
    E --> G
    H[GitHub Actions<br/>ทุก 6 ชม.] -.รัน.-> C
```

1. **เก็บข้อมูล** (`collect_airweather.py`, `collect_hotspots.py`) ดึงข้อมูลรายชั่วโมงและจุดความร้อนลง SQLite มีระบบลองใหม่เมื่อ API ล่ม และเก็บ API key ไว้ใน GitHub Secrets
2. **สร้าง features** (`build_features.py`) รวมเป็น 1 แถวต่อจังหวัดต่อวัน
   - ฝุ่นย้อนหลัง: วันนี้, 1–2 วันก่อน, ค่าเฉลี่ย 3 และ 7 วัน
   - ลมแยกเป็นแกน u/v เพราะทิศลมเป็นมุมที่วนรอบ (359° อยู่ใกล้ 1°)
   - จำนวนจุดความร้อนในรัศมี 50/100/200 กม. (สูตร haversine)
   - ฤดูกาลเข้ารหัสด้วย sin/cos ของวันในปี
   - **target** = ค่า PM2.5 เฉลี่ยของวันถัดไป
3. **ฝึกและประเมินโมเดล** (`train_model.py`, `ablation.py`)
4. **แสดงผล** มี 2 แบบ
   - `web/` เว็บ static สำหรับผู้ใช้ทั่วไป (Leaflet + Chart.js) อ่าน `web/data.json` ที่ `export_web.py` สร้าง จึงไม่ต้องมีเซิร์ฟเวอร์ deploy บน Vercel ได้ (ตั้ง Root Directory = `web`)
   - `app.py` แดชบอร์ด Streamlit สำหรับวิเคราะห์ เช่น เปรียบเทียบโมเดลและกราฟรายเดือน
5. **อัตโนมัติ** (`.github/workflows/update-data.yml`) รันขั้น 1–2 ทุก 6 ชม. แล้ว commit CSV กลับเข้า repo ไฟล์ SQLite (~48 MB) ใหญ่เกินจะใส่ git จึงเก็บไว้ใน Actions cache

## ผลลัพธ์

แบ่งข้อมูลตามเวลา (ไม่สุ่มสลับ): ฝึกด้วยปี 2023–2025 ทดสอบกับปี 2026 · หน่วย µg/m³ · ประเมินเมื่อ 21 ธ.ค. 2026 ด้วย 6 จังหวัด · workflow ฝึกโมเดลใหม่ทุกรอบ ค่าล่าสุดดูได้ที่หน้าเว็บ

| โมเดล | MAE ทั้งปี | R² | MAE ฤดูเผา (ม.ค.–เม.ย.) |
|---|---|---|---|
| ใช้ค่าวันนี้เป็นคำตอบ (baseline) | 4.10 | 0.78 | 5.59 |
| ค่าเฉลี่ยรายเดือน | 5.16 | 0.65 | 7.45 |
| **Ridge (linear)** | **3.73** | **0.82** | **5.09** |
| Gradient boosting ไม่มี hotspot | 3.92 | 0.80 | 5.56 |
| Gradient boosting มี hotspot | 3.86 | 0.81 | 5.40 |

### สิ่งที่พบ
- **Ridge ดีที่สุด** ลด MAE จาก baseline ได้ ~9% และชนะ gradient boosting ซึ่งซับซ้อนกว่า
- **จุดความร้อนแทบไม่ช่วย** `ablation.py` ทดสอบแบบ rolling-origin (ทดสอบทีละปี ฝึกด้วยปีก่อนหน้าเท่านั้น) พบว่าการเพิ่มข้อมูลจุดความร้อนลด MAE เฉลี่ยเพียง ~0.1% และในปี 2025 ทำให้แย่ลงด้วยซ้ำ
- ตัวแปรที่สำคัญที่สุดคือ **ค่าฝุ่นของวันนี้** ฝุ่นพรุ่งนี้จึงขึ้นอยู่กับฝุ่นวันนี้เป็นหลัก

## ข้อจำกัด
- **ค่า PM2.5 มาจากโมเดลบรรยากาศ CAMS ไม่ได้มาจากสถานีวัดจริง** และมีความละเอียดหยาบ งานนี้จึงเป็นการพยากรณ์ค่าของโมเดลอีกตัว ถ้าเปลี่ยนไปใช้ข้อมูลสถานีของกรมควบคุมมลพิษจะน่าเชื่อถือขึ้น
- จุดความร้อนใช้ดาวเทียม Suomi NPP ดวงเดียว ถ้าดาวเทียมขัดข้อง ระบบจะเห็นเป็น "ไม่มีไฟ"
- การที่ฝุ่นกับจุดไฟสูงพร้อมกันตามฤดู ไม่ได้พิสูจน์ว่าไฟเป็นสาเหตุของฝุ่น

## เพิ่มจังหวัด
1. เพิ่มพิกัดใน `LOCATIONS` (`common.py`) และชื่อไทยใน `THAI` (`export_web.py`, `app.py`)
2. เพิ่มขอบเขตจังหวัดใน `web/provinces.geojson`
3. Actions → Update data → Run workflow → ใส่ key ของจังหวัดใหม่ในช่อง `backfill_only` (เช่น `phichit`) เพื่อดึงข้อมูลย้อนหลังตั้งแต่ปี 2023 แล้วระบบจะฝึกโมเดลใหม่ให้เอง

## บันทึกการแก้ปัญหา
**ธ.ค. 2026:** workflow รันสำเร็จทุกรอบแต่ข้อมูลค้างที่ 2 พ.ย. สาเหตุคือ `build_features.py` ตัดตารางที่ "วันสุดท้ายที่**เจอ**จุดไฟ" พอหมดฤดูเผาและ FIRMS ไม่พบจุดไฟเลย ข้อมูลฝุ่นทุกวันหลังจากนั้นจึงถูกตัดทิ้ง แก้โดยเพิ่มตาราง `hotspot_coverage` บันทึกว่าวันไหน "**ถาม**ข้อมูลสำเร็จแล้ว" เพื่อแยก "ไม่มีไฟ" ออกจาก "ยังไม่มีข้อมูล" ([PR #1](https://github.com/jimmysxvii/pm25-map/pull/1))

## วิธีรัน

```bash
pip install -r requirements.txt

# ดูหน้าเว็บด้วยข้อมูลใน repo
python -m streamlit run app.py

# ดึงข้อมูลใหม่ทั้งหมด (ต้องมี FIRMS MAP_KEY ฟรีจาก NASA)
export FIRMS_MAP_KEY=...        # PowerShell: $env:FIRMS_MAP_KEY="..."
python collect_airweather.py --start 2023-01-01
python collect_hotspots.py --start 2023-01-01
python build_features.py
python export_hotspots.py
python train_model.py
python ablation.py              # ทดสอบว่าจุดความร้อนช่วยไหม
python export_web.py            # สร้างข้อมูลให้หน้าเว็บ แล้วเปิด: cd web && python -m http.server
python check_data.py            # ตรวจความครบถ้วนของข้อมูล
```

## โครงสร้างไฟล์

| ไฟล์ | หน้าที่ |
|---|---|
| `common.py` | พิกัดจังหวัด, schema ฐานข้อมูล, HTTP retry |
| `collect_airweather.py` | ดึง PM2.5 และสภาพอากาศ |
| `collect_hotspots.py` | ดึงจุดความร้อนจาก NASA FIRMS และบันทึกวันที่ดึงสำเร็จ |
| `build_features.py` | สร้างตาราง features รายวัน |
| `train_model.py` | ฝึกและเปรียบเทียบโมเดล |
| `ablation.py` | ทดสอบผลของข้อมูลจุดความร้อน |
| `export_hotspots.py` | ส่งออกจุดความร้อนเป็น CSV ขนาดเล็กให้หน้าเว็บ |
| `export_web.py` | สร้าง `web/data.json` (ค่าล่าสุด, พยากรณ์, 30 วันย้อนหลัง, จุดไฟ 7 วัน) |
| `web/index.html` | หน้าเว็บ static |
| `check_data.py` | รายงานความครบถ้วนของข้อมูล |
| `app.py` | หน้าเว็บ Streamlit |

## แหล่งข้อมูล
- [Open-Meteo](https://open-meteo.com/) Air Quality API (CAMS) และ Historical Weather API
- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) VIIRS S-NPP (NRT และ Standard Processing)
