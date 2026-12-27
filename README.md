# Egg Candling AI — تصنيف بيض الدجاج بالضوء باستخدام YOLO11-cls

مشروع رؤية حاسوبية متكامل لفحص بيض الدجاج بالضوء (**Egg Candling**) وتصنيفه باستخدام **Ultralytics YOLO11-cls** (مع دعم **YOLOv8-cls**)، مصمم لتجهيز الكود محلياً ثم تشغيل التحميل والتدريب بسهولة على **Google Colab** مع تصدير اختياري إلى **TFLite** لتطبيقات الموبايل.

---

## هيكلية المشروع

```text
egg-candling-ai/
├── .env.example                 # قالب متغيرات البيئة (بدون كتابة التوكن الحقيقي)
├── .gitignore                   # يمنع رفع .env والبيانات والأوزان الكبيرة إلى GitHub
├── README.md                    # دليل الاستخدام والتشغيل
├── requirements.txt             # المكتبات المطلوبة
├── colab_train.ipynb            # Notebook جاهز للتشغيل المباشر على Google Colab
├── configs/
│   └── class_mapping.yaml       # خريطة توحيد الفئات (مرنة وتدعم إضافة عمر الجنين لاحقاً)
└── scripts/
    ├── __init__.py
    ├── download_datasets.py     # تحميل بيانات Egg Candling من Kaggle و Roboflow بأمان
    ├── prepare_data.py          # فحص الصور، قص بيض Roboflow (YOLO Detection)، توحيد الفئات، إزالة التكرار، والتقسيم 80/20
    ├── train.py                 # تدريب yolo11n-cls.pt وحفظ best.pt + تصدير TFLite
    └── predict.py               # اختبار المودل على صورة واحدة وطباعة الفئة ونسبة الثقة
```

---

## 1. الإعداد الأمني لمفاتيح API (`KAGGLE_API_TOKEN` و `ROBOFLOW_API_KEY`)

يستخدم المشروع متغيرات البيئة التالية بدون كتابة أي مفتاح داخل الكود:
- `KAGGLE_API_TOKEN` (نظام Kaggle الجديد الذي يبدأ بـ `KGAT_...`) أو ملف `~/.kaggle/access_token`.
- `ROBOFLOW_API_KEY` لتحميل مجموعة بيانات Roboflow (`egg-candling/egg-candling-fpmer` الإصدار 1 بصيغة `yolov11`).

> **تنبيه أمني:** لا تكتب المفاتيح داخل أي ملف كود أبداً، ولا ترفع ملف `.env` إلى GitHub (ملف `.env` مستبعد تلقائياً في `.gitignore`).

### للتشغيل المحلي:
اختر إحدى الطرق التالية:

**الطريقة أ (ملف `.env`):**
```bash
cp .env.example .env
# ثم افتح .env وضع المفاتيح الخاصة بك:
# KAGGLE_API_TOKEN=KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
# ROBOFLOW_API_KEY=xxxxxxxxxxxxxxxxxxxx
```

**الطريقة ب (متغيرات بيئة مباشرة):**
```bash
export KAGGLE_API_TOKEN="KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
export ROBOFLOW_API_KEY="xxxxxxxxxxxxxxxxxxxx"
```

**الطريقة ج (ملف التوكن القياسي لـ Kaggle):**
```bash
mkdir -p ~/.kaggle
printf "%s" "KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" > ~/.kaggle/access_token
chmod 600 ~/.kaggle/access_token
```

### للتشغيل على Google Colab:
1. افتح أيقونة المفاتيح (**Secrets** 🔑) في الشريط الجانبي لـ Colab.
2. أضف السرّين `KAGGLE_API_TOKEN` و `ROBOFLOW_API_KEY` وفعّل خيار **Notebook access**.
3. إذا لم تضفهما في Secrets، سيطلب منك `colab_train.ipynb` إدخالهما بشكل مخفي عبر `getpass`.

---

## 2. التشغيل على Google Colab (الطريقة الموصى بها للتدريب)

1. ارفع المشروع إلى GitHub (بشكل آمن بدون `.env`) أو إلى مجلد `egg-candling-ai` في Google Drive.
2. افتح الملف [`colab_train.ipynb`](./colab_train.ipynb) داخل Google Colab.
3. فعّل الـ GPU من القائمة: `Runtime` ➔ `Change runtime type` ➔ `T4 GPU`.
4. نفّذ الخلايا بالترتيب:
   - تثبيت المكتبات (`requirements.txt` + `kaggle` + `kagglehub`).
   - قراءة `KAGGLE_API_TOKEN` بشكل آمن.
   - تشغيل `scripts/download_datasets.py`.
   - تشغيل `scripts/prepare_data.py` وتجهيز `dataset_unified/`.
   - تشغيل `scripts/train.py` مع تصدير `TFLite`.
   - نسخ `best.pt` وملفات `.tflite` ونتائج التدريب تلقائياً إلى **Google Drive**.

---

## 3. التشغيل المحلي خطوة بخطوة

### تثبيت البيئة والمكتبات
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### الخطوة 1: البحث وتحميل البيانات من Kaggle و Roboflow
```bash
# معاينة المجموعات المرشحة بدون تحميل (Dry Run):
python scripts/download_datasets.py --dry-run

# تحميل أفضل 5 مجموعات من Kaggle + مجموعة Roboflow (egg-candling/egg-candling-fpmer v1):
python scripts/download_datasets.py --max-datasets 5 --max-size-mb 1500

# تحميل مجموعة Roboflow فقط:
python scripts/download_datasets.py --skip-kaggle

# تحميل مجموعات Kaggle فقط:
python scripts/download_datasets.py --skip-roboflow
```

### الخطوة 2: تنظيف البيانات، قص بيض Roboflow، توحيد الفئات والتقسيم
```bash
python scripts/prepare_data.py \
  --input-dir data/raw \
  --output-dir dataset_unified \
  --train-ratio 0.8 \
  --dedup-mode both \
  --crop-padding 0.05
```
يقوم السكربت بما يلي:
- يكتشف تلقائياً مجموعات **YOLO Detection** (مثل Roboflow عبر `data.yaml`) ويقرأ ملفات التسمية `.txt` لقص (Crop) كل بيضة حسب إحداثيات الـ Bounding Box وحفظها في فئتها الموحدة.
- يفحص كل صورة ويزيل الصور التالفة أو الفارغة أو صغيرة الأبعاد جداً.
- يوحّد أسماء الفئات من Kaggle و Roboflow إلى الفئات القياسية الثلاث: `infertile`، `alive`، `dead` عبر `configs/class_mapping.yaml`.
- يزيل الصور والقصاصات المكررة باستخدام `SHA-256` و `dHash`.
- يقسّم البيانات تلقائياً بنسبة **80% train** و **20% val** داخل `dataset_unified/` المتوافق مع YOLO Classification، مع حفظ تقرير مفصل في `dataset_unified/dataset_summary.json`.

### الخطوة 3: تدريب مودل YOLO11-cls (وتصدير TFLite اختيارياً)
```bash
# تدريب قياسي بـ yolo11n-cls.pt:
python scripts/train.py --model yolo11n-cls.pt --imgsz 224 --epochs 30 --patience 10

# تدريب مع التصدير إلى TFLite لتطبيقات الموبايل:
python scripts/train.py --model yolo11n-cls.pt --imgsz 224 --epochs 30 --patience 10 --export-tflite

# استخدام YOLOv8-cls بدلاً من YOLO11-cls:
python scripts/train.py --model yolov8n-cls.pt --imgsz 224 --epochs 30 --patience 10
```
يتم حفظ أفضل وزن في `weights/best.pt` (بالإضافة إلى مجلد التشغيل الكامل داخل `runs/classify/`).

### الخطوة 4: اختبار المودل على صورة واحدة
```bash
python scripts/predict.py path/to/egg_image.jpg --weights weights/best.pt

# أو للحصول على النتيجة بصيغة JSON:
python scripts/predict.py --image path/to/egg_image.jpg --weights weights/best.pt --json
```

---

## 4. التوسعة المستقبلية لفئات عمر الجنين (Embryo Age)

تم تصميم ملف [`configs/class_mapping.yaml`](./configs/class_mapping.yaml) بحيث يدعم مخططات متعددة (`schemas`).
- المخطط الافتراضي: `basic_3class` (`infertile`, `alive`, `dead`).
- مخطط جاهز للتفعيل مستقبلاً: `embryo_age` (`infertile`, `dead`, `alive_day_1_7`, `alive_day_8_14`, `alive_day_15_21`).

عند إضافة بيانات مصنّفة حسب أيام التحضين لاحقاً، يمكنك تفعيلها مباشرة عبر:
```bash
python scripts/prepare_data.py --schema embryo_age
```
أو إضافة فئات ومرادفات جديدة داخل `configs/class_mapping.yaml` دون الحاجة لتعديل كود Python.
