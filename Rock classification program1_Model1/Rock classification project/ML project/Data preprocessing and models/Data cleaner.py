import os
import shutil
from PIL import Image

# ======== إعداد المسارات ========
root_dir = r"C:\ML project\RAW equal data"
corrupt_dir = os.path.join(root_dir, "corrupted")
os.makedirs(corrupt_dir, exist_ok=True)

# ======== إعداد فحص الحجم ========
min_size_bytes = 512   # أي ملف أصغر من كده غالبًا فاسد
num_skipped = 0
num_checked = 0

# ======== دالة للتحقق من ترويسة JPEG ========
def has_jpeg_signature(fpath):
    try:
        with open(fpath, "rb") as f:
            header = f.read(16)
        return header.startswith(b"\xff\xd8")  # JPEG files start with 0xFFD8
    except Exception:
        return False

# ======== فحص كل الصور ========
for dirpath, dirnames, filenames in os.walk(root_dir):
    if os.path.abspath(dirpath) == os.path.abspath(corrupt_dir):
        continue

    for fname in filenames:
        fpath = os.path.join(dirpath, fname)
        ext = os.path.splitext(fname)[1].lower()

        # نتجاهل الملفات الغير صور
        if ext not in (".jpg", ".jpeg", ".png", ".gif"):
            continue

        num_checked += 1

        # فحص الحجم الصغير جدًا
        try:
            if os.path.getsize(fpath) < min_size_bytes:
                print(f"Small file (likely corrupt): {fpath}")
                shutil.move(fpath, os.path.join(corrupt_dir, fname))
                num_skipped += 1
                continue
        except OSError:
            print(f"Could not get size, moving: {fpath}")
            shutil.move(fpath, os.path.join(corrupt_dir, fname))
            num_skipped += 1
            continue

        # فحص JPEG الترويسة السريعة
        if ext in (".jpg", ".jpeg") and not has_jpeg_signature(fpath):
            print(f"No JPEG signature found: {fpath}")
            shutil.move(fpath, os.path.join(corrupt_dir, fname))
            num_skipped += 1
            continue

        # التحقق الكامل باستخدام PIL
        try:
            with Image.open(fpath) as img:
                img.verify()  # التحقق من بنية الصورة
            with Image.open(fpath) as img:
                img.load()   # قراءة البكسلات للتأكد من الصورة كاملة
        except Exception as e:
            print(f"Corrupted image detected (PIL failed): {fpath} => {e}")
            try:
                shutil.move(fpath, os.path.join(corrupt_dir, fname))
            except Exception:
                try:
                    os.remove(fpath)
                except Exception:
                    print(f"Failed to remove: {fpath}")
            num_skipped += 1
            continue

print(f"Checked {num_checked} files. Moved {num_skipped} corrupted/suspicious files to: {corrupt_dir}")




