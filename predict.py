from ultralytics import YOLO

# โหลดโมเดลที่เทรนแล้ว (ใช้ 'best.pt' จะดีที่สุด)
model = YOLO('best.pt')

# ทำนายผลบนรูปภาพหรือโฟลเดอร์รูปภาพใหม่
# ตัวอย่าง: ทำนายบนรูปภาพเดียว
results = model.predict(source='3.jpg', conf=0.25, save=True)
