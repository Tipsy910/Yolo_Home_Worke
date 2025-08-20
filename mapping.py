import os
from PIL import Image

# กำหนด mapping จากชื่อคลาสใน OID ไปยัง class_id ที่คุณต้องการใน YOLO
# ตรวจสอบให้แน่ใจว่า 'Balloon' ตรงกับที่คุณใช้ในไฟล์ Label และ '0' ตรงกับใน dataser_custom.yaml
class_name_to_id = {
    'Bee': 81  
}

# กำหนดพาธของโฟลเดอร์หลักของ Dataset
base_dataset_path = r'C:\Users\safe\Desktop\Yolo\OID\Dataset'

# โฟลเดอร์ย่อยสำหรับ Train และ Validation
train_image_path = os.path.join(base_dataset_path, 'train', 'Bee', 'images')
train_label_path = os.path.join(base_dataset_path, 'train', 'Bee', 'labels')

val_image_path = os.path.join(base_dataset_path, 'validation', 'Bee', 'images')
val_label_path = os.path.join(base_dataset_path, 'validation', 'Bee', 'labels')

def convert_coordinates(size, box):
    """
    แปลงพิกัด bounding box จาก (xmin, ymin, xmax, ymax) absolute pixels
    เป็น (x_center, y_center, width, height) normalized (0-1)
    """
    dw = 1. / size[0]  # size[0] คือ width ของภาพ
    dh = 1. / size[1]  # size[1] คือ height ของภาพ
    
    xmin, ymin, xmax, ymax = box

    x_center = (xmin + xmax) / 2.0 * dw
    y_center = (ymin + ymax) / 2.0 * dh
    width = (xmax - xmin) * dw
    height = (ymax - ymin) * dh
    
    return (x_center, y_center, width, height)

def process_dataset_split(image_folder, label_folder):
    """
    ประมวลผลไฟล์ label ทั้งหมดในโฟลเดอร์ที่กำหนด
    """
    print(f"Processing labels in: {label_folder}")
    
    for filename in os.listdir(label_folder):
        if filename.endswith('.txt'):
            label_filepath = os.path.join(label_folder, filename)
            
            # ชื่อไฟล์รูปภาพที่เกี่ยวข้อง (สมมติว่าเป็น .jpg หรือ .png)
            # เราต้องรู้ขนาดรูปภาพเพื่อ normalize พิกัด
            image_name_without_ext = os.path.splitext(filename)[0]
            
            # ลองหาไฟล์รูปภาพที่เป็น .jpg หรือ .png
            image_filepath = None
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']: # ลองนามสกุลภาพที่พบบ่อย
                temp_path = os.path.join(image_folder, image_name_without_ext + ext)
                if os.path.exists(temp_path):
                    image_filepath = temp_path
                    break
            
            if not image_filepath:
                print(f"Warning: Image file not found for {filename} in {image_folder}. Skipping.")
                continue

            try:
                # โหลดรูปภาพเพื่อดึงขนาด
                with Image.open(image_filepath) as img:
                    img_width, img_height = img.size
            except Exception as e:
                print(f"Error loading image {image_filepath}: {e}. Skipping label file {filename}.")
                continue

            yolo_lines = []
            try:
                with open(label_filepath, 'r') as f:
                    for line in f:
                        parts = line.strip().split(' ')
                        if len(parts) != 5: # ClassName xmin ymin xmax ymax
                            print(f"Warning: Malformed line in {filename}: {line.strip()}. Skipping.")
                            continue
                        
                        class_name = parts[0]
                        xmin, ymin, xmax, ymax = map(float, parts[1:])

                        if class_name in class_name_to_id:
                            class_id = class_name_to_id[class_name]
                            
                            # แปลงพิกัด
                            norm_x_center, norm_y_center, norm_width, norm_height = \
                                convert_coordinates((img_width, img_height), (xmin, ymin, xmax, ymax))
                            
                            # เพิ่มลงในลิสต์ที่จะเขียน
                            yolo_lines.append(f"{class_id} {norm_x_center} {norm_y_center} {norm_width} {norm_height}")
                        else:
                            print(f"Warning: Class '{class_name}' not found in mapping for {filename}. Skipping.")

            except Exception as e:
                print(f"Error reading label file {label_filepath}: {e}. Skipping.")
                continue

            # เขียนไฟล์ YOLO label ใหม่ (ทับไฟล์เดิม)
            if yolo_lines: # เขียนเฉพาะถ้ามีข้อมูลที่แปลงแล้ว
                try:
                    with open(label_filepath, 'w') as f:
                        f.write('\n'.join(yolo_lines))
                    # print(f"Converted and updated {filename}")
                except Exception as e:
                    print(f"Error writing to label file {label_filepath}: {e}.")
            else:
                print(f"Warning: No valid YOLO labels generated for {filename}. File might be empty.")
                # หากไม่มี label ให้ลบไฟล์ .txt หรือปล่อยว่างไว้ก็ได้ ขึ้นอยู่กับ YOLO เวอร์ชั่นนั้นๆ จะจัดการ

# รันการแปลงสำหรับชุด Train
process_dataset_split(train_image_path, train_label_path)

# รันการแปลงสำหรับชุด Validation
process_dataset_split(val_image_path, val_label_path)

print("\n--- All label files processed. You can now try training your YOLO model. ---")