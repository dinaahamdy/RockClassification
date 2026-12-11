import cv2
import os

base_dir = "C:\\ML project\\rock_classification\\new_data(histo)"

clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))

for subset in ["train", "test"]:
    subset_path = os.path.join(base_dir, subset)
    for class_name in os.listdir(subset_path):
        class_path = os.path.join(subset_path, class_name)
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

            l, a, b = cv2.split(lab)

            l_eq = clahe.apply(l)

            lab_eq = cv2.merge((l_eq, a, b))

            
            final = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

            cv2.imwrite(img_path, final)

print("done")
