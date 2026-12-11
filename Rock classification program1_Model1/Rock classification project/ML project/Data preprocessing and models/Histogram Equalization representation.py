import cv2
import numpy as np
import matplotlib.pyplot as plt


img = cv2.imread("C:\\ML project\\Rock data\\train\\igneous rocks\\andesite rock 7.jpg")

lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
l, a, b = cv2.split(lab)

clahe = cv2.createCLAHE(clipLimit=5, tileGridSize=(8,8))
l_eq = clahe.apply(l)

lab_eq = cv2.merge((l_eq, a, b))
final = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

#   representation   -------------------------------------------------------

hist_orig, bins = np.histogram(l.flatten(), 256, [0,256])
hist_eq, bins_eq = np.histogram(l_eq.flatten(), 256, [0,256])
cum_hist_orig = np.cumsum(hist_orig)
cum_hist_eq = np.cumsum(hist_eq)

plt.figure(figsize=(10,10))

plt.subplot(3,2,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(3,2,2)
plt.imshow(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
plt.title('After CLAHE (Color Preserved)')
plt.axis('off')


plt.subplot(3,2,3)
plt.hist(l.ravel(), 256, [0,256], color="#007AAA")
plt.title('Original L Histogram')

plt.subplot(3,2,4)
plt.hist(l_eq.ravel(), 256, [0,256], color="#007AAA")
plt.title('Enhanced L Histogram')

plt.subplot(3,2,5)
plt.plot(cum_hist_orig, color="#007AAA")
plt.title('Original L Cumulative Histogram')

plt.subplot(3,2,6)
plt.plot(cum_hist_eq, color="#007AAA")
plt.title('Enhanced L Cumulative Histogram')

plt.tight_layout()
plt.show()

