import cv2
import numpy as np

image = cv2.imread("parking.png")

gray =cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
black = cv2.cvtColor(image, cv2.COLOR_)
blurred = cv2.GaussianBlur(gray, (5,5),0)
edges = cv2.Canny(blurred, 50, 150)

kernel = np.ones((5,5), np.uint8)
edges = cv2.morphologyEx(
    edges,cv2.MORPH_CLOSE, kernel
)

contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image.copy()

for contour in contours:
    if cv2.contourArea(contour) < 1000:
        continue

    x, y, w, h = cv2.boundingRect(contour)

    cv2.rectangle(
        result,
        (x,y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

cv2.imshow("Edges", edges)
cv2.imshow("Detected cars", result)

cv2.waitKey(0)
cv2.destroyAllWindows()