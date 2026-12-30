import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("youlo11n.pt")

image = cv2.imread("parking.png")

parking_space = [
    np.array([[0, 50], [500, 50],
              [0,150], [500, 150]])
]

gray =cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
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

results = model(image)

cars = []

for result in results:
    for box in result.boxes:

        class_id = int(box.cls[0])

        if class_id in [2, 3, 5, 7]:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0]
            )

            center_car_x = (x1+x2) // 2
            center_car_y = (y1+y2) // 2

            cars.append((center_car_x, center_car_y))


# for contour in contours:
#     if cv2.contourArea(contour) < 1000:
#         continue

#     x, y, w, h = cv2.boundingRect(contour)

#     cv2.rectangle(
#         result,
#         (x,y),
#         (x + w, y + h),
#         (0, 255, 0),
#         2
#     )

cv2.imshow("Edges", edges)
cv2.imshow("Detected cars", result)

cv2.waitKey(0)
cv2.destroyAllWindows()