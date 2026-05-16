"""
Detects red objects in an underwater image and draws bounding circles around them.
Usage: python3 detect_red_objects.py <image_path>
"""

#imports
import sys
import cv2
import numpy as np

#load image
image = cv2.imread(sys.argv[1])
if image is None:
    print(f"Could not load image: {sys.argv[1]}")
    sys.exit(1)

#plan: 
#denoise the image, isolate red pixels, clean up the mask, then draw
#a circle around anything big enough to actually be an object


#blur before thresholding so noise and water particles don't fragment the mask
blurred = cv2.GaussianBlur(image, (7, 7), 0)

#HSV keeps hue independent of brightness, making the threshold consistent
#across uneven underwater lighting like shadows and depth variation
hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

#red wraps around both ends of the OpenCV hue wheel, so we need two ranges
mask = cv2.bitwise_or(
    cv2.inRange(hsv, np.array([0,   50, 40]), np.array([10,  255, 255])),
    cv2.inRange(hsv, np.array([170, 50, 40]), np.array([180, 255, 255])),
)

#open removes small noise blobs; close fills holes inside detected regions
small_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  small_k, iterations=1)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small_k, iterations=2)

#dilate to recover edges; water's blue cast desaturates the outer pixels of
#red objects so they drop below the threshold
large_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
mask = cv2.dilate(mask, large_k, iterations=2)

output = image.copy()
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

count = 0
for contour in contours:
    if cv2.contourArea(contour) < 300:  #skip leftover noise blobs
        continue
    (cx, cy), radius = cv2.minEnclosingCircle(contour)
    cv2.circle(output, (int(cx), int(cy)), int(radius), (0, 255, 0), 2)
    cv2.circle(output, (int(cx), int(cy)), 4, (0, 255, 0), -1)
    count += 1

cv2.putText(output, f"Detections: {count}", (10, 30), 0, 0.9, (255, 255, 255), 2)

cv2.imwrite("detection_output.png", output)
print(f"Detected {count} red object(s). Saved detection_output.png")