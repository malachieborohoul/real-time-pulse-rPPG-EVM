import cv2 as cv
import matplotlib.pyplot as plt

import numpy as np

cap= cv.VideoCapture()
while True:
    ok,frame=cap.read()
    
