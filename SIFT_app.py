#!/usr/bin/env python3

from PyQt5 import QtCore, QtGui, QtWidgets
from python_qt_binding import loadUi

import cv2 as cv
import sys
import numpy as np

class My_App(QtWidgets.QMainWindow):
    def __init__(self):
        super(My_App, self).__init__()
        loadUi("./SIFT_app.ui", self)

        self._cam_id = 0
        self._cam_fps = 2
        self._is_cam_enabled = False
        self._is_template_loaded = False

        self.browse_button.clicked.connect(self.SLOT_browse_button)
        self.toggle_cam_button.clicked.connect(self.SLOT_toggle_camera)

        self._camera_device = cv.VideoCapture(self._cam_id)
        self._camera_device.set(3, 320)
        self._camera_device.set(4, 240)

        # Timer used to trigger the camera
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.SLOT_query_camera)
        self._timer.setInterval(1000 / self._cam_fps)
        
    def SLOT_browse_button(self):
        dlg = QtWidgets.QFileDialog()
        dlg.setFileMode(QtWidgets.QFileDialog.ExistingFile)
        if dlg.exec_():
            self.template_path = dlg.selectedFiles()[0]
        
        self.template = cv.imread(self.template_path)
        self.template = self.template[0:239, 0:319] #x1:x2, y1:y2
        self.pixmap_template = self.convert_cv_to_pixmap(self.template)
        
        #self.pixmap_template = QtGui.QPixmap(self.template_path)
        
        self.template_label.setPixmap(self.pixmap_template)
        print("Loaded template image file: " + self.template_path)

    # Source: stackoverflow.com/questions/34232632/
    def convert_cv_to_pixmap(self, cv_img):
        cv_img = cv.cvtColor(cv_img, cv.COLOR_BGR2RGB)
        height, width, channel = cv_img.shape
        bytesPerLine = channel * width
        q_img = QtGui.QImage(cv_img.data, width, height, 
                     bytesPerLine, QtGui.QImage.Format_RGB888)
        return QtGui.QPixmap.fromImage(q_img)

    def SLOT_query_camera(self):
        ret, self.query = self._camera_device.read()

        matches = self.sort_matches(self.find_matches(), 0.6)
        self.draw_homography(matches, 12)

        pixmap = self.convert_cv_to_pixmap(self.query)
        self.live_image_label.setPixmap(pixmap)

    def SLOT_toggle_camera(self):
        if self._is_cam_enabled:
            self._timer.stop()
            self._is_cam_enabled = False
            self.toggle_cam_button.setText("&Enable camera")
        else:
            self._timer.start()
            self._is_cam_enabled = True
            self.toggle_cam_button.setText("&Disable camera")

#Image Matching Functions

    def find_matches(self):
        #grayscale images
        gray_template = cv.cvtColor(self.template,cv.COLOR_BGR2GRAY)
        gray_query = cv.cvtColor(self.query,cv.COLOR_BGR2GRAY)

        #find keypoints
        sift = cv.SIFT_create()
        self.kp_template, desc_template = sift.detectAndCompute(gray_template,None)
        self.kp_query, desc_query = sift.detectAndCompute(gray_query, None)

        #draw keypoints
        #self.template=cv.drawKeypoints(gray_template,self.kp_template,self.template,flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        #self.pixmap_template = self.convert_cv_to_pixmap(self.template)
        #self.template_label.setPixmap(self.pixmap_template)
        #self.query=cv.drawKeypoints(gray_query,self.kp_query,self.query,flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        # Feature matching
        index_params = dict(algorithm=0, trees=5)
        search_params = dict()
        flann = cv.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(desc_query, desc_template, k=2)
        return matches

    def sort_matches(self, matches, threshold):
        #sort matches
        close_matches = []
        for x, y in matches: 
            if x.distance < threshold * y.distance: 
                close_matches.append(x)
                #print(close_matches)

        self.query_original = self.query
        self.query = cv.drawMatches(self.query, self.kp_query, self.template, self.kp_template, close_matches, self.template)   
        return close_matches

    def draw_homography(self, matches, numPoints):
        if len(matches) > numPoints:

            assert self.kp_query and self.kp_template, "Keypoints are empty"
            assert all(m.queryIdx < len(self.kp_query) for m in matches), "Invalid queryIdx in matches"            
            assert all(m.trainIdx < len(self.kp_template) for m in matches), "Invalid trainIdx in matches"

            train_pts = np.float32([self.kp_template[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            query_pts = np.float32([self.kp_query[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            matrix, mask = cv.findHomography(train_pts, query_pts, cv.RANSAC, 5.0)
            matches_mask = mask.ravel().tolist()   

            # Perspective transform
            h = 320
            w = 240
            pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
            dst = cv.perspectiveTransform(pts, matrix) 

            self.query = cv.polylines(self.query_original, [np.int32(dst)], True, (255, 0, 0), 3)
            #cv.imshow("Homography", homography)   

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    myApp = My_App()
    myApp.show()
    sys.exit(app.exec_())
