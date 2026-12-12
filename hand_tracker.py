
# hand_tracker.py

import cv2
import mediapipe as mp
import math


class HandTracker:

    def __init__(self, mode=False, maxHands=1, detectionCon=0.75, trackCon=0.5):

        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands

        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )

        self.mpDraw = mp.solutions.drawing_utils
        self.results = None

    # Detect hands in the webcam frame
    def findHands(self, img, draw=True):

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:

            for handLms in self.results.multi_hand_landmarks:

                if draw:
                    self.mpDraw.draw_landmarks(
                        img,
                        handLms,
                        self.mpHands.HAND_CONNECTIONS
                    )

        return img

    # Get the position of all hand landmarks
    def findPosition(self, img, handNo=0, draw=True):

        lmList = []

        if self.results and self.results.multi_hand_landmarks:

            if handNo < len(self.results.multi_hand_landmarks):

                myHand = self.results.multi_hand_landmarks[handNo]

                ih, iw, _ = img.shape

                for id, lm in enumerate(myHand.landmark):

                    cx = int(lm.x * iw)
                    cy = int(lm.y * ih)

                    lmList.append([id, cx, cy])

                    if draw and id == 8:
                        cv2.circle(
                            img,
                            (cx, cy),
                            6,
                            (255, 0, 255),
                            cv2.FILLED
                        )

        return lmList

    # Check which fingers are raised
    def fingersUp(self, lmList):

        fingers = []

        if len(lmList) < 21:
            return [False, False, False, False, False]

        # Thumb
        fingers.append(lmList[4][1] < lmList[3][1])

        # Index finger
        fingers.append(lmList[8][2] < lmList[6][2])

        # Middle finger
        fingers.append(lmList[12][2] < lmList[10][2])

        # Ring finger
        fingers.append(lmList[16][2] < lmList[14][2])

        # Little finger
        fingers.append(lmList[20][2] < lmList[18][2])

        return fingers


    def findDistance(self, p1, p2, lmList):

        if len(lmList) <= max(p1, p2):
            return 0, (0, 0), (0, 0)

        x1, y1 = lmList[p1][1], lmList[p1][2]
        x2, y2 = lmList[p2][1], lmList[p2][2]

        length = math.hypot(x2 - x1, y2 - y1)

        return length, (x1, y1), (x2, y2)


    def close(self):
        self.hands.close()
