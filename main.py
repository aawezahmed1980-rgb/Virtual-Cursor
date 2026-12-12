
# main.py

import cv2
import time
import numpy as np
import pyautogui

from hand_tracker import HandTracker



screen_w, screen_h = pyautogui.size()


frameR = 150
smoothening = 7
click_threshold = 30
click_cooldown = 0.4

plocX, plocY = 0, 0
clocX, clocY = 0, 0

pTime = 0
last_click_time = 0
click_armed = True
cursor_initialized = False


cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam.")


detector = HandTracker(maxHands=1, detectionCon=0.75)


try:

    while True:

        success, img = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break


        img = cv2.flip(img, 1)

        hCam, wCam = img.shape[:2]

        # Detect hand
        img = detector.findHands(img)
        lmList = detector.findPosition(img, draw=False)

        if len(lmList) != 0:


            x1, y1 = lmList[8][1], lmList[8][2]

            fingers = detector.fingersUp(lmList)

            index_up = fingers[1]
            middle_up = fingers[2]


            if index_up and not middle_up:

                x3 = np.interp(
                    x1,
                    (frameR, wCam - frameR),
                    (0, screen_w - 1)
                )

                y3 = np.interp(
                    y1,
                    (frameR, hCam - frameR),
                    (0, screen_h - 1)
                )


                if not cursor_initialized:
                    plocX, plocY = x3, y3
                    cursor_initialized = True


                clocX = plocX + (x3 - plocX) / smoothening
                clocY = plocY + (y3 - plocY) / smoothening

                mouseX = screen_w - 1 - clocX
                mouseY = clocY

                mouseX = int(np.clip(mouseX, 0, screen_w - 1))
                mouseY = int(np.clip(mouseY, 0, screen_h - 1))

                pyautogui.moveTo(mouseX, mouseY)

                plocX, plocY = clocX, clocY

                cv2.circle(
                    img,
                    (x1, y1),
                    10,
                    (255, 0, 255),
                    cv2.FILLED
                )

                click_armed = True


            elif index_up and middle_up:

                length, p1, p2 = detector.findDistance(
                    8, 12, lmList
                )

                cv2.line(img, p1, p2, (255, 0, 0), 2)

                current_time = time.time()

                if (
                    length < click_threshold
                    and click_armed
                    and current_time - last_click_time >= click_cooldown
                ):

                    pyautogui.click()

                    last_click_time = current_time
                    click_armed = False

                    cx = (p1[0] + p2[0]) // 2
                    cy = (p1[1] + p2[1]) // 2

                    cv2.circle(
                        img,
                        (cx, cy),
                        10,
                        (0, 255, 0),
                        cv2.FILLED
                    )


                elif length > click_threshold + 12:
                    click_armed = True

            else:
                click_armed = True


        cv2.rectangle(
            img,
            (frameR, frameR),
            (wCam - frameR, hCam - frameR),
            (255, 0, 255),
            2
        )

        # Calculate FPS
        cTime = time.time()

        fps = 1 / (cTime - pTime) if pTime != 0 else 0

        pTime = cTime

        cv2.putText(
            img,
            f"FPS: {int(fps)}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )


        cv2.imshow("Virtual Cursor", img)


        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    detector.close()
    cv2.destroyAllWindows()

    print("Virtual Cursor closed.")
