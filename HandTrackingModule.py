import cv2
import mediapipe as mp
import time




class handDetector():  #creates a new class.
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):  # gives the required parameter for hand in mpHands line..
        self.mode = mode   # assigning the variable or something.
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        # so the bottom three lines are arranged inside the above code which is diff from handtrackmin file .

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            model_complexity=1,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )  # use ctrl+ right click to get parameters.
        self.mpDraw = mp.solutions.drawing_utils
        self.tipIds = [4,8,12,16,20]
    def findHands(self,img,draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        # print(results.multi_hand_landmarks)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms,
                                               self.mpHands.HAND_CONNECTIONS)
        return  img

    def findPosition(self , img , handNo=0 , draw= True):

        self.lmList = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            for id, lm in enumerate(myHand.landmark):
                h, w, c = img.shape
                cx, cy =int(lm.x*w), int(lm.y*h)
                #print(id, cx, cy)
                self.lmList.append([id,cx,cy])
                if draw:
                    cv2.circle(img, (cx, cy), 7, (255,0,255), cv2.FILLED)

        return self.lmList

    def fingerUp(self):
        fingers = []

        #Thumb
        if self.lmList[self.tipIds[0]][1]< self.lmList[self.tipIds [0] -1] [1]:
            fingers.append(1)
        else:
            fingers.append(0)

        #4 Fingers
        for id in range(1, 5):
            if self.lmList[self.tipIds[id]][2]<self.lmList[self.tipIds[id]-2][2]:
                fingers.append(1)
            else:
                fingers.append(0)
        return fingers





def main():
    pTime = 0
    cTime = 0
    cap = cv2.VideoCapture(0)
    detector = handDetector()
    while True:
        success, img = cap.read()
        img = detector.findHands(img)  # we are using method within our class here.
        lmList = detector.findPosition(img)
        if len(lmList) !=0:
            print(lmList[4])

        cTime = time.time()  # gives the current  time
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3,
                    (255, 0, 255), 3)  # it prints the time/fps pointed in the corner.

        cv2.imshow("Image", img)
        cv2.waitKey(1)




if __name__ == "__main__":
    main()
    #whatever we write in the main part will be like a dummy code to show what this module do in short.
