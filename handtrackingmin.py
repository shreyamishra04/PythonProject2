import cv2
import mediapipe as mp
import time

cap=cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands=mpHands.Hands()   #use ctrl+ right click to get parameters.
mpDraw = mp.solutions.drawing_utils #draws the lines around the hands

pTime = 0
cTime = 0

while True:
    success, img  =cap.read()
    imgRGB = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    #print(results.multi_hand_landmarks)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            for id, lm in enumerate(handLms.landmark):  #it gives the index /landmark of oue hand which is related to our finger landmark.
                #print((id,lm))  # it prints id and landmarks starting from 0 to 21.it gives the value in ratio even though it should be on pixels..
                h, w, c = img.shape  #gets the height, width, and channels of the image.
                cx, cy =int(lm.x*w), int(lm.y*h)  #gives height and weights in int of landmarks.
                # so apparently i made a mistake and did y+h for height thing and mediapipe overlapped the image that's why i was not able to get the enlarged circles.
                print(id, cx, cy)
                #if id == 4:  # focus on specific finger.
                cv2.circle(img, (cx, cy), 15, (255,0,255), cv2.FILLED)   # gives us a circle like thing around the fingers to enlarge or   identify points.

            mpDraw.draw_landmarks(img , handLms ,mpHands.HAND_CONNECTIONS)
            #mpHands.HAND_CONNECTIONS it helps us draw hand connections
    cTime = time.time()  # gives the current  time
    fps = 1/(cTime-pTime)
    pTime = cTime

    cv2.putText(img,str(int(fps)),(10,70),cv2.FONT_HERSHEY_PLAIN,3,
                (255,0,255),3)  #it prints the time/fps pointed in the corner.


    cv2.imshow("Image",img)
    cv2.waitKey(1)

