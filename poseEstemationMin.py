import cv2
import mediapipe as mp
import  time

mpDraw =mp.solutions.drawing_utils
mpPose = mp.solutions.pose
pose = mpPose.Pose()

cap =cv2.VideoCapture("Videos/5.mp4")  # read the file.
pTime=0
while True:
    success, img = cap.read()
    imgRGB = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)   #the present image in bgr but this library uses rgb that's why we are converting it.
    results = pose.process(imgRGB)
    #print(results.pose_landmarks)
    if results.pose_landmarks:
        mpDraw.draw_landmarks(img,results.pose_landmarks,mpPose.POSE_CONNECTIONS)
        for id,lm in enumerate(results.pose_landmarks.landmark):
            h,w,c = img.shape
            print(id, lm)
            cx, cy = int(lm.x*w),int( lm.y*h)
            cv2.circle(img,(cx,cy),5,(255,0,0),cv2.FILLED)


    if not success:
        break

        # Resize the frame to 640x480 (you can change values)
    img = cv2.resize(img, (640, 480))

    cTime=time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime

    cv2.putText(img, str(int(fps)),(70,50),cv2.FONT_HERSHEY_PLAIN,3,
                (255,0,0),3)
    cv2.imshow("Image", img)

    cv2.waitKey(1)
