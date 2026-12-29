#For calculator

import cv2
import mediapipe as mp
import urllib.request
import os
import winsound

Modelp="CAMCAL.task"
modelurl="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

if not os.path.exists(Modelp):
    urllib.request.urlretrieve(modelurl,Modelp)

baseoptions=mp.tasks.BaseOptions
handlm=mp.tasks.vision.HandLandmarker
handlmoptions=mp.tasks.vision.HandLandmarkerOptions
runmode=mp.tasks.vision.RunningMode

options=handlmoptions(base_options=baseoptions(model_asset_path=Modelp),num_hands=2,running_mode=runmode.VIDEO)
detect_options=handlm.create_from_options(options)

cam=cv2.VideoCapture(0)

max_time=int(input("How long should the camera be live?"))
timeel=1
lach=0
freq=4000
dur=200

camsum=0

def calfi(i,j,nsm,fr):
    for k in nsm[i:j+1:]:
        cv2.circle(fr,(int(k.x*w),int(k.y*h)),3,(i*14,i*16,i*29),-1)
    
    
    y3=(nsm[1].y-nsm[i+1].y)**2+(nsm[1].x-nsm[i+1].x)**2+(nsm[1].z-nsm[i+1].z)**2
    y4=(nsm[1].y-nsm[j].y)**2+(nsm[1].x-nsm[j].x)**2+(nsm[1].z-nsm[i+1].z)**2
    if y4>y3:
        if i!=2:
            return 1
        a=(nsm[9].x+nsm[13].x)/2
        b=(nsm[9].y+nsm[13].y)/2
        c=(nsm[9].z+nsm[13].z)/2
        y1=(b-nsm[i].y)**2+(a-nsm[i].x)**2+(c-nsm[i].z)**2
        y2=(b-nsm[j].y)**2+(a-nsm[j].x)**2+(c-nsm[i].z)**2
        if y2/y1>0.7:
            return 1
    return 0
def calcn(ln,ns):      #frame and list of normalized scores
    
    a=0
    #thumb=ns[2:5:]
    a+=calfi(2,4,ns,ln)
    #point=ns[5:9:]
    a+=calfi(5,8,ns,ln)
    #midlle=ns[9:13:]
    a+=calfi(9,12,ns,ln)
    #ring=ns[13:17:]
    a+=calfi(13,16,ns,ln)
    #last=ns[17:21:]
    a+=calfi(17,20,ns,ln)
    return a

while cam.isOpened() and timeel//60<max_time:
    timeel+=1
    
    ret, frame= cam.read()

    if not ret:
        break

    cvtframe=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    finalframe=mp.Image(image_format=mp.ImageFormat.SRGB, data=cvtframe)

    height, width, ign=frame.shape

    detectf=detect_options.detect_for_video(finalframe,timeel)
    
    detect_ta=detectf.hand_landmarks
    
    h,w,d=frame.shape

    if detect_ta:
        full_nl=detect_ta[0]
        ins=calcn(frame,full_nl)
        if timeel//30!=lach:
            winsound.Beep(freq,dur)
            camsum+=ins
    if timeel//30!=lach:
        lach+=1

    for i in range(len(frame)):
        frame[i]=frame[i][::-1]
    cv2.putText(frame,f"Total sum: {camsum}",(int(0.79*w),int(0.15*h)),cv2.FONT_HERSHEY_DUPLEX,0.6,(8,15,25),1)
    cv2.putText(frame,"Please keep your palm wide",(int(0.1*w),int(0.11*h)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(18,25,55),2)

    cv2.imshow("Camera Calculator",frame)
    if cv2.waitKey(1) and 0xFF == ord("q"):
            break
        
cam.release()
cv2.destroyAllWindows()
