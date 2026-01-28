import cv2 as cv
import numpy as np
import mediapipe as mp
import time
from letters_cnn import LettersCNN
import letters_cnn
import random

#we have to initialize with some color and shape so can change it later
current_color = (0, 0, 0)  
current_shape = 'rectangle'  
#this varible is to help us creating the shape line
prevous_coordinate = None

#this method is just to identify better each join of the hand 
#we are using just the tips ans dibs we think those are the most imporant
def deditos(hand_landmarks):
    #when we work with fingers we have dif coordinates 
    #x = horizontal position (like x = 0 the finger is on the left, x = 1 its on the right, x=.5 middel)
    #y = vertical position (like y = 0 the finger its on the top, x = 1 its on the bottom, x=.5 middel)
    #z =  depth
    #documentation
    #https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
    #we also have more than dip and tips
    return {
        "muñeca": hand_landmarks.landmark[0],
        "thumb_tip": hand_landmarks.landmark[4],
        "thumb_dip": hand_landmarks.landmark[3],
        "index_tip": hand_landmarks.landmark[8],
        "index_dip": hand_landmarks.landmark[7],
        "middle_tip": hand_landmarks.landmark[12],
        "middle_dip": hand_landmarks.landmark[11],
        "dedo_raro_tip": hand_landmarks.landmark[16],
        "dedo_raro_dip": hand_landmarks.landmark[15],
        "pinky_promise_tip": hand_landmarks.landmark[20],
        "pinky_promise_dip": hand_landmarks.landmark[19]
    }
 
#this method is to change the color but using hand gestures
#what we do is we check if certain fingers are higher that others 
#depending on the finger we change the color
def color(hand_landmarks):
    global current_color 
    #we call the method to identify the fingers
    finger = deditos(hand_landmarks)
    #here we are checking if the tip is higher than the dip
    #notice that we have finger["pinky_promise_tip"].y < finger['pinky_promise_dip'].y
    #as the value of y is lower it means that the joint of the finger is up 
    if finger["pinky_promise_tip"].y < finger['pinky_promise_dip'].y:
        #update color
        current_color = (0, 255, 0) 
        print("current color, green")
    #we repeat the same process but with a thumb
    elif finger["dedo_raro_tip"].y < finger['dedo_raro_dip'].y:
        current_color = (255, 0, 0)  
        print("current color, blue ")
    #we repeat the same process but with a middle finger
    elif finger["middle_tip"].y < finger['middle_dip'].y:
        current_color = (0, 0, 255)  
        print("current color, rojo ")

#this method is to create the hitbox with the colors so we can see it and select colors
#this hitbox will be for colors and the idea is to display boxes (squares) with the colors available
def hit_box_color(img):
    #we create a list with 5 colors  green, blue, red, yellow, white and black
    #in this case black will simulate the eraser
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255),  (0, 255, 255), (255, 255, 255), (0, 0, 0)]
    for i, color in enumerate(colors):
        #when we work with shapes (rectangle) we need coordinates (top left, bottom right) also we can fill the rectagle or just the borders
        #what this first rectangle doing to create squares of 60X60 in a vetical way (going down) starting from (0,0) and (60,60)
        #we keep going (0,60) (0,120), (0,180) all the way to (60, 360)
        #parameter for cv.rectangle(top left, bottom right) -1 to fill with the color
        cv.rectangle(img, (0, (i * 60)), (60, (i + 1) * 60), color, -1)
        #on this second rectangle we are using the same coordinates but now were just marking the borders with black (0,0,0) with the option -2
        cv.rectangle(img, (0, (i * 60)), (60, (i + 1) * 60), (0,0,0), 2)
    return colors

#this method is to create the hitbox with the shapes so we can see it and select them
#the idea is to display boxes (squares) with the shapes available after the colors
def hit_box_shapes(img):
    #we create a list with 3 shapes  circle, rectangle, line and eraser
    shapes = ['circle', 'rectangle', 'line' , 'eraser']
    for i, shape in enumerate(shapes):
        #when we work with shapes (rectangle) we need coordinates (top left, bottom right) also we can fill the rectagle or just the borders
        #what this first rectangle doing to create squares of 60X60 in a vetical way (going down) but we have to skip the first 6 squares because we have the colors
        #so we start from 7 (0,420) and (60, 480) we keep going all the way to the last box which will be (0, 600) (60, 660)
        #parameter for cv.rectangle(top left, bottom right) -1 to fill with the color
        cv.rectangle(img, (0, (i + 7) * 60), (60, (i + 8) * 60), (255, 255, 255) , -1)
        #on this second rectangle we are using the same coordinates but now were just marking the borders with black (0,0,0) with the option -2
        cv.rectangle(img, (0, (i + 7) * 60), (60, (i + 8) * 60), (0, 0, 0) , 2)
        #we need find the center we know the box is 60 so 60/3 will give us the x
        center_vetical = 60 // 2
        #we add again this "formula" (i + 7) * 60 which will give us the y coordinate of the top left corner
        #once we have the y coordinate we add the center_vetical, this works because the square are even 
        center_horizontal = (i + 7) * 60 + center_vetical
        #this if will help us add the shapes inside of the square we created, we do this so we can vizualize what square will change the shape
        #depeding on the shape we will adapt the inside
        if shape == 'circle':
            #for circle we need the the horizaontal and vertical center
            cv.circle(img, (center_vetical, center_horizontal), 20, (0, 0, 0), 2)
        elif shape == 'rectangle':
            #for rectagle again we need the top left and bottom right
            cv.rectangle(img, (center_vetical - 15, center_horizontal - 15), (center_vetical + 15, center_horizontal + 15), (0, 0, 0), 2)
        elif shape == 'line':
            #for a line we need the starting and end point
            cv.line(img, (center_vetical - 15, center_horizontal), (center_vetical + 15, center_horizontal), (0, 0, 0), 2)
    return shapes


#this methods will help us select the color and shape we want to use to draw, we will use the hit box color and hit box shape functions
#the idea is to change the "tool" depending on the location of the finger
def select_tool(hand_landmarks, img):
    global current_color, current_shape
    #so we have to call the functions hit box color and hit box shape, so we can vizualize the boxes and to be able to select 1
    colors = hit_box_color(img)
    shapes = hit_box_shapes(img)
    #we have to access the fingers so we can compute the coordinates
    finger = deditos(hand_landmarks)
    #we access the coordinates of the finger we will use to draw
    #x is the w (horrizontal) and y is the h (vertical)
    x = int(finger["middle_tip"].x * img.shape[1])
    y = int(finger["middle_tip"].y * img.shape[0])
    #here we check if the tip of the middle finger is higher than the dip
    #we are using our middle finger to draw so thats the condition we need to select the shape/color
    #we chnage this finger so we avoid drawing while changing color 
    if finger["middle_tip"].y < finger["middle_dip"].y:
        #this is how we select the shapes/colors, we usee coordinates
        #we know the boxes are (60,60) so we know our finger should be between 0 and 60
        if 0 <= x <= 60:
            #we have two ifs for the different sections the first one 
            #its for the coordinates of the colors
            if 0 <= y <= 420:
                #this will give us the index of the box that we want 
                color_mumber = y // 60
                #this if is just to check that the cooordinates are ok and we are actully getting a color from the list
                if color_mumber < len(colors):
                    #we access the color from the list
                    current_color = colors[color_mumber]
                    print("Selected color:", current_color)

            #this one is for the coordinates of the shapes
            elif 420 <= y <= 660: 
                #this will give us the index of the box that we want 
                shape_mumber = (y - 420) // 60
                #this if is just to check that the cooordinates are ok and we are actully getting a color from the list
                if shape_mumber < len(shapes):
                    #we access the shape from the list
                    current_shape = shapes[shape_mumber]
                    print("Selected shape: ", current_shape)
    
    #since we wanted to add text to the img to display the current shape or color selected we wanted to flip the img, because at the end we are flipping to draw better
    #but we encounter an error that put text need a writtable array and we we flip ussing slicing we get a view
    #so we created a copy of the img to display the text
    inverted_img = img[:, ::-1, :].copy()
    #parameter we need ffor put text(image, text, coordinates, font, fontScale, color, thickness)
    #this is to display the current colors and shape in the screen
    cv.putText(inverted_img, str(current_color), (25, img.shape[0] - 60), cv.FONT_HERSHEY_SIMPLEX, 1.0,current_color, 3)
    cv.putText(inverted_img, str(current_shape), (25 , img.shape[0] - 25), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 3)
    
    #after we used the new img, we can asign it to the regular img so we can see it 
    img[:, :, :] = inverted_img[:, ::-1, :]

    #we return the color and the shape we extracted
    return current_color, current_shape


#method to conbine everything, selected shpe and color and add it to the canvas
#its the most complete method for fun mode
def free_draw_2(img, hand_landmarks, canvas):
    global prevous_coordinate, current_color, current_shape
    #we have to access the fingers so we can compute the coordinates
    finger = deditos(hand_landmarks)
    #we access the coordinates of the finger we will use to draw
    #x is the w (horrizontal) and y is the h (vertical)
    x = int(finger["index_tip"].x * img.shape[1])
    y = int(finger["index_tip"].y * img.shape[0])
    #if we detect a hand we will go inside and make visible the manu
    if hand_landmarks:
        #we are accesfing
        current_color, current_shape = select_tool(hand_landmarks, img)
        #here we check if the tip of the index finger is higher than the dip
        #we are using our index finger to draw so thats the condition we need to draw 
        if finger["index_tip"].y < finger["index_dip"].y:
            #this is just to define the size of the shape we will draw
            shpe_size = 20
            #from the select tool we receive a shape so depending on it we will draw a different thing 
            #if its a circle
            if current_shape == 'circle':
                #we will use cv.circle (draw on the canvas, use the finger coordinates, the brush size, current solor, and -1 to)
                #we set the center and radius
                cv.circle(canvas, (x, y), shpe_size, current_color, -1)
            #if its a rectangle 
            elif current_shape == 'rectangle':
                #we will use cv.rectangle (draw on the canvas, use the finger coordinates, the brush size (top left, botton right), current solor, and -1 to)
                cv.rectangle(canvas, (x - shpe_size, y - shpe_size), (x + shpe_size, y + shpe_size), current_color, -1)
            #if its a line
            elif current_shape == 'line':
                if prevous_coordinate:
                    #for line we need the starting and final cooridinate
                    cv.line(canvas, prevous_coordinate, (x, y), current_color, thickness=8)
                #we update the coordinates
                prevous_coordinate = (x, y)
            #erarser
            elif current_shape == 'eraser':
                #we set the canvas to the original which is black
                canvas[:, :, :] = [0,0,0]
                #we set to any shape, it can be any
                current_shape = 'circle'
        else:
            #we reset the coordinates
            prevous_coordinate = None

    return img


#this function is call free_draw because is mainly for fun, it is the most basic function
#we just have available ths shape of a square to draw and just 3 colors green, red and blue
def free_draw(img, hand_landmarks, canvas):
    #global current_color
    #we call the method to identify the fingers
    finger = deditos(hand_landmarks)
    #we access the coordinates of the finger we will use to draw
    #x is the w (horrizontal) and y is the h (vertical)
    x = int(finger["index_tip"].x * img.shape[1])
    y = int(finger["index_tip"].y * img.shape[0])
    #here we check if the tip of the index finger is higher than the dip
    #we are using our index finger to draw so thats the condition we need to draw 
    if finger["index_tip"].y < finger["index_dip"].y:
        #this is just to define the size of the shape we will draw
        shpe_size = 20 
        #draw a rectangie with the lefr corner, right corner
        cv.rectangle(canvas, (x - shpe_size, y - shpe_size), (x + shpe_size, y + shpe_size), current_color, -1)
    return img

#this function is the main function we will use to classify letters, the main different here is that we can only draw lines
#we cannot add color or anything we just draw a while line
def learn_mode(img, hand_landmarks, canvas, curr_letter):
    global current_color, prevous_coordinate
    #we call the method to identify the fingers
    finger = deditos(hand_landmarks)
    #since we just have one color we set it to white
    current_color = (255, 255, 255)
    text = f"Write the letter {curr_letter}"
    font =  cv.FONT_HERSHEY_PLAIN
    mirror_img = img[:,::-1,:].copy()
    cv.putText(mirror_img, str(text), (10, 600),font, 5, (0,0,0), 5)
    img[:,:,:] = mirror_img[:,::-1,:]
    #we access the coordinates of the finger we will use to draw
    #x is the w (horrizontal) and y is the h (vertical)
    x = int(finger["index_tip"].x * img.shape[1])
    y = int(finger["index_tip"].y * img.shape[0])
    #here we check if the tip of the index finger is higher than the dip
    #we are using our index finger to draw so thats the condition we need to draw
    if finger["index_tip"].y < finger["index_dip"].y:
        if prevous_coordinate is not None:
            #for line we need the start and end point
            cv.line(canvas, prevous_coordinate, (x, y), current_color, thickness=23)
        #we update the coordinate 
        prevous_coordinate = (x, y)
    else:
        #we reset the coordinates
        prevous_coordinate = None

    return img, canvas

#method to check the predictions for the letter in learn mode
def check_letter(letters_model, curr_letter, canvas, img):
    #create an array of 20 canvases and labels for testing
    print(f"LETTER: {curr_letter}")
    #mirror, switch colors, and resize canvas to the size of the training images
    mirrored_canvas = canvas[:,::-1]
    canvas_unit8 = (mirrored_canvas).astype(np.uint8)
    inverted = 255 - canvas_unit8
    resized_canvas = cv.resize(inverted, (1200, 900)) 
    augmented_imgs = [resized_canvas]
    for i in range(19):
        augmented_imgs.append(augment_image(resized_canvas))
    test = np.array(augmented_imgs)
    test = letters_cnn.resize_imgs(test)
    cv.imshow("test", test[5])
    numeric_label = letters_model.label_mapping[curr_letter]
    labels = np.array([numeric_label] * 20) 
    accuracy, predicted_letters = letters_model.predict(test, labels)
   
    print(f'Expected letter: {curr_letter}')
    print(f"Predicted letters: {predicted_letters}")
    return accuracy

#add slight variations to the testing pictures for prediction to see how well our model can predict the written prediciton, better accuracy is better score
def augment_image(img):
    # Create a copy of the canvas for augmentation
    aug_canvas = img.copy()
    
    #apply random rotation (-10 to 10 degrees)
    angle = np.random.uniform(-10, 10)
    rows, cols = aug_canvas.shape[:2]
    M = cv.getRotationMatrix2D((cols/2, rows/2), angle, 1)
    aug_canvas = cv.warpAffine(aug_canvas, M, (cols, rows))
    
    #apply random shifts (up to 5% of image size)
    tx = np.random.uniform(-cols*0.05, cols*0.05)
    ty = np.random.uniform(-rows*0.05, rows*0.05)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    aug_canvas = cv.warpAffine(aug_canvas, M, (cols, rows))
    
    #apply random zoom (0.95 to 1.05)
    zoom = np.random.uniform(0.95, 1.05)
    M = cv.getRotationMatrix2D((cols/2, rows/2), 0, zoom)
    aug_canvas = cv.warpAffine(aug_canvas, M, (cols, rows))
    
    #add slight brightness variation
    brightness = np.random.uniform(0.9, 1.1)
    aug_canvas = np.clip(aug_canvas * brightness, 0, 255).astype(np.uint8)

    return aug_canvas


#This first part of the code was provided in the first laboratory we did
#we are just reusing some features
if __name__ == "__main__":
    #this all the same implementation
    letters_model = LettersCNN(load_pretrained= True)
    camera = 0
    start = time.time()
    cap = cv.VideoCapture(camera)
    cap.set(3,1280)
    cap.set(4,720)
    elapsed_time = time.time()-start
    print(f'Initializing camera {camera} took {elapsed_time:.2f} seconds')

    #optiones we can have
    print("Press the mode you want")
    print("\"f\" fun mode to draw")
    print("\"g\" fun mode to draw (gesture)")
    print("\"d\" letters mode to learn")
    print("\"w\" to save to a file the image being displayed")

    out_dir = '/Users/arturo/Desktop/Computer Vision'
    count = 0
    frame_count = 0
    start = time.time()
    f = 0
    last_key = 'n'

    #these are the requiere built in functions we need to detect our hands
    #we get these from mediapipe
    #let us vizualize the joints
    mp_drawing = mp.solutions.drawing_utils
    mp_hands = mp.solutions.hands
    #create the instance of the hand
    hands = mp_hands.Hands()

    #we need the first frame to create the canvas
    ok, first_img_in = cap.read()
    #we create a canvas of the same size of the img we are using 0s which is black, so we can later add it to the main img
    #we will see the colors and the img
    canvas = np.zeros((first_img_in.shape[0], first_img_in.shape[1], 3), dtype=np.float32)

    #For letter accuracy checking through cnn
    curr_letter = None
    pred_score = None
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


    while True:
        count+=1
        ok, img_in = cap.read()

        if not ok:
            print('Error reading image')
            break

        img_in = cv.resize(np.float32(img_in)/255, (1280, 720))

        #all this was from media pipe, and tutorials
        #open cv has the colors flip BGR but for media pipe we need RGB
        #so we use the built in to do it for us
        RGB_frame = cv.cvtColor(img_in, cv.COLOR_BGR2RGB)
        RGB_frame = (RGB_frame * 255).astype(np.uint8)
        #we have to process the right colors
        result = hands.process(RGB_frame)

        k = cv.waitKey(1)
        if k>=0:
            prev_key = last_key
            last_key = chr(k)

        #option to kill the camara and exit
        if last_key == 'q':
            break

        #here we are checking if we have any hand in the screen
        if result.multi_hand_landmarks:
            #we can have mulitple hands (up to 2)
            for hand_landmarks in result.multi_hand_landmarks:
                #print(hand_landmarks)
                #this draw the conections in the hand
                mp_drawing.draw_landmarks(img_in,hand_landmarks, mp_hands.HAND_CONNECTIONS)

                if last_key == 'g':
                    color(hand_landmarks)
                    img_in = free_draw(img_in, hand_landmarks, canvas)

                elif last_key == 'l':
                    if curr_letter == None:
                        curr_letter = random.choice(alphabet)
                        pred_score = None
                    color(hand_landmarks)
                    img_in, canvas = learn_mode(img_in, hand_landmarks, canvas, curr_letter)

                elif last_key == 'p':
                    if pred_score == None:
                        pred_score = check_letter(letters_model, curr_letter, canvas, img_in)
                        curr_letter = None
                    else:
                        text = f"Score: {pred_score}"
                        font =  cv.FONT_HERSHEY_PLAIN
                        canvas_mirror = canvas[:,::-1,:].copy()
                        cv.putText(canvas_mirror, text, (30,100),font, 5, (255,255,0), 5)
                        canvas[:,:,:] = canvas_mirror[:,::-1,:]
                

                #this function is to save the img as jpg
                #it was provided in the first laboraroty we did
                elif last_key == 'w':
                    outfile = out_dir+'frame'+str(1000+frame_count)[1:]+'_'+prev_key+'.jpg'
                    cv.imwrite(outfile,np.uint8(img_out[:,::-1,:]*255))
                    last_key = prev_key
                    frame_count+=1

                elif last_key == 'f':
                    img_in = free_draw_2(img_in, hand_landmarks, canvas)
                
                elif last_key == 'c':
                    canvas = np.zeros((first_img_in.shape[0], first_img_in.shape[1], 3), dtype=np.float32)
                    


        #we just have to add the the canvas and the frame and we wll have a conbination
        img_out = np.clip(img_in + canvas, 0, 1)
        #we display the img but inverted so it can easy to draw
        cv.imshow('Image', img_out[:,::-1,:])

    elapsed_time = time.time()-start
    print(f'Image shape: {canvas.shape}')
    print(f'Captured {count} frames')
    print(f'Capture speed: {count/elapsed_time:.2f} frames per second')

    cap.release()
    cv.destroyAllWindows()

