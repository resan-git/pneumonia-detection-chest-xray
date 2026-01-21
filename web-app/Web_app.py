#!/usr/bin/env python
# coding: utf-8

# In[1]:


# we make our imports
from flask import Flask,render_template,redirect,request,send_from_directory
from tensorflow.keras.models import load_model
import os
from PIL import Image
import numpy as np
import cv2 as cv

# we load the model before starting the app
model_file = "Pnemonia_predictions_using_chest_xray_99.20.h5"
model = load_model(model_file)
dic = {0 : 'healthy', 1 : 'pneumonic'}

# here we start the web app and add path to upload folder for our uploaded images
app = Flask(__name__,template_folder='templates') #initializing the app
UPLOAD_FOLDER = 'static' # path of upload folder
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER # adding the folder to the app config

def makePredictions(path):
  '''
  Method to predict if the image uploaed is healthy or pneumonic
  '''
#   img = Image.open(path) # we open the image
#   img_d = img.resize((128,128))
#   #img_d = cv.cvtColor(img_d, cv.COLOR_BGR2GRAY)

#   # we resize the image for the model
#   #rgbimg=None
#   #We check if image is RGB or not
#   #if len(np.array(img_d).shape)<3:
#   rgbimg = Image.new("RGB", img_d.size)
#   rgbimg.paste(img_d)
#   #else:
#   rgbimg = img_d
#   rgbimg = np.array(rgbimg,dtype=np.float64)
#   rgbimg = rgbimg.reshape((1,128,128,1))
  image=cv.imread(path)
    #print(image)
    #plt.imshow(image)
  
    
        
  grayImage=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
  resized=cv.resize(grayImage,(224,224))
  normalized=resized/255
  reshaped=np.reshape(normalized,(1,224,224,1))
    
  result=model.predict(reshaped)
  label=np.argmax(result,axis=1)[0]
    
  prob=np.max(result,axis=1)[0]
  return str(dic[label])
  #predictions = model.predict(rgbimg)
  #a = int(np.argmax(predictions))
#   if a==1:
#     a = "pneumonic"
#   else:
#     a = "healthy"
#   return a
   

@app.route('/',methods=['GET','POST'])  
def home():
    if request.method=='POST':
        '''
        we check for a post request
        '''
        if 'img' not in request.files:
            '''
            we check if file has been uploaded or not
            '''
            return render_template('home.html',filename="unnamed.png",message="Please upload an file")
        
        f = request.files['img']  # we take the file from the request parameters.
        
        if f.filename=='':
            '''
            sometimes an empty file is sent after timeout
            '''
            return render_template('home.html',filename="unnamed.png",message="No file selected")
        
        
        if not ('jpeg' in f.filename or 'png' in f.filename or 'jpg' in f.filename):
            '''
            we check if the file is image or not
            '''
            return render_template('home.html',filename="unnamed.png",message="please upload an image with .png or .jpg/.jpeg extension")
        
        # if all cases are passed we save file to upload folder
        
        files = os.listdir(app.config['UPLOAD_FOLDER'])
        #if len(files)==1:
        f.save(os.path.join(app.config['UPLOAD_FOLDER'],f.filename))
        #else:
#             files.remove("unnamed.png")
#             file_ = files[0]
#             os.remove(app.config['UPLOAD_FOLDER']+'/'+file_)
#             f.save(os.path.join(app.config['UPLOAD_FOLDER'],f.filename))
            
        # all the above logic is applied because we can't keep many files on server.
        
        #calling the makePredictions function and getting the label for the image.
        predictions = makePredictions(os.path.join(app.config['UPLOAD_FOLDER'],f.filename))
        
        #then we send the results to the web page.
        return render_template('home.html',filename=f.filename,message=predictions,show=True)
    return render_template('home.html',filename='unnamed.png')

if __name__=="__main__":
    app.run(debug=True)


# In[ ]:





# In[ ]:




