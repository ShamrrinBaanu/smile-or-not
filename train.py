import glob
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
no_smile=glob.glob("data/non_smile/*.jpg")
print(type(no_smile))
smile=glob.glob("data/smile/*.jpg")
test=glob.glob("data/test/*.jpg")
print(len(no_smile))
print(len(smile))
print(len(test))
data=[]
labels=[]
for image in no_smile:
    img=Image.open(image)
    img=img.convert('L')
    img=np.array(img).flatten()
    data.append(img)
    labels.append(0)
print(len(data),len(labels))
for image in smile:
    img=Image.open(image)
    img=img.convert('L')
    img=np.array(img).flatten()
    data.append(img)
    labels.append(1)
print(len(data),len(labels))
X=np.array(data)
y=np.array(labels)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,shuffle=True)
from sklearn.preprocessing import StandardScaler
scalar=StandardScaler()
X_train_scaled=scalar.fit_transform(X_train)
X_test_scaled=scalar.transform(X_test)
model=LogisticRegression()
model.fit(X_train_scaled,y_train)
y_pred=model.predict(X_test_scaled)
accuracy=accuracy_score(y_test,y_pred)
print(f"Model Accuracy: {accuracy:.4f}")
print(f"Confussion Matrix:\n",confusion_matrix(y_test,y_pred))
print("Classification Report:\n",classification_report(y_test,y_pred))
import pickle
pickle.dump(model,open('my_model.pkl','wb'))
pickle.dump(scalar,open('my_scalar.pkl','wb'))