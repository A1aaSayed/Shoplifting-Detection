from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from .utils import preprocess_video
import tensorflow as tf
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ml_models', 'shoplifting_model.h5')
model = tf.keras.models.load_model(MODEL_PATH)

def upload_and_predict(request):
  if request.method == 'POST' and request.FILES['video']:
    video = request.FILES['video']
    fs = FileSystemStorage()
    filename = fs.save(video.name, video)
    file_url = fs.path(filename)

    processed_data = preprocess_video(file_url)

    prediction = model(processed_data, training=False).numpy()[0][0]

    prediction_raw = model.predict(processed_data)[0][0]
    print(f"DEBUG: ============= Model Detect: ============ ((( {prediction_raw} )))")
    
    label = "Shoplifting Detected" if prediction > 0.2 else "Normal Activity"
    confidence = round(float(prediction if prediction > 0.5 else 1-prediction) * 100, 2)

    return render(request, 'result.html', {
        'label': label,
        'confidence': confidence,
        'video_url': fs.url(filename)
    })

  return render(request, 'upload.html')
