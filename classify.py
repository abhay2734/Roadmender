import numpy as np
from keras._tf_keras.keras.models import load_model
from keras._tf_keras.keras.preprocessing.image import img_to_array
from skimage import transform

Models = ['Model MobileNet.keras','Model CNN.keras','Model InceptionResNet.keras']
MODELS_CONFIG = ['Model MobileNet.keras','Model CNN.keras','Model InceptionResNet.keras']

# Cache for loaded models to avoid reloading from disk on every request
_loaded_models = {}

def get_model(modelNo):
    model_path = "./static/Models/" + Models[modelNo]
    model = load_model(model_path)
    return model
    if modelNo not in _loaded_models:
        print(f"Loading model {modelNo} for the first time...")
        model_path = "./static/Models/" + MODELS_CONFIG[modelNo]
        _loaded_models[modelNo] = load_model(model_path)
    return _loaded_models[modelNo]

def predict(image_data,modelNo):
    loaded_model = get_model(modelNo)
    # The model expects a specific input shape, typically (224, 224, 3) for image models.
    # Ensure the image is resized correctly.
    img = img_to_array(image_data)
    np_image = transform.resize(img, (224, 224, 3))
    image4 = np.expand_dims(np_image, axis=0)
    result__ = loaded_model.predict(image4)
    return result__
