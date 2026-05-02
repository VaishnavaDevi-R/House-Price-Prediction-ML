def predict_price(model, input_data):
    return model.predict([input_data])[0]