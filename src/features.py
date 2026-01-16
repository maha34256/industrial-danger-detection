def extract_features(detections):
    features = {
        "person": 0,
        "helmet": 0,
        "fire": 0
    }

    for label, conf in detections:
        if label in features and conf > 0.5:
            features[label] += 1

    return [
        features["person"],
        features["helmet"],
        features["fire"]
    ]
