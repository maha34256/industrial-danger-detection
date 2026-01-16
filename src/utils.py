def extract_features(yolo_results):
    """
    Extract features from YOLOv8 classification output
    Features:
    [danger_probability, safe_probability]
    """

    probs = yolo_results[0].probs.data.tolist()

    # Index depends on class order
    danger_prob = probs[0]
    safe_prob = probs[1]

    return [danger_prob, safe_prob]
