import numpy as np

def preprocess_input(amount, time, location):
    """
    Convert user input into numeric features
    """

    # Convert time (HH:MM → hour)
    try:
        hour = int(time.split(":")[0])
    except:
        hour = 12  # default fallback

    # Encode location
    location_map = {
        "india": 0,
        "usa": 1,
        "uk": 2,
        "other": 3
    }

    loc = location_map.get(location.lower(), 3)

    # Return feature array
    return np.array([amount, hour, loc])