"""
Text filter parser for detection scripts.
Parses natural language descriptions like "red t-shirt" into filter criteria.
"""

import re
from typing import Optional, Tuple, List


# Color names that can be detected
DETECTABLE_COLORS = [
    "red", "orange", "yellow", "green", "blue", "purple",
    "white", "gray", "grey", "black"
]

# Class name mappings for garment detection
GARMENT_CLASS_MAPPINGS = {
    # Direct mappings
    "top": "top",
    "t-shirt": "top",
    "tshirt": "top",
    "shirt": "top",
    "blouse": "top",
    "outerwear": "outerwear",
    "jacket": "outerwear",
    "coat": "outerwear",
    "shorts": "shorts",
    "trousers": "trousers",
    "pants": "trousers",
    "trouser": "trousers",
    "skirt": "skirt",
    "dress": "dress",
}

# COCO class mappings for general object detection
COCO_CLASS_MAPPINGS = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "airplane": "airplane",
    "bus": "bus",
    "train": "train",
    "truck": "truck",
    "boat": "boat",
    "traffic light": "traffic light",
    "fire hydrant": "fire hydrant",
    "stop sign": "stop sign",
    "parking meter": "parking meter",
    "bench": "bench",
    "bird": "bird",
    "cat": "cat",
    "dog": "dog",
    "horse": "horse",
    "sheep": "sheep",
    "cow": "cow",
    "elephant": "elephant",
    "bear": "bear",
    "zebra": "zebra",
    "giraffe": "giraffe",
    "backpack": "backpack",
    "umbrella": "umbrella",
    "handbag": "handbag",
    "tie": "tie",
    "suitcase": "suitcase",
    "frisbee": "frisbee",
    "skis": "skis",
    "snowboard": "snowboard",
    "sports ball": "sports ball",
    "kite": "kite",
    "baseball bat": "baseball bat",
    "baseball glove": "baseball glove",
    "skateboard": "skateboard",
    "surfboard": "surfboard",
    "tennis racket": "tennis racket",
    "bottle": "bottle",
    "wine glass": "wine glass",
    "cup": "cup",
    "fork": "fork",
    "knife": "knife",
    "spoon": "spoon",
    "bowl": "bowl",
    "banana": "banana",
    "apple": "apple",
    "sandwich": "sandwich",
    "orange": "orange",
    "broccoli": "broccoli",
    "carrot": "carrot",
    "hot dog": "hot dog",
    "pizza": "pizza",
    "donut": "donut",
    "cake": "cake",
    "chair": "chair",
    "couch": "couch",
    "potted plant": "potted plant",
    "bed": "bed",
    "dining table": "dining table",
    "toilet": "toilet",
    "tv": "tv",
    "laptop": "laptop",
    "mouse": "mouse",
    "remote": "remote",
    "keyboard": "keyboard",
    "cell phone": "cell phone",
    "microwave": "microwave",
    "oven": "oven",
    "toaster": "toaster",
    "sink": "sink",
    "refrigerator": "refrigerator",
    "book": "book",
    "clock": "clock",
    "vase": "vase",
    "scissors": "scissors",
    "teddy bear": "teddy bear",
    "hair drier": "hair drier",
    "toothbrush": "toothbrush",
}


def parse_filter_text(filter_text: str, class_mappings: dict = None) -> Tuple[Optional[str], Optional[str]]:
    """
    Parse filter text like "red t-shirt" into (color, class_name).
    
    Args:
        filter_text: Natural language description (e.g., "red t-shirt", "blue dress")
        class_mappings: Dictionary mapping common terms to class names (default: GARMENT_CLASS_MAPPINGS)
    
    Returns:
        Tuple of (color_name, class_name). Either can be None if not found.
    
    Examples:
        parse_filter_text("red t-shirt") -> ("red", "top")
        parse_filter_text("blue dress") -> ("blue", "dress")
        parse_filter_text("red") -> ("red", None)
        parse_filter_text("t-shirt") -> (None, "top")
    """
    if not filter_text or not filter_text.strip():
        return None, None
    
    filter_text = filter_text.lower().strip()
    
    if class_mappings is None:
        class_mappings = GARMENT_CLASS_MAPPINGS
    
    # Find color
    detected_color = None
    for color in DETECTABLE_COLORS:
        # Use word boundaries to avoid matching "reddish" as "red"
        pattern = r'\b' + re.escape(color) + r'\b'
        if re.search(pattern, filter_text):
            detected_color = color
            # Remove the color from text to help find class
            filter_text = re.sub(pattern, '', filter_text).strip()
            break
    
    # Find class
    detected_class = None
    # Try direct mappings first
    for term, class_name in class_mappings.items():
        pattern = r'\b' + re.escape(term) + r'\b'
        if re.search(pattern, filter_text):
            detected_class = class_name
            break
    
    # If no class found, try partial matches
    if detected_class is None:
        filter_words = filter_text.split()
        for word in filter_words:
            for term, class_name in class_mappings.items():
                if term in word or word in term:
                    detected_class = class_name
                    break
            if detected_class:
                break
    
    return detected_color, detected_class


def matches_filter(
    detected_color: str,
    detected_class: str,
    filter_color: Optional[str],
    filter_class: Optional[str]
) -> bool:
    """
    Check if a detection matches the filter criteria.
    
    Args:
        detected_color: Color detected in the object
        detected_class: Class name of the detected object
        filter_color: Required color (None = any color)
        filter_class: Required class (None = any class)
    
    Returns:
        True if the detection matches the filter, False otherwise
    """
    # If no filter is set, show everything
    if filter_color is None and filter_class is None:
        return True
    
    # Check color match
    if filter_color is not None:
        # Normalize color names (handle gray/grey)
        detected_color_norm = detected_color.lower().replace("grey", "gray")
        filter_color_norm = filter_color.lower().replace("grey", "gray")
        if detected_color_norm != filter_color_norm:
            return False
    
    # Check class match
    if filter_class is not None:
        detected_class_norm = detected_class.lower()
        filter_class_norm = filter_class.lower()
        if detected_class_norm != filter_class_norm:
            return False
    
    return True


def get_filter_info(filter_text: str, class_mappings: dict = None) -> dict:
    """
    Get detailed filter information from text.
    
    Returns:
        Dictionary with 'color', 'class', 'original_text', and 'description'
    """
    color, class_name = parse_filter_text(filter_text, class_mappings)
    
    description_parts = []
    if color:
        description_parts.append(f"color: {color}")
    if class_name:
        description_parts.append(f"class: {class_name}")
    
    description = " and ".join(description_parts) if description_parts else "no filter"
    
    return {
        "color": color,
        "class": class_name,
        "original_text": filter_text,
        "description": description
    }

