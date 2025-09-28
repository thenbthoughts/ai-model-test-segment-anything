import json
from PIL import Image, ImageDraw
import numpy as np
import random

def funcCreateImageFromSegmentationData(
    segmentation_data,
    inputFilePath: str,
    outputFilePath: str,
):
    print("funcCreateImageFromSegmentationData")

    # Load the original image
    image_path = inputFilePath
    image = Image.open(image_path)

    # Create a drawing object
    draw = ImageDraw.Draw(image)

    # Draw bounding boxes and points for each segment
    colors = [(255, 0, 0), (0, 255, 0)]  # Red and Green

    for i, segment in enumerate(segmentation_data):
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        colors.append(color)

    for i, segment in enumerate(segmentation_data):
        print("aaa: " + str(i))
        # Draw bounding box
        bbox = segment['bbox']
        draw.rectangle([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]], 
                    outline=colors[i], width=2)
        
        # Draw point
        point = segment['point_coords'][0]
        draw.ellipse([point[0]-5, point[1]-5, point[0]+5, point[1]+5], 
                    fill=colors[i])

    # Save the result
    image.save(outputFilePath)

    print("Segmentation visualization saved as 'segmented_image.jpg'")