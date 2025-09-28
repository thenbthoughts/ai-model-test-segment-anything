import json
from PIL import Image, ImageDraw
import numpy as np
import random

def funcCreateImageFromSegmentationDataWithMask(
    segmentation_data,
    inputFilePath: str,
    outputFilePath: str,
):
    print("funcCreateImageFromSegmentationDataWithMask")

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
        
        # Draw mask
        segmentation = segment['segmentation']
        for indexHeight in range(len(segmentation)):
            imageRow = segmentation[indexHeight]
            for indexWidth in range(len(imageRow)):
                if segmentation[indexHeight][indexWidth] == False:
                    draw.ellipse(
                        xy=[indexWidth, indexHeight, indexWidth+1, indexHeight+1], 
                        fill=(255, 255, 255)
                    )
            # for itemWeight in imageRow:
            #     num += 1
            
    # Save the result
    image.save(outputFilePath)

    print("Segmentation visualization saved as 'segmented_image.jpg'")