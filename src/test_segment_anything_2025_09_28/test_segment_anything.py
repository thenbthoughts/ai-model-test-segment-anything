from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
import cv2
import json
import numpy as np
from funcCreateImageFromSegmentationData import funcCreateImageFromSegmentationData
from funcCreateImageFromSegmentationDataWithMask import funcCreateImageFromSegmentationDataWithMask
import time

start_time = time.perf_counter()  # Get high-resolution time

sam = sam_model_registry["vit_h"](checkpoint="model/sam_vit_h_4b8939.pth")
sam.to(device='cuda')
mask_generator = SamAutomaticMaskGenerator(sam)

end_time = time.perf_counter()
elapsed_time = end_time - start_time
print(f"Execution time for model load: {elapsed_time:.4f} seconds")

start_time = time.perf_counter()  # Get high-resolution time

inputFilePath = "assets/images/my_room_2.jpg"

image = cv2.imread(inputFilePath)

start_time = time.perf_counter()  # Get high-resolution time

masks = mask_generator.generate(image)

end_time = time.perf_counter()
elapsed_time = end_time - start_time
print(f"Predicted successfully: {elapsed_time:.4f} seconds")

class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

funcCreateImageFromSegmentationData(
    segmentation_data=masks,
    inputFilePath=inputFilePath,
    outputFilePath='masksOutput7/all_rectangle.jpg'
)

funcCreateImageFromSegmentationDataWithMask(
    segmentation_data=masks,
    inputFilePath=inputFilePath,
    outputFilePath='masksOutput7/all_masks.jpg'
)

index = 0
for item in masks:
    index += 1
    print(index)

    dumped = json.dumps([item], cls=NumpyEncoder)
    filename = "masksOutput7/json_masks_data_" + str(index) + ".json"
    with open(filename, "w") as file:
        file.write(dumped)

    filenameImg = "masksOutput7/image_with_rectangle_" + str(index) + ".jpg"
    funcCreateImageFromSegmentationData(
        segmentation_data=[item],
        inputFilePath=inputFilePath,
        outputFilePath=filenameImg
    )

    filenameImg = "masksOutput7/image_with_mask_" + str(index) + ".jpg"
    funcCreateImageFromSegmentationDataWithMask(
        segmentation_data=[item],
        inputFilePath=inputFilePath,
        outputFilePath=filenameImg
    )
    
    # break

end_time = time.perf_counter()
elapsed_time = end_time - start_time
print(f"Execution time: {elapsed_time:.4f} seconds")

# python src/test_segment_anything_2025_09_28/test_segment_anything.py