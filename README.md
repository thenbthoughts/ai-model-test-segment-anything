# ai-model-test-segment-anything
The Segment Anything Model (SAM) is powerful for automatic mask generation.

## Prerequisites

### Required Dependencies

```bash
pip install segment-anything torch torchvision opencv-python tqdm numpy
```

### Model Checkpoint

Download the SAM model checkpoint:
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

## Run
python src/test_segment_anything_2025_09_28/test_segment_anything.py