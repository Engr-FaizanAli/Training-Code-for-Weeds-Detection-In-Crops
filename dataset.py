from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
from skimage import io as skio
import cv2
from torch.utils.data import DataLoader
#
# def collate_fn(batch):
#     return tuple(zip(*batch))
# class FasterRCNNDataset(Dataset):
#     def __init__(self, data_folder, annotations_file, min_size=800, max_size=1333):
#         """
#         A simplified Dataset class that directly provides data ready for fasterrcnn_resnet50_fpn.
#
#         Args:
#             data_folder (str or Path): Directory with images.
#             annotations_file (str or Path): CSV file with columns [filename, xmin, ymin, xmax, ymax, label_id].
#             min_size (int): The desired minimum size of the shorter side of the image.
#             max_size (int): The maximum size of the longer side after resizing.
#         """
#         self.data_folder = Path(data_folder)
#         self.annotations = pd.read_csv(annotations_file)
#
#         # Validate that required columns exist
#         required_cols = {"filename", "xmin", "ymin", "xmax", "ymax", "label_id"}
#         if not required_cols.issubset(self.annotations.columns):
#             missing = required_cols - set(self.annotations.columns)
#             raise ValueError(f"Missing columns in annotations: {missing}")
#
#         # Ensure label_id is an integer
#         self.annotations["label_id"] = pd.to_numeric(self.annotations["label_id"], errors="coerce")
#         if self.annotations["label_id"].isnull().any():
#             raise ValueError("Some label_ids are invalid and cannot be converted to integer.")
#
#         self.img_names = self.annotations["filename"].unique()
#         self.min_size = min_size
#         self.max_size = max_size
#
#         # Normalization parameters (ImageNet)
#         self.means = np.array([0.485, 0.456, 0.406], dtype=np.float32)
#         self.stds = np.array([0.229, 0.224, 0.225], dtype=np.float32)
#
#     def __len__(self):
#         return len(self.img_names)
#
#     def __getitem__(self, idx):
#         # Load image
#         img_name = self.img_names[idx]
#         img_path = self.data_folder / img_name
#         img = skio.imread(str(img_path))
#         img = img.astype(np.uint8)
#
#         # Get annotation subset
#         img_ann = self.annotations[self.annotations["filename"] == img_name]
#         boxes = img_ann[["xmin", "ymin", "xmax", "ymax"]].values
#         labels = img_ann["label_id"].values
#
#         # Resize (aspect-ratio preserving) to meet min/max size constraints
#         img, boxes = self._resize_image_and_boxes(img, boxes, self.min_size, self.max_size)
#
#         # Normalize image (convert to float and then normalize)
#         img = img.astype(np.float32) / 255.0
#         img = (img - self.means) / self.stds
#
#         # Convert to tensor (C x H x W)
#         img = torch.from_numpy(img.transpose(2, 0, 1))
#         img = img.float()
#         # Prepare target
#         target = {}
#         target["boxes"] = torch.as_tensor(boxes, dtype=torch.float32)
#         target["labels"] = torch.as_tensor(labels, dtype=torch.int64)
#
#         return img, target
#
#     def _resize_image_and_boxes(self, img, boxes, min_size, max_size):
#         """Resizes the image and bounding boxes while preserving aspect ratio.
#
#         Args:
#             img (np.ndarray): Original image as HxWxC.
#             boxes (np.ndarray): Bounding boxes in [xmin, ymin, xmax, ymax].
#             min_size (int): Desired shorter side.
#             max_size (int): Maximum allowed longer side.
#
#         Returns:
#             (resized_img, resized_boxes)
#         """
#         h, w = img.shape[:2]
#
#         # Scale factor for minimum dimension
#         scale = min_size / min(h, w)
#
#         # If after scaling, the longest side exceeds max_size, adjust scale accordingly
#         if max(h, w) * scale > max_size:
#             scale = max_size / max(h, w)
#
#         new_h = int(round(h * scale))
#         new_w = int(round(w * scale))
#
#         # Resize image
#         resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
#
#         # Resize boxes
#         resized_boxes = boxes * scale
#
#         return resized_img, resized_boxes
#
#
# # Example usage:
# # dataset = FasterRCNNDataset(
# #     data_folder="path/to/images",
# #     annotations_file="path/to/annotations.csv"
# # )
# # img, target = dataset[0]
# # print(img.shape, target)
# train_dataset = FasterRCNNDataset("D:/research projects/MFWD - object detection/downloaded_data/manual download/train", "D:/research projects/MFWD - object detection/downloaded_data/manual download/train_annotations.csv")
#
# train_dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
#
#
# val_dataset = FasterRCNNDataset("D:/research projects/MFWD - object detection/downloaded_data/manual download/val", "D:/research projects/MFWD - object detection/downloaded_data/manual download/val_annotations.csv")
#
# val_dataloader = DataLoader(val_dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
#
# test_dataset = FasterRCNNDataset(
#     "D:/research projects/MFWD - object detection/downloaded_data/manual download/test",
#     "D:/research projects/MFWD - object detection/downloaded_data/manual download/test_annotations.csv"
# )
#
# test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)


# Preprocessing with Image Augmentations to make model robust and improve validation accuracy
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(min_size=800, max_size=1333):
    """
    Augmentation pipeline for training data:
    1) Resize to ensure the shorter side is ~800px and the longer side ≤1333px
    2) Random cropping (optional – adjust height/width so that seedlings aren’t always cropped out)
    3) Horizontal & vertical flips
    4) Minor rotation & scaling
    5) Brightness/contrast and hue/saturation changes
    6) Normalize to ImageNet stats
    7) Convert to tensor
    """
    return A.Compose([
        # 1) Resize while preserving aspect ratio
        A.SmallestMaxSize(min_size, interpolation=cv2.INTER_LINEAR, p=1.0),
        A.LongestMaxSize(max_size, interpolation=cv2.INTER_LINEAR, p=1.0),

        # # 2) Optional random crop:
        # #    - Make sure the crop is large enough that bounding boxes for small seedlings aren't always cut out.
        # #    - Adjust height/width to your image shape or skip if losing too many objects.
        # A.RandomCrop(height=700, width=700, p=0.3),

        # 3) Random flips
        # A.HorizontalFlip(p=0.5),
        # A.VerticalFlip(p=0.3),

        # # 4) Shift, scale, rotate
        # A.ShiftScaleRotate(
        #     shift_limit=0.05,
        #     scale_limit=0.10,
        #     rotate_limit=15,  # up to ±15 degrees
        #     border_mode=cv2.BORDER_REFLECT_101,
        #     p=0.5
        # ),

        # 5) Color jitter & brightness/contrast
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(
            hue_shift_limit=0.2,
            sat_shift_limit=0.2,
            val_shift_limit=0.2,
            p=0.3
        ),

        # 6) Normalize (using ImageNet mean/std)
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),

        # 7) Convert to torch.Tensor
        ToTensorV2()
    ],
        bbox_params=A.BboxParams(
            format='pascal_voc',  # your boxes are [xmin, ymin, xmax, ymax]
            label_fields=['labels']  # Albumentations needs to know which field has labels
        ))


def get_val_transforms(min_size=800, max_size=1333):
    """
    Lighter (or no) augmentations for validation:
    Just resize, normalize, and tensor conversion to ensure consistency.
    """
    return A.Compose([
        A.SmallestMaxSize(min_size, interpolation=cv2.INTER_LINEAR, p=1.0),
        A.LongestMaxSize(max_size, interpolation=cv2.INTER_LINEAR, p=1.0),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ],
        bbox_params=A.BboxParams(
            format='pascal_voc',
            label_fields=['labels']
        ))


class FasterRCNNDataset(Dataset):
    def __init__(self, data_folder, annotations_file, transform=None):
        self.data_folder = Path(data_folder)
        self.annotations = pd.read_csv(annotations_file)

        # ... check columns/label_id as before ...

        self.img_names = self.annotations["filename"].unique()
        self.transform = transform

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = self.data_folder / img_name
        img = skio.imread(str(img_path)).astype(np.uint8)

        # bounding boxes + labels
        img_ann = self.annotations[self.annotations["filename"] == img_name]
        boxes = img_ann[["xmin", "ymin", "xmax", "ymax"]].values
        labels = img_ann["label_id"].values

        # Apply Albumentations pipeline if available
        if self.transform:
            transformed = self.transform(image=img, bboxes=boxes, labels=labels)
            img = transformed["image"]  # torch.Tensor
            boxes = np.array(transformed["bboxes"])
            labels = np.array(transformed["labels"])
        else:
            # Basic fallback (no augment)
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        target = {}
        target["boxes"] = torch.as_tensor(boxes, dtype=torch.float32)
        target["labels"] = torch.as_tensor(labels, dtype=torch.int64)

        return img, target
from torch.utils.data import DataLoader

train_dataset = FasterRCNNDataset(
    data_folder="D:/research projects/MFWD - object detection/downloaded_data/manual download/train",
    annotations_file="D:/research projects/MFWD - object detection/downloaded_data/manual download/train_annotations.csv",
    transform=get_train_transforms()
)

train_dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))

val_dataset = FasterRCNNDataset(
    data_folder="D:/research projects/MFWD - object detection/downloaded_data/manual download/val",
    annotations_file="D:/research projects/MFWD - object detection/downloaded_data/manual download/val_annotations.csv",
    transform=get_val_transforms()
)

val_dataloader = DataLoader(val_dataset, batch_size=2, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))
test_dataset = FasterRCNNDataset(
    data_folder="D:/research projects/MFWD - object detection/downloaded_data/manual download/test",
    annotations_file="D:/research projects/MFWD - object detection/downloaded_data/manual download/test_annotations.csv",
    transform=get_val_transforms()
)

test_dataloader = DataLoader(test_dataset, batch_size=2, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))
