import os
import pandas as pd
import torch
from torchvision.models.detection.faster_rcnn import fasterrcnn_resnet50_fpn, FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision
import matplotlib.pyplot as plt
import logging
import dataset
from mealpy import SLO, FloatVar
import matplotlib.patches as patches
import numpy as np
from dataset import val_dataset, val_dataloader, train_dataloader, test_dataloader
import seaborn as sns

# Logging setup
logging.basicConfig(
    filename="aug_data_thirtysix_epoch_training_log.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logging.info("Logging setup complete. Script started.")

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Model initialization
def get_model(num_classes):
    """
    Initializes the Faster R-CNN model with a specified number of classes.
    """
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


# Loaders and model
# NOTE: Update val_folder path by yourself as needed
# train_loader, val_loader = get_dataloaders(
#     train_folder="D:/research projects/MFWD - object detection/downloaded_data/train",
#     val_folder="D:/research projects/MFWD - object detection/downloaded_data/val",  # Adjust by yourself
#     train_annotations="D:/research projects/MFWD - object detection/downloaded_data/train_annotations.csv",
#     val_annotations="D:/research projects/MFWD - object detection/downloaded_data/val_annotations.csv",
#     batch_size=4,
#     img_size=(2454, 2056),
#     n_workers=4,
# )
model = get_model(num_classes=3).to(device)




def visualize_and_save_bbox_on_image(batch_number,images, outputs, save_dir, threshold=0.5):
    """
    Visualize bounding boxes for predictions on images and save the results.

    Args:
        images (list): List of image tensors (C, H, W).
        outputs (list): List of output dictionaries from the model containing 'boxes', 'labels', and 'scores'.
        save_dir (str): Directory to save the output images with detections.
        threshold (float): Score threshold for filtering detections.
    """
    os.makedirs(save_dir, exist_ok=True)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def denormalize(img, mean, std):
        """
        De-normalize the image tensor to restore it back to its original appearance.
        """
        img = img.clone().cpu().numpy().transpose(1, 2, 0)  # Convert to HWC format
        img = img * std + mean  # De-normalize
        img = np.clip(img * 255, 0, 255).astype(np.uint8)  # Scale back to 0-255
        return img

    for i, (image, output) in enumerate(zip(images, outputs)):
        # De-normalize the image
        image_np = denormalize(image, mean, std)

        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image_np)

        # Predictions
        boxes = output["boxes"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()

        # Filter out low-score detections
        high_score_indices = [idx for idx, score in enumerate(scores) if score >= threshold]

        for idx in high_score_indices:
            xmin, ymin, xmax, ymax = boxes[idx]
            label = labels[idx]

            if label==1:
                class_name="Cheal Weed"
            elif label==2:
                class_name="Sorvu Crop"
            else:
                "background"
            # Draw rectangle
            rect = patches.Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin, linewidth=2, edgecolor="r", facecolor="none"
            )
            ax.add_patch(rect)
            ax.text(
                xmin, ymin - 5, class_name, color="white", fontsize=12,
                bbox=dict(facecolor="red", alpha=0.5, edgecolor="none"),
            )

        plt.title("Detections")
        plt.axis("off")

        # Save figure
        save_path = os.path.join(save_dir, f"detected_image_{i+batch_number}.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)


def objective_function(lr):
    """
    Objective function for Sea Lion Optimizer to optimize learning rate.
    For each evaluation, the model weights are reinitialized so that each candidate
    learning rate starts from the same initial state. Additionally, results for each epoch
    are logged and saved.
    """
    # Reinitialize the model from scratch for a fair evaluation of the candidate learning rate.
    model_local = get_model(num_classes=3).to(device)
    optimizer = torch.optim.Adam(model_local.parameters(), lr[0])
    num_epochs = 1  # You can adjust the number of epochs as needed for tuning.
    mAP_metric = MeanAveragePrecision()
    slo_metrics = []
    csv_file = "originalslo_optimization_metrics_two_classes.csv"

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        model_local.train()
        for batch_idx, (images, targets) in enumerate(train_dataloader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Check for valid targets
            if len(targets) == 0 or all(len(t['boxes']) == 0 for t in targets):
                logging.warning(f"Training Batch {batch_idx}: No valid targets found. Skipping...")
                continue

            optimizer.zero_grad()
            loss_dict = model_local(images, targets)
            if not loss_dict:
                logging.warning(f"Training Batch {batch_idx}: No loss computed.")
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()
            optimizer.step()
            epoch_loss += losses.item()

        # # Validation
        # model_local.eval()
        # with torch.no_grad():
        #     for batch_idx, (images, targets) in enumerate(val_dataloader):
        #         images = [img.to(device) for img in images]
        #         targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        #
        #         if len(targets) == 0 or all(len(t['boxes']) == 0 for t in targets):
        #             logging.warning(f"Validation Batch {batch_idx}: No valid targets. Skipping...")
        #             continue
        #
        #         preds = model_local(images)
        #         if len(preds) == 0 or any('boxes' not in p or 'scores' not in p for p in preds):
        #             logging.warning(f"Validation Batch {batch_idx}: Invalid predictions. Skipping...")
        #             continue
        #
        #         mAP_metric.update(preds, targets)
        #
        # # Compute metrics for this epoch
        # metrics = mAP_metric.compute()
        # val_mAP = metrics.get("map", torch.tensor(0.0)).item()
        # precision = metrics.get("map_50", torch.tensor(0.0)).item()
        # recall = metrics.get("mar_100", torch.tensor(0.0)).item()
        # mAP_metric.reset()

        # Log the epoch result
        logging.info(
            f"Epoch {epoch + 1}: Learning Rate={lr[0]}, Training Loss={epoch_loss}, "

        )
        print(f"epoch loss {epoch_loss}")
        # Append metrics for this epoch
        epoch_result = {
            "Epoch": epoch + 1,
            "Learning Rate": lr[0],
            "Training Loss": epoch_loss,
            # "Validation mAP": val_mAP,
            # "Precision": precision,
            # "Recall": recall,
        }
        slo_metrics.append(epoch_result)

        # Save the epoch's result to CSV (append mode)
        df_epoch = pd.DataFrame([epoch_result])
        if not os.path.isfile(csv_file):
            df_epoch.to_csv(csv_file, index=False)
        else:
            df_epoch.to_csv(csv_file, mode='a', header=False, index=False)

    # Return the training loss of the final epoch as the objective value.
    return epoch_loss


# Problem definition for SLO
problem = {
    "obj_func": objective_function,
    "bounds": FloatVar(lb=(1e-6,), ub=(1e-2,)),  # Learning rate bounds
    "minmax": "min",
    "verbose": True,
}


# Training and validation
def train_and_validate(lr,resume_epoch=0,    # The epoch number to resume from (0-based or 1-based as you prefer)
                       max_epochs=36):
    """
    Trains and validates the model using the optimal learning rate.
    """

    results_file = "aug_data_thirtysix_epoch_training_results.csv"
    columns=["Epoch", "Training Loss", "Validation mAP", "Precision", "Recall", "Best mAP"]

    # If we are resuming, load the model state dict from the checkpoint
    if resume_epoch > 0:
        print(f"Loading model weights from epoch {resume_epoch} checkpoint...")
        model.load_state_dict(torch.load("thirtysix_epochs_model_two_classes.pth", map_location=device))
    else:
        print("Starting from scratch (no checkpoint).")

    # Try to load old CSV results to pick up the best_mAP so far
    best_mAP = 0.0
    if os.path.exists(results_file):
        existing_results = pd.read_csv(results_file)
        if not existing_results.empty:
            # Grab the last row's "Best mAP" so we keep track of the best so far
            best_mAP = existing_results.iloc[-1]["Best mAP"]
            print(f"Resuming with best_mAP so far = {best_mAP:.4f}")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[18, 28], gamma=0.1)

    mAP = MeanAveragePrecision()

    start_epoch = resume_epoch



    for epoch in range(start_epoch, max_epochs):
        model.train()
        epoch_loss = 0.0
        for batch_idx, (images, targets) in enumerate(train_dataloader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            try:
                optimizer.zero_grad()
                loss_dict = model(images, targets)
                cls_loss = loss_dict.get("loss_classifier", torch.tensor(0.0)).item()
                box_loss = loss_dict.get("loss_box_reg", torch.tensor(0.0)).item()
                obj_loss = loss_dict.get("loss_objectness", torch.tensor(0.0)).item()
                rpn_loss = loss_dict.get("loss_rpn_box_reg", torch.tensor(0.0)).item()

                logging.info(f"Epoch {epoch}, Batch {batch_idx}: "
                             f"Cls Loss: {cls_loss}, Box Loss: {box_loss}, Obj Loss: {obj_loss}, RPN Loss: {rpn_loss}")

                if not loss_dict:
                    logging.warning(f"No training loss at epoch {epoch}, batch {batch_idx}.")
                losses = sum(loss for loss in loss_dict.values())
                losses.backward()
                optimizer.step()
                epoch_loss += losses.item()
                print(f"Training Epoch loss {epoch_loss}")
            except Exception as e:
                logging.error(
                    f"Training error at epoch {epoch}, batch {batch_idx}: {e}. "
                    f"Images shape: {[img.shape for img in images]}, Targets: {targets}"
                )
                continue

        # Validation
        model.eval()

        mAP.reset()
        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(val_dataloader):
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                preds = model(images)
                print(f"Batch {batch_idx} Predictions: {preds}")
                print(f"Batch {batch_idx} Targets: {targets}")
                # Log structure of predictions and targets


                try:
                    mAP.update(preds, targets)
                except Exception as e:
                    logging.error(
                        f"Validation metric update error at epoch {epoch}, batch {batch_idx}: {e}. "
                        f"Preds: {preds}, Targets: {targets}"
                    )
                    continue

        metrics = mAP.compute()
        val_mAP = metrics.get("map", torch.tensor(0.0)).item()
        precision = metrics.get("map_50", torch.tensor(0.0)).item()
        recall = metrics.get("mar_100", torch.tensor(0.0)).item()

        logging.info(
            f"Epoch {epoch + 1}: Computed metrics - val_mAP={val_mAP}, precision={precision}, recall={recall}"
        )

        row_data = {
            "Epoch": epoch + 1,
            "Training Loss": epoch_loss,
            "Validation mAP": val_mAP,
            "Precision": precision,
            "Recall": recall,
            "Best mAP": max(best_mAP, val_mAP)
        }
        file_exists = os.path.exists(results_file)
        best_mAP = max(best_mAP, val_mAP)
        df = pd.DataFrame([row_data], columns=columns)
        df.to_csv(results_file, mode='a', header=not file_exists, index=False)

        logging.info(f"Epoch {epoch + 1}: Training Loss={epoch_loss}, Validation mAP={val_mAP}, Best mAP={best_mAP}")
        scheduler.step()

        # Save the final model after all epochs
        torch.save(model.state_dict(), "aug_data_thirtysix_epochs_model_two_classes.pth")
        logging.info("Training completed. Final model saved as thirtysix_epoch_model_two_classes.pth.")
    # Plot results
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(df["Epoch"], df["Training Loss"], label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")

    plt.subplot(1, 2, 2)
    plt.plot(df["Epoch"], df["Validation mAP"], label="Validation mAP")
    plt.xlabel("Epoch")
    plt.ylabel("mAP")
    plt.title("Validation mAP")

    plt.tight_layout()
    plt.savefig("aug_data_thirtsix_epoch_training_metrics.png")
    plt.close()

def test_and_save_detections(batch_number=0,save_dir="aug_data_detections", score_threshold=0.5):
    """
    Run inference on the test set, draw bounding boxes on detected objects labeled as "weed"
    and save the resulting images to a specified directory.

    Args:
        save_dir (str): Directory to save the output images with detections.
        score_threshold (float): Minimum confidence score to consider a detection valid.
    """
    model.eval()
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(test_dataloader):
            images_gpu = [img.to(device) for img in images]
            outputs = model(images_gpu)
            batch_number+=5
            visualize_and_save_bbox_on_image(batch_number,images, outputs, save_dir=save_dir, threshold=score_threshold)
            print(f"Processed batch {batch_idx} and saved detections.")


# Main
if __name__ == "__main__":
    # for batch_idx, (images, targets) in enumerate(train_dataloader):
    #     for idx, (img, target) in enumerate(zip(images, targets)):
    #         print(f"Batch {batch_idx}, Image {idx}: Shape {img.shape}")
    #         print(f"Target {idx}: Boxes {target['boxes'].shape}, Labels {target['labels']}")
    #     break

    slo_model = SLO.OriginalSLO(epoch=4, pop_size=10)
    g_best = slo_model.solve(problem)
    print(f"Solution: {g_best.solution}, Fitness: {g_best.target.fitness}")
    print(f"Solution: {slo_model.g_best.solution}, Fitness: {slo_model.g_best.target.fitness}")

    # train_and_validate(lr=1e-5, resume_epoch=0, max_epochs=36)

    # model = get_model(num_classes=3).to(device)
    # model.load_state_dict(torch.load("aug_data_thirtysix_epochs_model_two_classes.pth", map_location=device))
    #
    # test_and_save_detections()



    # for images, targets in train_loader:
    #     print(f"Image Type: {type(images)}, Target Type: {type(targets)}")
    #     break

    #
    #
    # Get a batch of data from DataLoader
    # for images, targets in train_loader:
    #     # Visualize the first batch
    #     visualize_bbox_on_image(images, targets)
    #     break
    # #
    # for images, targets in train_loader:
    #     print(f"Batch size: {len(images)}")
    #     print(f"First image shape: {images[0].shape}")  # Should be [C, H, W]
    #     print(f"First target keys: {targets[0].keys()}")  # Should contain 'boxes' and 'labels'
    #     print(f"First target boxes: {targets[0]['boxes']}")
    #     print(f"First target labels: {targets[0]['labels']}")
    #     break
    # for images, targets in train_loader:
    #     for i, target in enumerate(targets):
    #         print(f"Image {i} shape: {images[i].shape}")  # [C, resized_height, resized_width]
    #         print(f"Boxes for image {i}: {target['boxes']}")  # Resized bounding boxes
    #     break
