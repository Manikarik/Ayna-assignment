# Ayna ML Assignment: Conditional UNet for Polygon Coloring

This repository contains the solution for the Ayna ML internship assignment, focused on training a UNet model from scratch to generate colored polygons based on an input polygon image and a specified color name.

## Problem Statement

The core task is to develop a deep learning model that takes two inputs:
1.  An image of a polygon (e.g., triangle, square, octagon).
2.  The name of a color (e.g., "blue", "red", "yellow").

The model's output should be an image of the input polygon filled with the specified color.

## Dataset

The dataset used is provided in `dataset.zip`, with separate folders for training and validation inputs/outputs, and `data.json` files mapping inputs to their corresponding colored outputs.

* `dataset/training/inputs/`: Polygon images for training.
* `dataset/training/outputs/`: Corresponding colored polygon images for training.
* `dataset/training/data.json`: JSON mapping for training data.
* `dataset/validation/inputs/`: Polygon images for validation.
* `dataset/validation/outputs/`: Corresponding colored polygon images for validation.
* `dataset/validation/data.json`: JSON mapping for validation data.

The training dataset contains 56 samples with 8 unique colors, while the validation dataset has 5 samples.

## Model Implementation

### Architecture: Conditional UNet

The core of the solution is a custom-built **Conditional UNet** implemented in PyTorch.

* **UNet Structure**: The model follows the classic U-Net encoder-decoder architecture with skip connections.
    * **Encoder (Downsampling Path)**: Consists of repeated `DoubleConv` blocks (two 2D convolutions, each followed by Batch Normalization and ReLU activation) and `MaxPool2d` layers for downsampling. The channel progression is 3 (input) -> 64 -> 128 -> 256 -> 512 -> 1024.
    * **Decoder (Upsampling Path)**: Utilizes `nn.Upsample` with `bilinear` interpolation for upsampling, followed by `DoubleConv` blocks. The decoder concatenates feature maps from the corresponding encoder stages via skip connections, allowing it to recover fine-grained spatial details.
    * **Output Layer**: A final `OutConv` (1x1 convolution) maps the 64 output channels from the last decoder stage to 3 channels for the RGB output image. A `torch.sigmoid` activation is applied to the final output to ensure pixel values are in the `[0, 1]` range.

* **Color Conditioning**: To incorporate the color name as an input, a learnable **Color Embedding** module is used.
    * An `nn.Embedding` layer maps each color index to a `128-dimensional` dense vector.
    * This embedding is then passed through two linear layers with ReLU activation.
    * The resulting color embedding is spatially expanded (`unsqueeze(-1).unsqueeze(-1)`) and **additively conditioned** to the feature maps at *each encoder stage* (after each `DoubleConv` output). This method allows the color information to influence the feature extraction process at multiple resolutions, guiding the network to generate the specified color.

The total number of parameters in the model is approximately **17.5 million**.

### Dataset Pipeline (`PolygonDataset`)

A custom `torch.utils.data.Dataset` named `PolygonDataset` is implemented to handle the unique data structure.
* It parses the `data.json` files to establish mappings between input polygon images, desired colors, and ground truth output images.
* A `create_global_color_mapping` utility ensures a consistent mapping of color names to numerical indices across both training and validation sets, preventing issues with unseen colors in validation.
* Each `__getitem__` call loads the input and target images, converts them to RGB PIL images, applies transformations, and retrieves the corresponding color index and name.

### Data Augmentation

To enhance the dataset and improve model generalization, the following augmentations are applied to the training data:
* `transforms.Resize((256, 256))`: Resizes all images to a consistent input size.
* `transforms.RandomHorizontalFlip(0.5)`: Randomly flips images horizontally.
* `transforms.RandomVerticalFlip(0.3)`: Randomly flips images vertically.
* `transforms.RandomRotation(15)`: Applies random rotations up to 15 degrees.
* `transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)`: Randomly adjusts color properties.
* `transforms.ToTensor()`: Converts PIL images to PyTorch tensors and scales pixel values to `[0, 1]`.

The validation data only undergoes resizing and conversion to tensor.

## Experiment Tracking: Weights & Biases (Wandb)

`wandb` is extensively used for tracking and visualizing the training process.

* **Initialization**: `wandb.init()` is called at the start of `train_model`, logging all hyperparameters defined in the `config` dictionary.
* **Metric Logging**: Training and validation losses (`train_loss`, `val_loss`), as well as individual MSE and L1 components (`val_mse`, `val_l1`), are logged per epoch using `wandb.log()`. The learning rate is also logged to observe the scheduler's effect.
* **Sample Predictions Logging**: A `log_sample_predictions` function is implemented to periodically (every 5 epochs when validation loss improves) log comparison images (Input, Target, Predicted) to wandb's Media tab, providing qualitative insights into model performance evolution. A `ValidationLogger` class ensures robust batch retrieval for this purpose.
* **Model Checkpoints**: The best model (based on validation loss) is saved, including all necessary components for later inference, and can be viewed via wandb.

The `wandb` project for this assignment can be accessed here: [https://wandb.ai/manikarikhari-jssaten/unet-polygon-coloring/workspace](https://wandb.ai/manikarikhari-jssaten/unet-polygon-coloring/workspace)

## Training Dynamics & Insights

### Hyperparameters

The final hyperparameters used for training are:
* **Batch Size**: 4 (chosen to fit within Colab's T4 GPU memory limits while still providing reasonable gradient updates given the small dataset size).
* **Learning Rate**: `1e-4` (a common starting point for Adam optimizers).
* **Number of Epochs**: 50 (sufficient to observe convergence and potential overfitting given the dataset size).
* **Image Size**: 256x256 (standard resolution for image-to-image tasks).
* **Optimizer**: `AdamW` (known for good performance and handling weight decay).
* **Loss Function**: A combination of `MSELoss` and `L1Loss` (`loss = mse_loss + 0.1 * l1_loss_val`).
    * **Rationale**: While MSE (`L2` loss) is standard for regression, it can lead to blurry outputs in image generation. L1 loss (MAE) encourages sharper outputs. Combining them (with a small weight for L1) balances smoothness and sharpness.
* **Learning Rate Scheduler**: `CosineAnnealingWarmRestarts` with `T_0=10` and `T_mult=2`.
    * **Rationale**: This scheduler causes the learning rate to periodically restart from its initial value and decay, helping the model escape local minima and explore the loss landscape more effectively. The `wandb` charts clearly show the cyclical nature of the learning rate.
* **Gradient Clipping**: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` is applied to prevent exploding gradients, common in deep networks.
* **Early Stopping**: `patience = 15` epochs.
    * **Rationale**: To prevent overfitting, training stops if the validation loss does not improve for 15 consecutive epochs.

### Loss Curves and Trends ([Wandb Charts](https://wandb.ai/manikarikhari-jssaten/unet-polygon-coloring/runs/4c91k8tq/charts?workspace=user-manikarikhari))

* **Initial Training (Epochs 1-10)**: Both training and validation losses show a rapid decrease, indicating the model is effectively learning from the data.
* **Mid-Training (Epochs 10-30)**: The losses continue to decrease, but at a slower pace. The validation loss shows some fluctuations, but generally follows the training loss. The `CosineAnnealingWarmRestarts` causes the learning rate to drop significantly and then restart, which is visible in the LR curve and corresponds to slight jumps in loss before resumption of a decreasing trend.
* **Late Training (Epochs 30-50)**: The model continues to converge, with `val_loss` reaching a minimum of `0.0620` by the end of 50 epochs.
* **Overfitting**: There's no significant sign of severe overfitting. While the training loss is consistently lower than validation loss, the validation loss generally tracks it downwards, suggesting the model is generalizing reasonably well to the small validation set. The early stopping mechanism (patience 15) ensured that the training would stop if generalization suffered.

### Qualitative Output Trends ([Wandb Media](https://wandb.ai/manikarikhari-jssaten/unet-polygon-coloring/runs/4c91k8tq/media))

* **Early Epochs**: Sample predictions (e.g., Epoch 0, 5) likely show blurry outputs or incorrect color bleeding, as the network is still learning basic features and color mapping.
* **Mid-to-Late Epochs**: As training progresses, the generated polygons become progressively sharper and the colors more accurate. The model successfully learns to fill the polygon shapes with the specified color.
* **Successes**: The model demonstrates a good ability to color various polygon shapes (triangle, square, octagon, star, etc.) with the given colors. The edges are generally well-defined, and the color fill is uniform.
* **Typical Failure Modes (if any observed)**: Given the small dataset, potential failure modes could include:
    * **Subtle artifacts/noise**: Especially at the edges of polygons or in the background.
    * **Slight color inaccuracies**: Predicted color might be slightly off the ground truth for some samples.
    * **Generalization to unseen shapes**: If a polygon shape in the validation set was significantly different from those in the training set, the model might struggle to accurately outline or fill it.
    (From `wandb` review: The results appear quite good for the given dataset. Small dataset might lead to minor imperfections, but overall performance is strong.)

## Inference and Testing

The `Aynaassignment (1).ipynb` notebook includes a dedicated section for inference and testing, designed for ease of use in a Colab environment.

### Key Components:

* **`ModelInference` Class**: This class encapsulates the model loading and prediction logic.
    * It automatically searches for `best_model.pth` or `final_model.pth`.
    * It robustly extracts `num_colors` and `color_to_idx` mappings directly from the loaded checkpoint, making it highly self-contained.
    * Includes a `predict(image_path, color_name)` method that handles image loading, preprocessing, and model inference, returning CPU tensors for visualization.
    * Provides a `visualize_prediction` method to display input, predicted output, and optional ground truth side-by-side.

* **Testing Functions**:
    * **`quick_test(model_inference)`**: Verifies basic model functionality by performing a prediction on the first validation sample and visualizing it.
    * **`test_validation_samples(model_inference, num_samples=8)`**: Iterates through a specified number of validation samples, calculates Mean Squared Error (MSE) against ground truth, and visualizes input, target, and predicted images for each. This provides quantitative and qualitative evaluation.
    * **`interactive_test(model_inference, image_path, color_name)`**: Allows for flexible testing by specifying any image path and color name, saving the generated output image.
    * **`test_all_colors_for_polygon(model_inference, image_path)`**: Demonstrates the model's conditional generation capability by taking one input polygon and generating outputs for all available colors in a grid format.
* **Model Analysis**: The `analyze_model` utility prints comprehensive statistics about the loaded model, including parameter count and size.

The inference setup is user-friendly and provides multiple ways to evaluate the model's performance on both individual samples and the validation set.

## Key Learnings

1.  **Robust Data Pipelines are Crucial**: The initial challenges with `num_colors` consistency and `DataLoader` exhaustion highlighted the importance of carefully designing `Dataset` classes and ensuring all necessary metadata (like `color_to_idx`) is saved with the model for seamless inference.
2.  **Conditional UNet Flexibility**: Additive conditioning of the color embedding at multiple encoder stages proved effective for guiding the image generation. This demonstrated how external non-image information can be powerfully integrated into CNN architectures.
3.  **Wandb for Debugging & Insights**: `wandb` was indispensable for tracking loss curves, observing learning rate scheduling, and qualitatively assessing generated images. The ability to compare runs and visualize media logs significantly accelerated the development process.
4.  **Balancing Loss Functions**: Combining MSE and L1 loss was an effective strategy to achieve both numerical accuracy and perceptual quality (sharper edges) in the generated images.
5.  **Small Dataset Challenges**: With a limited number of training samples (56), data augmentation was critical to prevent overfitting and improve the model's ability to generalize to slightly varied inputs.

Overall, this assignment provided a practical deep dive into building, training, and evaluating a conditional image-to-image translation model using PyTorch and modern MLOps tools.

---
**References:**
* [1] `Aynaassignment (1).ipynb` (Provided Jupyter Notebook)
* [2] `https://wandb.ai/manikarikhari-jssaten/unet-polygon-coloring/workspace` (Wandb Project Link)
