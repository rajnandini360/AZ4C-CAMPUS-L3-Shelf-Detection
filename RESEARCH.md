# Research Note: Empty Shelf Detection

## 1. The question
The goal is to detect products and empty shelf gaps and generate a restock list.

## 2. What I compared

I considered two approaches:

| Point | Classical Computer Vision | YOLOv8n |
|---|---|---|
| How it works | Uses colours, edges and image processing | Uses deep learning to detect objects |
| Training | No training required | Trained on labelled shelf images |
| Accuracy | Can struggle with different lighting and shadows | Learns different product and gap patterns |
| Flexibility | Needs manually designed rules | Learns features from images |
| Choice | Not selected | Selected |

I selected YOLOv8n because it can detect multiple product classes and empty gaps in one image.

## 3. Training and results

- Dataset: 300 synthetic shelf images.
- Training images: 250.
- Validation images: 50.
- Model: YOLOv8n.
- Training: Google Colab CPU, 15 epochs, image size 416 and batch size 4.
- Validation mAP@0.5: 0.9989.
- Precision: approximately 0.99.
- Recall: approximately 0.997.

These results are from synthetic validation images and may not represent real supermarket performance.

## 4. mAP in simple words

IoU measures how much the predicted box overlaps with the actual object box. IoU 0.5 means at least 50% overlap is required for a correct detection.

Precision tells us how many predicted objects are correct. Recall tells us how many actual objects the model finds. mAP combines precision and recall to measure detection performance.

## 5. What I chose and why

I selected YOLOv8n because it is lightweight and suitable for detecting multiple classes. I exported the trained model to ONNX format and used ONNX Runtime for CPU inference. This avoids requiring PyTorch on the target machine.

## 6. What would change on real store photos

The dataset contains synthetic images, which are simpler than real supermarket images. Real images may have different lighting, camera angles, product arrangements and occlusions. I would collect real shelf images, label them and fine-tune and test the model on them.

## 7. Licence

Ultralytics YOLO uses the AGPL-3.0 licence. A company using it commercially must follow the licence requirements or obtain an appropriate commercial licence. ONNX Runtime is used for inference.

## 8. Sources

- https://docs.ultralytics.com/
- https://onnxruntime.ai/docs/
- https://scikit-learn.org/
