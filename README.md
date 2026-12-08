## Your notes

### How to run
1. Install dependencies using `pip install -r requirements.txt`.
2. Generate the dataset using `python data/generate.py --me your_invitation_email`.
3. Run tests using `python -m pytest -q`.

The trained ONNX model is stored in `shelf/weights/`. The detector uses ONNX Runtime for CPU inference.

### Challenges
Training the object detection model and converting it into ONNX format were challenging. I also implemented gap counting using the centre coordinates of each detected gap and the planogram sections.

### Future improvements
I would train and test the model on real supermarket shelf images and improve its performance under different lighting conditions.

### AI tools used
I used ChatGPT for understanding the assignment, debugging errors, implementing the restock logic and improving documentation. I tested the implementation locally.
