import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms

CAMERA_INDEX = 2
MODEL_PATH = "fashion_mnist_cnn.pth"

# Fashion-MNIST class names
FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


class FashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def preprocess_frame(frame):
    """
    Take a BGR frame (OpenCV) and return a 1x1x28x28 tensor suitable for Fashion-MNIST model.
    We:
      - center-crop to a square
      - resize to 28x28
      - convert to grayscale
      - convert to tensor [0,1]
    """
    h, w, _ = frame.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = frame[y0:y0 + side, x0:x0 + side]

    # resize to 28x28
    crop_resized = cv2.resize(crop, (28, 28), interpolation=cv2.INTER_AREA)

    # convert to grayscale
    gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)

    # to tensor shape (1, 1, 28, 28)
    transform = transforms.Compose([
        transforms.ToTensor(),  # HxW [0,255] -> 1xHxW [0,1]
    ])
    tensor = transform(gray).unsqueeze(0)  # (1,1,28,28)
    return tensor, (x0, y0, side, side)  # also return crop region for visualization


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load model
    model = FashionCNN(num_classes=10).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("Loaded model from", MODEL_PATH)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Error: Could not open camera at index {CAMERA_INDEX}")
        return

    print(f"Using camera index {CAMERA_INDEX}. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from camera.")
            break

        # Preprocess (central square crop -> 28x28 grayscale tensor)
        input_tensor, (x0, y0, side, _) = preprocess_frame(frame)
        input_tensor = input_tensor.to(device)

        # Inference
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())
            pred_label = FASHION_CLASSES[pred_idx]
            pred_conf = float(probs[pred_idx].item())

        # Draw a rectangle showing the crop region on the original frame
        cv2.rectangle(
            frame,
            (x0, y0),
            (x0 + side, y0 + side),
            (0, 255, 0),
            2,
        )

        # Put prediction text on the frame
        text = f"{pred_label} ({pred_conf:.2f})"
        cv2.putText(
            frame,
            text,
            (x0 + 10, y0 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        # Add quit instruction on frame
        cv2.putText(
            frame,
            "Press 'q' to quit",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )
        
        cv2.imshow("Fashion-MNIST live classifier (center crop)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
