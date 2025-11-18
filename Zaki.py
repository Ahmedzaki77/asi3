
import cv2
import numpy as np
import matplotlib.pyplot as plt


def load_image(path: str):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError("Image not found.")
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def blur_image(gray):
    return cv2.GaussianBlur(gray, (5, 5), 0)


def sobel_edges(blurred):
    gx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)
    direction = np.arctan2(gy, gx)
    return magnitude, direction


def non_max_suppression(mag, angle):
    h, w = mag.shape
    result = np.zeros((h, w))
    angle = angle * 180 / np.pi
    angle[angle < 0] += 180

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            q = 255
            r = 255

            # Angle buckets
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = mag[i, j + 1]
                r = mag[i, j - 1]
            elif 22.5 <= angle[i, j] < 67.5:
                q = mag[i + 1, j - 1]
                r = mag[i - 1, j + 1]
            elif 67.5 <= angle[i, j] < 112.5:
                q = mag[i + 1, j]
                r = mag[i - 1, j]
            elif 112.5 <= angle[i, j] < 157.5:
                q = mag[i - 1, j - 1]
                r = mag[i + 1, j + 1]

            result[i, j] = mag[i, j] if (mag[i, j] >= q and mag[i, j] >= r) else 0

    return result


def threshold_image(img, low, high):
    strong = 255
    weak = 50

    res = np.zeros_like(img, dtype=np.uint8)
    strong_i, strong_j = np.where(img >= high)
    weak_i, weak_j = np.where((img <= high) & (img >= low))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    return res


def hysteresis(img):
    strong = 255
    weak = 50
    h, w = img.shape

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if img[i, j] == weak:
                if np.any(img[i - 1:i + 2, j - 1:j + 2] == strong):
                    img[i, j] = strong
                else:
                    img[i, j] = 0
    return img


def plot_results(final_manual, final_direct):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(final_manual, cmap="gray")
    plt.title("Manual Pipeline")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(final_direct, cmap="gray")
    plt.title("Direct Canny")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(5, 5))
    plt.imshow(cv2.absdiff(final_manual, final_direct), cmap="gray")
    plt.title("Difference Map")
    plt.axis("off")
    plt.show()


def main():
    img_color, img_gray = load_image("image.jpg")
    blurred = blur_image(img_gray)
    mag, ang = sobel_edges(blurred)
    nms = non_max_suppression(mag, ang)
    thresh = threshold_image(nms, 50, 100)
    final_manual = hysteresis(thresh)
    final_direct = cv2.Canny(img_gray, 50, 100)
    plot_results(final_manual, final_direct)


if __name__ == "__main__":
    main()
