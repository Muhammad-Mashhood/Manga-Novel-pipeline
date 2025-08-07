import cv2
import numpy as np
import os
import argparse

def find_and_sort_panels(image_path: str, output_dir: str = "temp_panels", debug: bool = True):
    """
    Finds all the panels in a manga page using an adaptive line-detection strategy
    and sorts them in correct manga reading order (top-to-bottom, right-to-left).
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inverted = cv2.bitwise_not(gray)

    img_height, img_width = image.shape[:2]
    horizontal_kernel_size = img_width // 30
    vertical_kernel_size = img_height // 30

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_kernel_size, 1))
    detected_horizontal = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_kernel_size))
    detected_vertical = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, vertical_kernel, iterations=2)

    border_mask = cv2.add(detected_horizontal, detected_vertical)
    
    closing_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    border_mask = cv2.morphologyEx(border_mask, cv2.MORPH_CLOSE, closing_kernel, iterations=3)

    contours, _ = cv2.findContours(cv2.bitwise_not(border_mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_panel_area = (img_width * img_height) * 0.01
    panels = []
    for contour in contours:
        if cv2.contourArea(contour) > min_panel_area:
            x, y, w, h = cv2.boundingRect(contour)
            if w < img_width * 0.95 and h < img_height * 0.95:
                panels.append((x, y, w, h))

    # --- CORRECTED SORTING LOGIC ---
    # Sort by vertical position first, then by reverse horizontal position (right-to-left).
    # We add a tolerance to the y-coordinate to group panels on the same "row".
    panels.sort(key=lambda p: (p[1] // 100, -p[0]))

    panel_files = []
    for i, (x, y, w, h) in enumerate(panels):
        margin = 5
        y_start, y_end = max(0, y - margin), min(img_height, y + h + margin)
        x_start, x_end = max(0, x - margin), min(img_width, x + w + margin)
        panel_crop = image[y_start:y_end, x_start:x_end]
        
        if panel_crop.size > 0:
            panel_filename = os.path.join(output_dir, f"panel_{i+1}.png")
            cv2.imwrite(panel_filename, panel_crop)
            panel_files.append(panel_filename)

    return panel_files

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Find and sort panels in a manga page.')
    parser.add_argument('--image_path', type=str, help='Path to the manga page image.')
    args = parser.parse_args()

    if not args.image_path:
        print("Error: Please provide the path to your manga page using --image_path")
    else:
        print(f"Processing {args.image_path}...")
        try:
            sorted_panels = find_and_sort_panels(args.image_path, debug=False) # Turn off debug for final run
            if not sorted_panels:
                print("\nCould not find any panels.")
            else:
                print(f"\nFound and saved {len(sorted_panels)} panels in the correct reading order.")
                for panel_file in sorted_panels:
                    print(f"- {panel_file}")
        except FileNotFoundError as e:
            print(e)
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
