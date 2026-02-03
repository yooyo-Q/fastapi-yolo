import requests
import json
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from io import BytesIO
import os


class YOLOClient:
    """
    Client for interacting with the YOLO Inference API
    """
    
    def __init__(self, base_url="http://localhost:8000"):
        """
        Initialize the client with the API base URL
        
        Args:
            base_url (str): Base URL of the FastAPI server
        """
        self.base_url = base_url.rstrip('/')
        
    def predict(self, image_path):
        """
        Send an image to the prediction endpoint and get detection results
        
        Args:
            image_path (str): Path to the image file to analyze
            
        Returns:
            dict: Detection results from the API
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
            
        with open(image_path, 'rb') as f:
            files = {'file': (os.path.basename(image_path), f, 'image/jpeg')}
            response = requests.post(f"{self.base_url}/predict", files=files)
            
        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"API request failed with status {response.status_code}: {response.text}")
    
    def visualize_detections(self, image_path, results, output_path=None):
        """
        Visualize detection results on the image
        
        Args:
            image_path (str): Path to the original image
            results (dict): Detection results from the API
            output_path (str): Optional path to save the annotated image
            
        Returns:
            PIL.Image: Annotated image
        """
        # Load the original image
        img = Image.open(image_path)
        img_width, img_height = img.size
        
        # Create figure and axis
        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(img)
        
        # Draw bounding boxes
        for detection in results['detections']:
            bbox = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # Convert normalized coordinates to pixel coordinates
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1
            
            # Create rectangle patch
            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=2,
                edgecolor='red',
                facecolor='none'
            )
            
            # Add the patch to the axes
            ax.add_patch(rect)
            
            # Add label
            ax.text(
                x1, y1 - 10,
                f'{class_name}: {confidence:.2f}',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                fontsize=10,
                verticalalignment='bottom'
            )
        
        ax.axis('off')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, bbox_inches='tight', dpi=150)
            print(f"Annotated image saved to: {output_path}")
        
        return img
    
    def health_check(self):
        """
        Check if the API is running
        
        Returns:
            bool: True if API is accessible, False otherwise
        """
        try:
            response = requests.get(self.base_url)
            return response.status_code == 200
        except requests.exceptions.ConnectionError:
            return False


def main():
    """
    Example usage of the YOLO client
    """
    # Initialize the client
    client = YOLOClient("http://localhost:8000")  # Adjust URL if needed
    
    # Check if API is running
    if not client.health_check():
        print("❌ Error: Could not connect to the YOLO API server.")
        print("Make sure the FastAPI server is running at http://localhost:8000")
        return
    
    print("✅ Connected to YOLO API server")
    
    # Example image path (adjust as needed)
    image_path = "./server/test.png"  # Using the test image from your server directory
    
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        print("Please provide a valid image path.")
        return
    
    print(f"📁 Processing image: {image_path}")
    
    try:
        # Perform prediction
        print("🔍 Sending image for inference...")
        results = client.predict(image_path)
        
        # Print results
        print("\n📊 Detection Results:")
        print(json.dumps(results, indent=2))
        
        # Count detections
        num_detections = len(results['detections'])
        print(f"\n🎯 Total detections: {num_detections}")
        
        if num_detections > 0:
            # Show class distribution
            class_counts = {}
            for det in results['detections']:
                cls_name = det['class_name']
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            
            print("\n🏷️  Class distribution:")
            for class_name, count in class_counts.items():
                print(f"   - {class_name}: {count}")
        
        # Visualize results
        print("\n🖼️  Generating visualization...")
        output_path = "./output_annotated.png"
        client.visualize_detections(image_path, results, output_path)
        
        print(f"\n✅ Processing complete! Check '{output_path}' for the annotated image.")
        
    except Exception as e:
        print(f"❌ Error during processing: {str(e)}")


if __name__ == "__main__":
    main()