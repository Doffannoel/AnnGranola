import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

def combine_images(img1_path, img2_path, output_path):
    """
    Combines two images side-by-side into a single image file.
    """
    # Check if input files exist
    if not os.path.exists(img1_path):
        print(f"Error: Image not found at {img1_path}")
        return
    if not os.path.exists(img2_path):
        print(f"Error: Image not found at {img2_path}")
        return

    # Read the images
    img1 = mpimg.imread(img1_path)
    img2 = mpimg.imread(img2_path)

    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle('True vs. Predicted Values of ANN Model', fontsize=16)

    # Display images
    ax1.imshow(img1)
    ax1.set_title('Bioavailability')
    ax1.axis('off')  # Hide axes

    ax2.imshow(img2)
    ax2.set_title('Sensory')
    ax2.axis('off')  # Hide axes

    # Adjust layout and save the figure
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(output_path)
    plt.close()
    print(f"Combined image saved to {output_path}")

if __name__ == "__main__":
    # Define file paths
    base_dir = 'outputs_balanced'
    img1 = os.path.join(base_dir, 'bio_true_vs_pred.png')
    img2 = os.path.join(base_dir, 'sensory_true_vs_pred.png')
    output = os.path.join(base_dir, 'combined_true_vs_pred.png')

    # Combine the images
    combine_images(img1, img2, output)
